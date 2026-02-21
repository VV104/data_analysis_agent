"""
Data Analysis Agent using LangChain ReAct + LangGraph.

Architecture:
  - ReAct (Reasoning + Acting) loop via LangGraph StateGraph
  - Tool-calling with structured inputs (Pydantic schemas)
  - Qdrant context retrieval before planning
  - Multi-level fallback chain
  - Streaming support
"""

from __future__ import annotations

import json
import logging
import time
from typing import Annotated, Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, StateGraph
from langgraph.graph.message import add_messages
from typing_extensions import TypedDict

from app.agent.fallback import FallbackChain
from app.agent.llm_factory import get_llm_factory
from app.config import get_settings
from app.models.schemas import AnalysisResponse, ReasoningStep, ToolCall
from app.tools.data_tools import ALL_TOOLS
from app.vectorstore.qdrant_store import get_qdrant_store

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are an expert data analyst AI. Your role is to analyze datasets and provide
clear, actionable insights using the available tools.

## Your Capabilities
You have access to the following specialized tools:
- **describe_dataset**: Get overview of data structure, types, and missing values
- **compute_statistics**: Compute descriptive statistics (mean, std, percentiles, skewness)
- **filter_data**: Filter rows using pandas query expressions
- **compute_correlation**: Compute correlation matrices to find relationships
- **group_and_aggregate**: Group and aggregate data for segment analysis
- **create_visualization**: Generate charts (histogram, scatter, bar, box, line, heatmap)
- **detect_anomalies**: Detect outliers using IQR or Z-score methods
- **execute_pandas_code**: Run custom pandas code for complex transformations

## Reasoning Strategy
1. ALWAYS start by calling `describe_dataset` to understand the data
2. Use `compute_statistics` to get quantitative overview of numeric columns
3. Use `compute_correlation` to find relationships between variables
4. Create visualizations to support your findings
5. Detect anomalies if data quality is a concern
6. Synthesize all findings into a clear narrative answer

## Output Guidelines
- Be precise and quantitative: cite actual numbers from the data
- Explain WHY patterns exist, not just what they are
- Flag data quality issues (missing values, outliers, skew)
- Make actionable recommendations
- Use markdown formatting for clarity

## Error Handling
- If a tool fails, try an alternative approach
- If data is insufficient, clearly state what additional data would help
- Never make up statistics — always derive them from tool results

{vector_context}
"""


class AgentState(TypedDict):
    """LangGraph state for the data analysis agent."""
    messages: Annotated[list[BaseMessage], add_messages]
    file_id: str
    query: str
    vector_context: str
    reasoning_steps: list[ReasoningStep]
    tool_calls_log: list[ToolCall]
    charts: list[str]
    fallback_triggered: bool
    fallback_reason: str | None
    model_used: str
    iteration: int


class DataAnalysisAgent:
    """
    LangGraph-based data analysis agent with tool-calling and fallback mechanisms.

    Graph topology:
      START → retrieve_context → plan → tool_executor → synthesize → END
                                   ↑___________________________|
                                   (loop until max iterations or done)
    """

    def __init__(self) -> None:
        self.settings = get_settings()
        self.llm_factory = get_llm_factory()
        self.qdrant_store = get_qdrant_store()
        self.fallback_chain = FallbackChain(
            max_retries=self.settings.max_retries,
            base_delay=self.settings.retry_delay,
        )

        # Build the graph
        self._graph = self._build_graph()

    def _get_llm_with_tools(self, use_fallback: bool = False):
        """Get LLM bound to tools, optionally using fallback model."""
        llm = self.llm_factory.get_fallback_llm() if use_fallback else self.llm_factory.get_primary_llm()
        return llm.bind_tools(ALL_TOOLS)

    def _build_graph(self) -> Any:
        """Build LangGraph StateGraph for the ReAct agent."""
        graph = StateGraph(AgentState)

        graph.add_node("retrieve_context", self._retrieve_context_node)
        graph.add_node("agent", self._agent_node)
        graph.add_node("tools", self._tools_node)

        graph.set_entry_point("retrieve_context")
        graph.add_edge("retrieve_context", "agent")
        graph.add_conditional_edges(
            "agent",
            self._should_continue,
            {
                "continue": "tools",
                "end": END,
            },
        )
        graph.add_edge("tools", "agent")

        return graph.compile()

    async def _retrieve_context_node(self, state: AgentState) -> dict[str, Any]:
        """Retrieve relevant context from Qdrant vector store."""
        vector_context = ""
        if state.get("file_id"):
            try:
                embeddings = self.llm_factory.get_embeddings()
                results = self.qdrant_store.similarity_search(
                    query=state["query"],
                    embeddings=embeddings,
                    top_k=3,
                    score_threshold=0.65,
                )
                if results:
                    context_parts = [
                        f"## Relevant Analysis Context\n"
                        f"Based on similar past analyses, here are relevant insights:\n"
                    ]
                    for i, r in enumerate(results, 1):
                        context_parts.append(f"{i}. {r['content']} (relevance: {r['score']:.2f})")
                    vector_context = "\n".join(context_parts)
                    logger.info("Retrieved %d vector context chunks", len(results))
            except Exception as e:
                logger.warning("Vector context retrieval failed: %s", e)

        system_content = SYSTEM_PROMPT.format(vector_context=vector_context)
        initial_message = HumanMessage(content=f"Dataset ID: {state.get('file_id', 'N/A')}\n\nQuery: {state['query']}")

        return {
            "vector_context": vector_context,
            "messages": [SystemMessage(content=system_content), initial_message],
        }

    async def _agent_node(self, state: AgentState) -> dict[str, Any]:
        """Core reasoning node: LLM decides next action or final answer."""
        use_fallback = state.get("fallback_triggered", False)
        llm_with_tools = self._get_llm_with_tools(use_fallback=use_fallback)

        model_name = (
            self.settings.fallback_model if use_fallback else self.settings.openai_model
        )

        try:
            response = await llm_with_tools.ainvoke(state["messages"])
        except Exception as e:
            logger.warning("Primary LLM failed: %s. Switching to fallback.", e)
            fallback_llm = self._get_llm_with_tools(use_fallback=True)
            try:
                response = await fallback_llm.ainvoke(state["messages"])
                model_name = self.settings.fallback_model
            except Exception as e2:
                logger.error("Fallback LLM also failed: %s", e2)
                response = AIMessage(content=f"I encountered an error: {e2}. Please try a simpler query.")

        # Extract reasoning step if present
        reasoning_steps = list(state.get("reasoning_steps", []))
        iteration = state.get("iteration", 0) + 1

        thought = ""
        if hasattr(response, "content") and response.content:
            thought = str(response.content)[:500]

        if thought and not (hasattr(response, "tool_calls") and response.tool_calls):
            reasoning_steps.append(ReasoningStep(
                step=iteration,
                thought=thought,
                action="final_answer",
            ))

        return {
            "messages": [response],
            "model_used": model_name,
            "iteration": iteration,
            "reasoning_steps": reasoning_steps,
        }

    async def _tools_node(self, state: AgentState) -> dict[str, Any]:
        """Execute tool calls and collect results."""
        tool_calls_log = list(state.get("tool_calls_log", []))
        charts = list(state.get("charts", []))
        reasoning_steps = list(state.get("reasoning_steps", []))
        tool_results: list[ToolMessage] = []

        last_message = state["messages"][-1]
        if not (hasattr(last_message, "tool_calls") and last_message.tool_calls):
            return {}

        tool_map = {t.name: t for t in ALL_TOOLS}

        for tc in last_message.tool_calls:
            tool_name = tc["name"]
            tool_input = tc["args"]
            tool_call_id = tc["id"]
            start_time = time.monotonic()
            fallback_used = False
            error_msg: str | None = None

            # Inject file_id if missing
            if "file_id" not in tool_input and state.get("file_id"):
                tool_input["file_id"] = state["file_id"]

            try:
                tool_fn = tool_map.get(tool_name)
                if tool_fn is None:
                    output = f"Error: Unknown tool '{tool_name}'"
                else:
                    output = await tool_fn.ainvoke(tool_input)
            except Exception as e:
                logger.error("Tool '%s' failed: %s", tool_name, e)
                error_msg = str(e)
                output = f"Tool error: {e}. Please try a different approach."
                fallback_used = True

            elapsed_ms = (time.monotonic() - start_time) * 1000

            # Extract charts from visualization tool
            if tool_name == "create_visualization" and not error_msg:
                try:
                    result_data = json.loads(output)
                    if "image_base64" in result_data:
                        charts.append(result_data["image_base64"])
                except (json.JSONDecodeError, KeyError):
                    pass

            tool_calls_log.append(ToolCall(
                tool_name=tool_name,
                tool_input=tool_input,
                tool_output=str(output)[:1000],
                execution_time_ms=round(elapsed_ms, 2),
                error=error_msg,
                fallback_used=fallback_used,
            ))

            reasoning_steps.append(ReasoningStep(
                step=len(reasoning_steps) + 1,
                thought=f"Using tool: {tool_name}",
                action=f"{tool_name}({json.dumps(tool_input, default=str)[:200]})",
                observation=str(output)[:300],
            ))

            tool_results.append(ToolMessage(
                content=str(output),
                tool_call_id=tool_call_id,
            ))

        return {
            "messages": tool_results,
            "tool_calls_log": tool_calls_log,
            "charts": charts,
            "reasoning_steps": reasoning_steps,
        }

    def _should_continue(self, state: AgentState) -> str:
        """Determine whether to continue tool-calling or finish."""
        last_message = state["messages"][-1]
        iteration = state.get("iteration", 0)

        if iteration >= self.settings.agent_max_iterations:
            logger.warning("Max iterations (%d) reached.", self.settings.agent_max_iterations)
            return "end"

        if hasattr(last_message, "tool_calls") and last_message.tool_calls:
            return "continue"

        return "end"

    async def run(
        self,
        query: str,
        file_id: str | None = None,
        use_vector_search: bool = True,
        max_iterations: int | None = None,
    ) -> AnalysisResponse:
        """Run the data analysis agent and return structured response."""
        start_time = time.monotonic()

        if max_iterations:
            self.settings.agent_max_iterations = max_iterations

        initial_state: AgentState = {
            "messages": [],
            "file_id": file_id or "",
            "query": query,
            "vector_context": "",
            "reasoning_steps": [],
            "tool_calls_log": [],
            "charts": [],
            "fallback_triggered": False,
            "fallback_reason": None,
            "model_used": self.settings.openai_model,
            "iteration": 0,
        }

        fallback_triggered = False
        fallback_reason: str | None = None

        try:
            config = RunnableConfig(recursion_limit=self.settings.agent_max_iterations * 2 + 5)
            final_state = await self._graph.ainvoke(initial_state, config=config)
        except Exception as e:
            logger.error("Agent graph execution failed: %s", e)
            fallback_triggered = True
            fallback_reason = str(e)
            final_state = initial_state
            final_state["messages"] = [
                AIMessage(content=f"Analysis failed due to: {e}. Please check your query or data.")
            ]

        # Extract final answer from last AI message
        answer = ""
        for msg in reversed(final_state.get("messages", [])):
            if isinstance(msg, AIMessage) and msg.content:
                answer = str(msg.content)
                break

        elapsed_ms = (time.monotonic() - start_time) * 1000

        return AnalysisResponse(
            query=query,
            answer=answer or "No answer generated.",
            reasoning_steps=final_state.get("reasoning_steps", []),
            tool_calls=final_state.get("tool_calls_log", []),
            charts=final_state.get("charts", []),
            vector_context_used=bool(final_state.get("vector_context")),
            fallback_triggered=fallback_triggered or final_state.get("fallback_triggered", False),
            fallback_reason=fallback_reason or final_state.get("fallback_reason"),
            model_used=final_state.get("model_used", self.settings.openai_model),
            execution_time_ms=round(elapsed_ms, 2),
        )

    async def store_analysis_in_qdrant(
        self,
        query: str,
        answer: str,
        file_id: str,
        metadata: dict[str, Any] | None = None,
    ) -> bool:
        """Store completed analysis in Qdrant for future context retrieval."""
        from langchain_core.documents import Document

        try:
            embeddings = self.llm_factory.get_embeddings()
            doc = Document(
                page_content=f"Query: {query}\n\nAnalysis: {answer[:1000]}",
                metadata={
                    "file_id": file_id,
                    "query": query[:200],
                    "source": "agent_analysis",
                    **(metadata or {}),
                },
            )
            self.qdrant_store.upsert_documents([doc], embeddings)
            return True
        except Exception as e:
            logger.error("Failed to store analysis in Qdrant: %s", e)
            return False


# Singleton
_agent: DataAnalysisAgent | None = None


def get_agent() -> DataAnalysisAgent:
    global _agent
    if _agent is None:
        _agent = DataAnalysisAgent()
    return _agent
