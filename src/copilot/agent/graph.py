"""Wire the nodes into a graph and expose one entry point: ``Copilot.run``.

The graph is declared once, as data (``EDGES``), and compiled with
LangGraph. LangGraph gives us a standard, inspectable state machine
(and later streaming of each step to the UI). If LangGraph is not
installed, the same declaration is executed by a 15-line runner, so the
agent's behaviour never depends on which one ran it.
"""

from __future__ import annotations

from typing import Callable, Union

from copilot.agent.llm import LLM, OpenAICompatibleClient
from copilot.agent.nodes import AgentNodes
from copilot.agent.schemas import AgentResult, AgentState, Language
from copilot.config import Settings, get_settings
from copilot.retrieval.hybrid import HybridRetriever

END = "__end__"
Router = Callable[[AgentState], str]
# A node's outgoing edge: a fixed next node, or (router, possible targets).
Edge = Union[str, tuple[Router, list[str]]]


def _after_extract(state: AgentState) -> str:
    return "clarify" if state.get("questions") else "check_prohibited"


def _after_prohibited(state: AgentState) -> str:
    """A prohibited practice settles the tier: skip to the role check."""
    prohibited = state.get("steps", {}).get("prohibited")
    return "determine_role" if prohibited and prohibited.applies == "yes" else "check_high_risk"


# Node names must not equal state keys (a LangGraph rule), hence the verbs.
ENTRY = "extract"
EDGES: dict[str, Edge] = {
    "extract": (_after_extract, ["clarify", "check_prohibited"]),
    "clarify": END,
    "check_prohibited": (_after_prohibited, ["determine_role", "check_high_risk"]),
    "check_high_risk": "check_transparency",
    "check_transparency": "determine_role",
    "determine_role": "finalize",
    "finalize": END,
}


class _SequentialGraph:
    """Minimal stand-in for a compiled LangGraph (same ``invoke`` API)."""

    def __init__(self, nodes: dict[str, Callable[[AgentState], dict]]):
        self._nodes = nodes

    def invoke(self, state: AgentState) -> AgentState:
        state = dict(state)  # type: ignore[assignment]
        node = ENTRY
        while node != END:
            state.update(self._nodes[node](state))  # type: ignore[typeddict-item]
            edge = EDGES[node]
            node = edge if isinstance(edge, str) else edge[0](state)
        return state


def build_graph(nodes: AgentNodes, use_langgraph: bool = True):
    """Compile the graph; returns an object with ``invoke(state)``."""
    functions = {name: getattr(nodes, name) for name in EDGES}
    if use_langgraph:
        try:
            from langgraph.graph import END as LG_END
            from langgraph.graph import START, StateGraph
        except ImportError:
            use_langgraph = False
    if not use_langgraph:
        return _SequentialGraph(functions)

    graph = StateGraph(AgentState)
    for name, function in functions.items():
        graph.add_node(name, function)
    graph.add_edge(START, ENTRY)
    for name, edge in EDGES.items():
        if isinstance(edge, str):
            graph.add_edge(name, LG_END if edge == END else edge)
        else:
            router, targets = edge
            graph.add_conditional_edges(name, router, {t: t for t in targets})
    return graph.compile()


class Copilot:
    """The compliance agent: description in, validated ``AgentResult`` out."""

    def __init__(
        self,
        retriever: HybridRetriever,
        llm: LLM,
        settings: Settings | None = None,
        use_langgraph: bool = True,
    ):
        self.settings = settings or get_settings()
        self.llm = llm
        self.nodes = AgentNodes(retriever, llm, self.settings)
        self._graph = build_graph(self.nodes, use_langgraph=use_langgraph)

    @classmethod
    def from_settings(cls, settings: Settings | None = None) -> "Copilot":
        """Build with the index on disk and the LLM configured in .env."""
        settings = settings or get_settings()
        llm = OpenAICompatibleClient(
            base_url=settings.llm_base_url,
            api_key=settings.llm_api_key,
            model=settings.llm_model,
            reasoning_effort=settings.llm_reasoning_effort,
        )
        return cls(HybridRetriever.from_disk(settings), llm, settings)

    def run(
        self,
        description: str,
        language: Language = "en",
        answers: dict[str, str] | None = None,
        allow_assumptions: bool = False,
    ) -> AgentResult:
        """Classify one AI system.

        Args:
            description: the user's description, in English or German.
            language: language of reasoning, questions and checklist.
            answers: replies to earlier follow-up questions (question -> answer).
            allow_assumptions: never stop for questions; record gaps instead.

        Returns:
            A complete result, or ``status="needs_clarification"`` with
            questions. Call ``run`` again with ``answers`` to continue.
        """
        state: AgentState = {
            "description": description.strip(),
            "language": language,
            "answers": answers or {},
            "allow_assumptions": allow_assumptions,
            "warnings": [],
            "steps": {},
        }
        return self._graph.invoke(state)["result"]
