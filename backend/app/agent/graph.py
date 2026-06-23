"""LangGraph graph tanımı.

4 node, conditional edge, retry cycle:
    plan → search → evaluate → [synthesize | search (retry)]

Phase 2: evaluate placeholder (qwen2.5:7b)
Phase 3: evaluate fine-tuned (qwen2.5:1.5b)
"""
from langgraph.graph import END, StateGraph

from app.agent.state import ResearchState
from app.nodes.evaluate import evaluate_node
from app.nodes.plan import plan_node
from app.nodes.search import search_node
from app.nodes.synthesize import synthesize_node

MAX_RETRIES = 3


def route_after_evaluate(state: ResearchState) -> str:
    """Evaluate sonrası yönlendirme.

    - Yeterli → synthesize
    - Yetersiz ve retry < MAX → tekrar search (feedback ile)
    - Yetersiz ve retry >= MAX → synthesize (en iyi dökümanlarla cevap ver)
    """
    if state.get("sufficiency", False):
        return "synthesize"
    if state.get("retry_count", 0) >= MAX_RETRIES:
        return "synthesize"  # mecbur, cevapla
    return "search"


def build_graph() -> StateGraph:
    """LangGraph agent'ı kurar ve derler."""
    builder = StateGraph(ResearchState)

    # Node'lar
    builder.add_node("plan", plan_node)
    builder.add_node("search", search_node)
    builder.add_node("evaluate", evaluate_node)
    builder.add_node("synthesize", synthesize_node)

    # Edge'ler
    builder.set_entry_point("plan")
    builder.add_edge("plan", "search")
    builder.add_edge("search", "evaluate")

    # Conditional edge — evaluate'dan sonra
    builder.add_conditional_edges(
        "evaluate",
        route_after_evaluate,
        {
            "synthesize": "synthesize",
            "search": "search",
        },
    )
    builder.add_edge("synthesize", END)

    return builder.compile()


def graph_visualization() -> str:
    """Graph'ın metin gösterimi (debug için)."""
    return """
LangGraph Agent:

                         [plan]
                            |
                            v
                         [search]
                            |
                            v
                         [evaluate] ---+--- (yeterli veya max retry)
                            |          |
                            |          v
                            |     [synthesize]
                            |          |
                            |          v
                            |        [END]
                            |
                            +--- (yetersiz, retry < 3)
                                      |
                                      v
                                  [search] (tekrar, feedback ile)
"""
