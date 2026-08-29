from typing import Any, Dict

from langgraph.graph import END, START, StateGraph

from agents.checkpoint import get_checkpointer
from .state import AgentRunState


def snapshot_node(state: AgentRunState) -> Dict[str, Any]:
    """Persist the same AgentRunState; a second checkpoint-only state is forbidden."""
    if isinstance(state, AgentRunState):
        return state.model_dump(by_alias=True)
    return dict(state)


builder = StateGraph(AgentRunState)
builder.add_node("snapshot", snapshot_node)
builder.add_edge(START, "snapshot")
builder.add_edge("snapshot", END)
_supervisor_checkpoint_graph = None


def get_supervisor_checkpoint_graph():
    global _supervisor_checkpoint_graph
    if _supervisor_checkpoint_graph is None:
        _supervisor_checkpoint_graph = builder.compile(checkpointer=get_checkpointer())
    return _supervisor_checkpoint_graph


async def checkpoint_supervisor(run: Dict[str, Any]) -> None:
    validated = AgentRunState.model_validate(run)
    await get_supervisor_checkpoint_graph().ainvoke(
        validated.model_dump(by_alias=True),
        config={
            "configurable": {"thread_id": run["_id"], "checkpoint_ns": "supervisor"},
            "recursion_limit": 50,
        },
    )
