"""
Agent pipeline.

We dispatch the requested NLP tasks one at a time, each through its own focused
LLM prompt. If LangGraph is installed we build a minimal StateGraph so learners
can see how a graph-based orchestrator looks. Otherwise we fall back to a plain
async pipeline that behaves identically.
"""

from __future__ import annotations

from typing import AsyncGenerator, Dict, List

from agent.tasks import TASK_REGISTRY
from models import VALID_TASKS

try:
    from langgraph.graph import END, StateGraph  # type: ignore
    HAS_LANGGRAPH = True
except Exception:  # pragma: no cover - optional dep
    HAS_LANGGRAPH = False


def _validate_tasks(tasks: List[str]) -> List[str]:
    seen = []
    for t in tasks:
        t = t.lower().strip()
        if t in VALID_TASKS and t not in seen:
            seen.append(t)
    if not seen:
        seen = ["sentiment", "summary"]
    return seen


async def run_agent(text: str, tasks: List[str]) -> Dict:
    """Run all requested tasks and return a merged result dict."""
    tasks = _validate_tasks(tasks)
    results: Dict = {"text": text, "tasks": tasks, "errors": {}}

    if HAS_LANGGRAPH:
        results.update(await _run_with_langgraph(text, tasks))
    else:
        results.update(await _run_plain(text, tasks))

    return results


async def _run_plain(text: str, tasks: List[str]) -> Dict:
    out: Dict = {"errors": {}}
    for name in tasks:
        fn = TASK_REGISTRY[name]
        try:
            out[name] = await fn(text)
        except Exception as e:
            out["errors"][name] = str(e)
    return out


async def _run_with_langgraph(text: str, tasks: List[str]) -> Dict:
    """Build a tiny sequential StateGraph, one node per task."""
    State = dict  # simple typed-dict-like state

    def make_node(task_name: str):
        async def node(state: dict) -> dict:
            fn = TASK_REGISTRY[task_name]
            try:
                result = await fn(state["text"])
                return {task_name: result}
            except Exception as e:
                errs = dict(state.get("errors", {}))
                errs[task_name] = str(e)
                return {"errors": errs}
        return node

    graph = StateGraph(State)
    for name in tasks:
        graph.add_node(name, make_node(name))
    graph.set_entry_point(tasks[0])
    for i in range(len(tasks) - 1):
        graph.add_edge(tasks[i], tasks[i + 1])
    graph.add_edge(tasks[-1], END)

    compiled = graph.compile()
    final = await compiled.ainvoke({"text": text, "errors": {}})
    # Strip text/errors keys we already track, keep task outputs
    out = {"errors": final.get("errors", {})}
    for name in tasks:
        if name in final:
            out[name] = final[name]
    return out


async def stream_agent(text: str, tasks: List[str]) -> AsyncGenerator[Dict, None]:
    """Yield per-task progress events for SSE streaming."""
    tasks = _validate_tasks(tasks)

    yield {"event": "start", "tasks": tasks, "engine": "langgraph" if HAS_LANGGRAPH else "plain"}

    for name in tasks:
        yield {"event": "task_start", "task": name}
        fn = TASK_REGISTRY[name]
        try:
            result = await fn(text)
            yield {"event": "task_done", "task": name, "result": result}
        except Exception as e:
            yield {"event": "task_error", "task": name, "error": str(e)}

    yield {"event": "done"}
