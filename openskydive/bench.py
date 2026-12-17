"""Reproducible virtual-desktop benchmark for OpenSkydive.

Runs a fixed suite of tasks through the real agent engine (virtual desktop +
scripted demo planner unless overridden) and reports success rate, steps,
wall-clock latency and per-action latency percentiles. Used as the local
evaluation harness for the project and for distilled omni models.
"""

from __future__ import annotations

import asyncio
import json
import shutil
import statistics
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from .agent import AgentEngine
from .backends.virtual import VirtualRuntime
from .config import Settings
from .providers.base import Provider
from .store import Store


@dataclass
class BenchTask:
    name: str
    task: str
    check: Callable[[Any], bool]


BENCH_TASKS: list[BenchTask] = [
    BenchTask("notes-en", "Write a note: OpenSkydive benchmark note", lambda d: d.notes_text == "OpenSkydive benchmark note"),
    BenchTask("notes-zh", "在笔记里写下：Skydive 实时交互", lambda d: d.notes_text == "Skydive 实时交互"),
    BenchTask("message", "Send a message: benchmark ready", lambda d: d.messages == ["benchmark ready"]),
    BenchTask("delete-file", "Delete roadmap.md", lambda d: "roadmap.md" not in d.files),
    BenchTask("annotate", "Annotate the photo", lambda d: len(d.annotations) >= 1),
]


async def run_one(task: BenchTask, *, provider: Provider | None = None, settings: Settings | None = None) -> dict[str, Any]:
    settings = settings or Settings(provider="mock", step_delay_ms=0, cursor_speed=0)
    runtime = VirtualRuntime()
    tmp = tempfile.mkdtemp(prefix="openskydive-bench-")
    store = Store(Path(tmp) / "bench.db")
    action_latencies: list[float] = []
    confirms = 0

    async def broadcaster(ev: dict[str, Any]) -> None:
        nonlocal confirms
        if ev["type"] == "confirm_request":
            confirms += 1
            asyncio.get_running_loop().call_soon(engine.resolve_confirmation, True)
        if ev["type"] == "action" and ev["data"].get("latency_ms") is not None:
            action_latencies.append(float(ev["data"]["latency_ms"]))

    engine = AgentEngine(settings, runtime, store, broadcaster=broadcaster, provider=provider)
    t0 = time.perf_counter()
    try:
        result = await engine.run_task(task.task)
    finally:
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        try:
            await engine.close()
        except Exception:  # noqa: BLE001
            pass
        store.close()
        shutil.rmtree(tmp, ignore_errors=True)
    ok = result["status"] == "done" and bool(task.check(runtime.desktop))
    return {
        "name": task.name,
        "task": task.task,
        "success": ok,
        "status": result["status"],
        "steps": result["steps"],
        "confirms": confirms,
        "elapsed_ms": round(elapsed_ms, 2),
        "action_latencies_ms": [round(x, 2) for x in action_latencies],
        "input_tokens": result["input_tokens"],
        "output_tokens": result["output_tokens"],
    }


def _pct(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    k = min(len(ordered) - 1, max(0, int(round((p / 100.0) * (len(ordered) - 1)))))
    return round(ordered[k], 2)


async def run_benchmark(tasks: list[BenchTask] | None = None, *, repeat: int = 1, provider: Provider | None = None, settings: Settings | None = None) -> dict[str, Any]:
    tasks = tasks or BENCH_TASKS
    runs: list[dict[str, Any]] = []
    for _ in range(max(1, repeat)):
        for task in tasks:
            runs.append(await run_one(task, provider=provider, settings=settings))
    successes = sum(1 for r in runs if r["success"])
    elapsed = [r["elapsed_ms"] for r in runs]
    action_lats = [x for r in runs for x in r["action_latencies_ms"]]
    summary = {
        "suite": "virtual-desktop-v1",
        "runs": len(runs),
        "successes": successes,
        "success_rate": round(successes / len(runs), 4) if runs else 0.0,
        "elapsed_ms": {
            "mean": round(statistics.fmean(elapsed), 2) if elapsed else 0.0,
            "p50": _pct(elapsed, 50),
            "p95": _pct(elapsed, 95),
            "max": round(max(elapsed), 2) if elapsed else 0.0,
        },
        "action_latency_ms": {
            "count": len(action_lats),
            "p50": _pct(action_lats, 50),
            "p95": _pct(action_lats, 95),
            "max": round(max(action_lats), 2) if action_lats else 0.0,
        },
        "results": runs,
        "timestamp": time.time(),
    }
    return summary


def format_summary(summary: dict[str, Any]) -> str:
    lines = [
        f"OpenSkydive benchmark · {summary['suite']}",
        f"success: {summary['successes']}/{summary['runs']} ({summary['success_rate'] * 100:.1f}%)",
        f"task latency: p50 {summary['elapsed_ms']['p50']} ms · p95 {summary['elapsed_ms']['p95']} ms · max {summary['elapsed_ms']['max']} ms",
        f"action latency: p50 {summary['action_latency_ms']['p50']} ms · p95 {summary['action_latency_ms']['p95']} ms",
        "",
        f"{'task':<14} {'ok':<5} {'steps':>5} {'confirms':>8} {'ms':>9}",
    ]
    for r in summary["results"]:
        lines.append(f"{r['name']:<14} {'yes' if r['success'] else 'NO':<5} {r['steps']:>5} {r['confirms']:>8} {r['elapsed_ms']:>9.1f}")
    return "\n".join(lines)
