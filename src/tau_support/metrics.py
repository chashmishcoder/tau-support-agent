"""Metrics computed from a tau-bench results file.

Works on the plain JSON, so reports need neither the benchmark nor a model.
"""

import json
import random
from collections import Counter, defaultdict
from math import comb
from statistics import mean, median

from tau_support.judge import pending_checks

RETAIL_WRITES = frozenset(
    {
        "cancel_pending_order",
        "exchange_delivered_order_items",
        "modify_pending_order_address",
        "modify_pending_order_items",
        "modify_pending_order_payment",
        "modify_user_address",
        "return_delivered_order_items",
    }
)
AIRLINE_WRITES = frozenset(
    {
        "book_reservation",
        "cancel_reservation",
        "send_certificate",
        "update_reservation_baggages",
        "update_reservation_flights",
        "update_reservation_passengers",
    }
)
WRITES = RETAIL_WRITES | AIRLINE_WRITES
# Ended by the setup, not by the agent. Counted as failures and reported separately.
INFRASTRUCTURE = {"infrastructure_error", "unexpected_error", "timeout"}


def _key(call: dict) -> tuple[str, str]:
    """Identify a call by name and arguments.

    Item lists keep their pairing: exchanging A for X and B for Y equals
    exchanging B for Y and A for X, but not A for Y and B for X.
    """
    args = dict(call["arguments"])
    if isinstance(args.get("item_ids"), list):
        old = args.pop("item_ids")
        new = args.pop("new_item_ids", None)
        args["items"] = sorted(zip(old, new)) if new is not None else sorted(old)
    return call["name"], json.dumps(args, sort_keys=True, default=str)


def completed_writes(simulation: dict) -> Counter:
    """Changes the agent made that the tools accepted."""
    messages = simulation.get("messages") or []
    rejected = {m.get("id") for m in messages if m["role"] == "tool" and m.get("error")}
    return Counter(
        _key(call)
        for m in messages
        if m["role"] == "assistant"
        for call in m.get("tool_calls") or []
        if call["name"] in WRITES and call["id"] not in rejected
    )


def reference_writes(task: dict) -> Counter:
    actions = (task.get("evaluation_criteria") or {}).get("actions") or []
    return Counter(_key(a) for a in actions if a["name"] in WRITES)


def succeeded(simulation: dict) -> bool:
    return ((simulation.get("reward_info") or {}).get("reward") or 0) >= 1 - 1e-6


def change_errors(simulation: dict, task: dict) -> tuple[bool, bool]:
    """Whether a conversation made a wrong change, or only missed a required one.

    The reference is one valid route, so a different route to the same final
    database is not an error.
    """
    if ((simulation.get("reward_info") or {}).get("db_check") or {}).get("db_match"):
        return False, False
    done, wanted = completed_writes(simulation), reference_writes(task)
    wrong = bool(done - wanted)
    return wrong, bool(wanted - done) and not wrong


def pass_hat_k(by_task: dict[str, list[bool]], k: int) -> float | None:
    """Chance that k attempts at a task all succeed, averaged over tasks."""
    if not by_task or min(len(v) for v in by_task.values()) < k:
        return None
    return mean(comb(sum(v), k) / comb(len(v), k) for v in by_task.values())


def bootstrap_interval(
    by_task: dict[str, list[bool]], k: int, rounds: int = 2000, seed: int = 0
) -> tuple[float, float] | None:
    """95% interval from resampling tasks. Attempts at one task are not independent."""
    if pass_hat_k(by_task, k) is None:
        return None
    rng = random.Random(seed)
    scores = [comb(sum(v), k) / comb(len(v), k) for v in by_task.values()]
    means = sorted(mean(rng.choices(scores, k=len(scores))) for _ in range(rounds))
    return means[int(0.025 * rounds)], means[int(0.975 * rounds) - 1]


def _tokens(simulation: dict, role: str) -> int:
    return sum(
        (m.get("usage") or {}).get(kind) or 0
        for m in simulation.get("messages") or []
        if m["role"] == role
        for kind in ("prompt_tokens", "completion_tokens")
    )


def _agent_calls(simulation: dict) -> int:
    return sum(m["role"] == "assistant" for m in simulation.get("messages") or [])


def summarize(results: dict, task_ids: set[str] | None = None) -> dict:
    """Headline numbers for one results file, optionally for a subset of tasks."""
    tasks = {str(t["id"]): t for t in results["tasks"]}
    sims = [s for s in results["simulations"] if task_ids is None or str(s["task_id"]) in task_ids]
    if not sims:
        raise ValueError("No conversations match the selection")
    if any(pending_checks(s) for s in sims):
        raise ValueError("Some checks are not judged yet; run tau-support-judge first")

    by_task: dict[str, list[bool]] = defaultdict(list)
    wrong = missed = infrastructure = 0
    for sim in sims:
        task_id = str(sim["task_id"])
        by_task[task_id].append(succeeded(sim))
        is_wrong, is_missed = change_errors(sim, tasks[task_id])
        wrong += is_wrong
        missed += is_missed
        infrastructure += sim.get("termination_reason") in INFRASTRUCTURE

    n = len(sims)
    return {
        "conversations": n,
        "tasks": len(by_task),
        "pass^1": pass_hat_k(by_task, 1),
        "pass^1 95%": bootstrap_interval(by_task, 1),
        "pass^4": pass_hat_k(by_task, 4),
        "pass^4 95%": bootstrap_interval(by_task, 4),
        "wrong-change rate": wrong / n,
        "missed-request rate": missed / n,
        "infrastructure errors": infrastructure,
        "agent calls (median)": median(_agent_calls(s) for s in sims),
        "agent tokens (mean)": mean(_tokens(s, "assistant") for s in sims),
        "customer tokens (mean)": mean(_tokens(s, "user") for s in sims),
        "seconds (median)": median(s.get("duration") or 0 for s in sims),
    }
