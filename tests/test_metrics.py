import pytest

from tau_support.metrics import completed_writes, pass_hat_k, reference_writes, summarize
from tau_support.report import table

RETURN = {"order_id": "#W1", "item_ids": ["1", "2"], "payment_method_id": "card"}
EXCHANGE = {"order_id": "#W1", "item_ids": ["1", "2"], "new_item_ids": ["8", "9"]}


def call(name, arguments, id="c1"):
    return {"id": id, "name": name, "arguments": arguments}


def sim(calls=(), reward=1.0, rejected=(), task_id="0", **extra):
    messages = [
        {"role": "assistant", "tool_calls": list(calls), "usage": {"prompt_tokens": 10}},
        *({"role": "tool", "id": c["id"], "error": c["id"] in rejected} for c in calls),
    ]
    reward_info = {"reward": reward}
    return {"task_id": task_id, "messages": messages, "reward_info": reward_info, **extra}


def task(*actions, id="0"):
    return {"id": id, "evaluation_criteria": {"actions": list(actions)}}


def test_pass_hat_k_needs_every_attempt():
    by_task = {"a": [True] * 4, "b": [True, True, False, False]}
    assert pass_hat_k(by_task, 1) == 0.75
    assert pass_hat_k(by_task, 2) == pytest.approx((1 + 1 / 6) / 2)
    assert pass_hat_k(by_task, 4) == 0.5


def test_pass_hat_k_is_unknown_with_too_few_attempts():
    assert pass_hat_k({"a": [True]}, 4) is None


def test_item_order_does_not_matter_but_pairing_does():
    want = reference_writes(task(call("exchange_delivered_order_items", EXCHANGE)))
    reordered = {**EXCHANGE, "item_ids": ["2", "1"], "new_item_ids": ["9", "8"]}
    swapped = {**EXCHANGE, "new_item_ids": ["9", "8"]}
    name = "exchange_delivered_order_items"
    assert completed_writes(sim([call(name, reordered)])) == want
    assert completed_writes(sim([call(name, swapped)])) != want


def test_rejected_changes_and_lookups_are_not_changes():
    calls = [call("return_delivered_order_items", RETURN), call("get_order_details", {}, "c2")]
    assert not completed_writes(sim(calls, rejected={"c1"}))


def test_wrong_and_missed_changes():
    wanted = call("return_delivered_order_items", RETURN)
    wrong = call("return_delivered_order_items", {**RETURN, "item_ids": ["1"]})
    results = {
        "tasks": [task(wanted)],
        "simulations": [sim([wanted]), sim([wrong], 0.0), sim([], 0.0), sim([wanted])],
    }
    summary = summarize(results)
    assert summary["pass^1"] == 0.5
    assert summary["pass^4"] == 0
    assert summary["wrong-change rate"] == 0.25
    assert summary["missed-request rate"] == 0.25
    assert "| wrong-change rate | 25.0% |" in table({"run": summary})


def test_repeating_a_correct_change_is_wrong():
    wanted = call("return_delivered_order_items", RETURN)
    results = {"tasks": [task(wanted)], "simulations": [sim([wanted, {**wanted, "id": "c2"}])]}
    assert summarize(results)["wrong-change rate"] == 1


def test_conversation_without_a_score_counts_as_failed():
    broken = {"task_id": "0", "messages": [], "reward_info": None}
    results = {
        "tasks": [task()],
        "simulations": [{**broken, "termination_reason": "infrastructure_error"}],
    }
    summary = summarize(results)
    assert summary["pass^1"] == 0
    assert summary["infrastructure errors"] == 1


def test_another_route_to_the_same_final_state_is_not_an_error():
    simulation = sim([])
    simulation["reward_info"]["db_check"] = {"db_match": True}
    results = {
        "tasks": [task(call("return_delivered_order_items", RETURN))],
        "simulations": [simulation],
    }
    assert summarize(results)["missed-request rate"] == 0
