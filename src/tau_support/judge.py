"""Judge the checks that a run left pending, then update its scores."""

import argparse
import json
from math import prod
from pathlib import Path

from tau_support.bench import PENDING
from tau_support.run import load_config


def pending_checks(simulation: dict) -> list[dict]:
    checks = (simulation.get("reward_info") or {}).get("nl_assertions") or []
    return [c for c in checks if c["justification"] == PENDING]


def apply_verdicts(simulation: dict, verdicts: list[dict]) -> None:
    """Store the verdicts and recompute the reward the way the benchmark does."""
    reward_info = simulation["reward_info"]
    asked = [c["nl_assertion"] for c in reward_info["nl_assertions"]]
    if len(verdicts) != len(asked):
        raise ValueError(
            f"Task {simulation['task_id']}: {len(asked)} checks but {len(verdicts)} verdicts"
        )
    reward_info["nl_assertions"] = [
        {**verdict, "nl_assertion": text} for text, verdict in zip(asked, verdicts)
    ]
    breakdown = reward_info["reward_breakdown"]
    if "NL_ASSERTION" in reward_info["reward_basis"]:
        breakdown["NL_ASSERTION"] = float(all(v["met"] for v in verdicts))
    reward_info["reward"] = prod(breakdown[kind] for kind in reward_info["reward_basis"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path, help="config that names the judge")
    parser.add_argument("results", type=Path, help="results.json of a run")
    args = parser.parse_args()
    config = load_config(args.config)["judge"]

    from tau2.data_model.simulation import SimulationRun
    from tau2.evaluator import evaluator_nl_assertions as evaluator

    # The benchmark has no option for its judge model.
    evaluator.DEFAULT_LLM_NL_ASSERTIONS = config["model"]
    evaluator.DEFAULT_LLM_NL_ASSERTIONS_ARGS = config.get("args", {})

    results = json.loads(args.results.read_text(encoding="utf-8"))
    waiting = [s for s in results["simulations"] if pending_checks(s)]
    for simulation in waiting:
        asked = [c["nl_assertion"] for c in simulation["reward_info"]["nl_assertions"]]
        messages = SimulationRun.model_validate(simulation).messages
        checks = evaluator.NLAssertionsEvaluator.evaluate_nl_assertions(messages, asked)
        apply_verdicts(simulation, [c.model_dump() for c in checks])
        print(f"task {simulation['task_id']}: {[c.met for c in checks]}", flush=True)
        partial = args.results.with_suffix(".tmp")
        partial.write_text(json.dumps(results, indent=2), encoding="utf-8")
        partial.replace(args.results)
    print(f"Judged {len(waiting)} conversations")


if __name__ == "__main__":
    main()
