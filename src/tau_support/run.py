"""Run one experiment described by a YAML config."""

import argparse
from pathlib import Path

import yaml


def load_config(path: Path) -> dict:
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    missing = {"run", "judge"} - set(config)
    if missing:
        raise ValueError(f"{path}: missing {', '.join(sorted(missing))}")
    if config["run"].get("task_split_name") == "test" and not config.get("final"):
        raise ValueError(f"{path}: the test split is for final runs; set 'final: true' to use it")
    config["run"].setdefault("save_to", path.stem)
    return config


def use_judge(model: str, args: dict) -> None:
    """Point the benchmark's judge at our model. It has no option for this."""
    from tau2.evaluator import evaluator_nl_assertions as judge

    judge.DEFAULT_LLM_NL_ASSERTIONS = model
    judge.DEFAULT_LLM_NL_ASSERTIONS_ARGS = args


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--tasks", help="comma-separated task ids, for a quick check")
    args = parser.parse_args()

    config = load_config(args.config)
    if args.tasks:
        config["run"]["task_ids"] = args.tasks.split(",")
        config["run"]["save_to"] += "-subset"

    from tau2.data_model.simulation import TextRunConfig
    from tau2.runner import run_domain

    use_judge(config["judge"]["model"], config["judge"].get("args", {}))
    run_domain(TextRunConfig(**config["run"]))


if __name__ == "__main__":
    main()
