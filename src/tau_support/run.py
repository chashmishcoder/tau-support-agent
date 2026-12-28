"""Run one experiment described by a YAML config."""

import argparse
from pathlib import Path

import yaml

from tau_support import bench


def load_config(path: Path) -> dict:
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    missing = {"run", "judge"} - set(config)
    if missing:
        raise ValueError(f"{path}: missing {', '.join(sorted(missing))}")
    if config["run"].get("task_split_name") == "test" and not config.get("final"):
        raise ValueError(f"{path}: the test split is for final runs; set 'final: true' to use it")
    config["run"].setdefault("save_to", path.stem)
    return config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--tasks", help="comma-separated task ids; saved as a separate run")
    parser.add_argument("--name", help="name of the saved run, instead of the config's name")
    args = parser.parse_args()

    config = load_config(args.config)
    run = config["run"]
    if args.tasks:
        run["task_ids"] = args.tasks.split(",")
        run["save_to"] += "-subset"
    if args.name:
        run["save_to"] = args.name

    from dotenv import find_dotenv, load_dotenv

    load_dotenv(find_dotenv(usecwd=True))

    from tau2.data_model.simulation import TextRunConfig
    from tau2.runner import run_domain

    bench.defer_judge()
    bench.protect_customer_calls()
    if config.get("customer_rule"):
        bench.add_customer_rule(config["customer_rule"])
    run_domain(TextRunConfig(**run, auto_resume=True))


if __name__ == "__main__":
    main()
