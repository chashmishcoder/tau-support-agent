"""Print a comparison table for one or more results files."""

import argparse
import json
from pathlib import Path

from tau_support.metrics import summarize


def _cell(name: str, value) -> str:
    if value is None:
        return "-"
    if isinstance(value, tuple):
        return f"{value[0]:.0%} to {value[1]:.0%}"
    if name.startswith("pass^") or name.endswith("rate"):
        return f"{value:.1%}"
    return f"{value:,.0f}"


def table(summaries: dict[str, dict]) -> str:
    names = list(next(iter(summaries.values())))
    lines = [
        "| Metric | " + " | ".join(summaries) + " |",
        "| --- |" + " --- |" * len(summaries),
    ]
    for name in names:
        cells = (_cell(name, s[name]) for s in summaries.values())
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _load(path: Path) -> tuple[str, dict]:
    if path.is_dir():
        path = path / "results.json"
    label = path.parent.name if path.name == "results.json" else path.stem
    return label, json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", nargs="+", type=Path, help="results files or run folders")
    parser.add_argument("--tasks", help="comma-separated task ids to include")
    args = parser.parse_args()
    ids = set(args.tasks.split(",")) if args.tasks else None
    print(table({label: summarize(data, ids) for label, data in map(_load, args.results)}))


if __name__ == "__main__":
    main()
