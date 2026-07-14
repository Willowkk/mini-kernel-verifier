#!/usr/bin/env python3
from __future__ import annotations

import json
from pathlib import Path

import jsonschema
import yaml


def main() -> int:
    root = Path(__file__).resolve().parent.parent
    for path in sorted((root / "schemas").glob("*.schema.json")):
        schema = json.loads(path.read_text(encoding="utf-8"))
        jsonschema.Draft202012Validator.check_schema(schema)
        print(f"[PASS] {path.relative_to(root)}")
    task_schema = json.loads((root / "schemas" / "task-card.schema.json").read_text())
    candidate_schema = json.loads((root / "schemas" / "candidate.schema.json").read_text())
    baseline_schema = json.loads((root / "schemas" / "baseline.schema.json").read_text())
    benchmark_schema = json.loads((root / "schemas" / "benchmark.schema.json").read_text())
    profile_comparison_schema = json.loads(
        (root / "schemas" / "profile-comparison.schema.json").read_text()
    )
    for path in sorted((root / "tasks").glob("*.yaml")):
        jsonschema.Draft202012Validator(task_schema).validate(
            yaml.safe_load(path.read_text(encoding="utf-8"))
        )
        print(f"[PASS] {path.relative_to(root)}")
    for path in sorted((root / "candidates").glob("*/*/candidate.yaml")):
        jsonschema.Draft202012Validator(candidate_schema).validate(
            yaml.safe_load(path.read_text(encoding="utf-8"))
        )
        print(f"[PASS] {path.relative_to(root)}")
    for path in sorted((root / "baselines").glob("*.json")):
        if path.name.endswith(".pending.json"):
            continue
        baseline = json.loads(path.read_text(encoding="utf-8"))
        jsonschema.Draft202012Validator(baseline_schema).validate(baseline)
        jsonschema.Draft202012Validator(benchmark_schema).validate(baseline["benchmark"])
        print(f"[PASS] {path.relative_to(root)}")
    for path in sorted((root / "docs" / "evidence").glob("*_profile_comparison.json")):
        jsonschema.Draft202012Validator(profile_comparison_schema).validate(
            json.loads(path.read_text(encoding="utf-8"))
        )
        print(f"[PASS] {path.relative_to(root)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
