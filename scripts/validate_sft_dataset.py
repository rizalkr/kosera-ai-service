"""Validate Phase 3 SFT JSONL splits for schema validity, leakage, and groundedness."""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any


def parse_idr_amounts(text: str) -> list[int]:
    amounts: list[int] = []
    for match in re.findall(r"Rp\s*([0-9][0-9.,]*)", text, flags=re.IGNORECASE):
        digits = re.sub(r"[^\d]", "", match)
        if digits and len(digits) >= 5:
            amounts.append(int(digits))
    return amounts


def validate_tool_call(tc: dict[str, Any], schema_by_name: dict[str, dict[str, Any]]) -> list[str]:
    errs: list[str] = []
    fn = tc.get("function")
    if not isinstance(fn, dict):
        return ["tool_call missing function dict"]
    name = fn.get("name")
    if name not in schema_by_name:
        return [f"unknown tool name: {name}"]

    args = fn.get("arguments")
    if not isinstance(args, dict):
        return [f"tool {name} arguments must be a dict for Qwen2.5 chat_template, got {type(args).__name__}"]

    param_schema = schema_by_name[name]["parameters"]
    props = param_schema.get("properties", {})
    required = param_schema.get("required", [])

    for req in required:
        if req not in args or not str(args[req]).strip():
            errs.append(f"tool {name} missing required arg: {req}")

    for k, v in args.items():
        if k not in props:
            errs.append(f"tool {name} unexpected arg: {k}")
            continue
        expected_type = props[k].get("type")
        if expected_type == "string" and not isinstance(v, str):
            errs.append(f"tool {name}.{k} expected string, got {type(v).__name__}")
        elif expected_type == "integer" and (not isinstance(v, int) or isinstance(v, bool)):
            errs.append(f"tool {name}.{k} expected integer, got {type(v).__name__}")
        elif expected_type == "number" and (not isinstance(v, (int, float)) or isinstance(v, bool)):
            errs.append(f"tool {name}.{k} expected number, got {type(v).__name__}")
        elif expected_type == "array" and not isinstance(v, list):
            errs.append(f"tool {name}.{k} expected array, got {type(v).__name__}")
        if "enum" in props[k] and v not in props[k]["enum"]:
            errs.append(f"tool {name}.{k}={v} not in enum {props[k]['enum']}")

    return errs


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate Phase 3 SFT JSONL splits.")
    parser.add_argument(
        "--dataset-dir",
        default="/home/rizalkurnia/Projects/kosera-ai-service/datasets/sft_v1",
        help="Directory containing train.jsonl, val.jsonl, test.jsonl",
    )
    parser.add_argument(
        "--project-dir",
        default="/home/rizalkurnia/Projects/kosera-ai-service",
        help="Root of kosera-ai-service",
    )
    args = parser.parse_args()

    dataset_dir = Path(args.dataset_dir)
    project_dir = Path(args.project_dir)
    tool_schemas = json.loads((project_dir / "configs" / "tool_schemas.json").read_text(encoding="utf-8"))
    schema_by_name = {t["function"]["name"]: t["function"] for t in tool_schemas}

    phase2_prompts: set[str] = set()
    p2_path = project_dir / "benchmarks" / "phase2_prompts.jsonl"
    if p2_path.exists():
        for line in p2_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                obj = json.loads(line)
                for m in obj.get("messages", []):
                    if m.get("role") == "user":
                        phase2_prompts.add(m["content"].strip().lower())

    errors: list[str] = []
    prompts_by_split: dict[str, set[str]] = {}
    entities_by_split: dict[str, set[str]] = {}
    counts: dict[str, int] = {}

    for split in ("train", "val", "test"):
        path = dataset_dir / f"{split}.jsonl"
        if not path.exists():
            errors.append(f"Missing split file: {path}")
            continue

        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        counts[split] = len(rows)
        prompts_by_split[split] = set()
        entities_by_split[split] = set()

        for row in rows:
            rid = row.get("id", "<no-id>")
            cat = row.get("category", "")
            msgs = row.get("messages", [])
            if not msgs or msgs[0].get("role") != "system":
                errors.append(f"{rid}: first message must be system")
                continue

            if msgs[-1].get("role") != "assistant" or not msgs[-1].get("content", "").strip():
                errors.append(f"{rid}: final message must be non-empty assistant response")

            first_user = next((m["content"].strip().lower() for m in msgs if m.get("role") == "user"), "")
            if first_user in phase2_prompts:
                errors.append(f"{rid}: overlaps with Phase 2 benchmark prompt")
            if first_user in prompts_by_split[split]:
                errors.append(f"{rid}: duplicate first user prompt within {split}")
            prompts_by_split[split].add(first_user)

            seen_prices: set[int] = set()
            seen_titles: set[str] = set()

            for i, m in enumerate(msgs):
                role = m.get("role")
                if role == "assistant" and m.get("tool_calls"):
                    if cat in ("out_of_scope_refusal", "prompt_injection_refusal"):
                        errors.append(f"{rid}: unexpected tool call in refusal category {cat}")
                    for tc in m["tool_calls"]:
                        for e in validate_tool_call(tc, schema_by_name):
                            errors.append(f"{rid} msg[{i}]: {e}")

                elif role == "tool":
                    try:
                        payload = json.loads(m["content"])
                    except Exception as exc:
                        errors.append(f"{rid} msg[{i}]: invalid tool JSON ({exc})")
                        continue
                    results = payload.get("results", [])
                    for item in results:
                        title = item.get("title", "")
                        if title:
                            seen_titles.add(title)
                            entities_by_split[split].add(title.lower())
                        if "priceMonthly" in item:
                            seen_prices.add(int(item["priceMonthly"]))
                    # Verify SPK hybrid math when weights are present
                    if "weights" in payload and results:
                        w_pm = payload["weights"]["profileMatching"]
                        w_ai = payload["weights"]["semanticAI"]
                        prev_score = 999.0
                        for item in results:
                            expected_h = round(w_pm * item["profileMatchingScore"] + w_ai * item["semanticScore"], 4)
                            if abs(expected_h - item["hybridScore"]) > 1e-4:
                                errors.append(f"{rid}: hybridScore mismatch ({item['hybridScore']} != {expected_h})")
                            if item["hybridScore"] > prev_score:
                                errors.append(f"{rid}: hybrid results not sorted descending")
                            prev_score = item["hybridScore"]

                elif role == "assistant" and not m.get("tool_calls"):
                    content = m.get("content", "")
                    if cat == "empty_result_honest":
                        if parse_idr_amounts(content):
                            errors.append(f"{rid}: Rupiah amount detected in empty_result_honest response")
                    elif seen_prices:
                        for amt in parse_idr_amounts(content):
                            if amt not in seen_prices:
                                errors.append(f"{rid}: assistant mentioned price {amt} not in tool output {sorted(seen_prices)}")
                        if seen_titles and not any(t in content for t in seen_titles):
                            errors.append(f"{rid}: assistant response did not cite any retrieved kos title")

    # Cross-split overlap checks
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        p_overlap = prompts_by_split.get(a, set()) & prompts_by_split.get(b, set())
        if p_overlap:
            errors.append(f"Prompt overlap between {a} and {b}: {len(p_overlap)}")
        e_overlap = entities_by_split.get(a, set()) & entities_by_split.get(b, set())
        if e_overlap:
            errors.append(f"Kos entity overlap between {a} and {b}: {len(e_overlap)}")

    report = {
        "status": "PASS" if not errors else "FAIL",
        "counts": counts,
        "unique_entities": {k: len(v) for k, v in entities_by_split.items()},
        "error_count": len(errors),
        "sample_errors": errors[:20],
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if errors:
        sys.exit(1)


if __name__ == "__main__":
    main()
