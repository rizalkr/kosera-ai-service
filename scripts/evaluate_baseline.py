"""Automated evaluator for Phase 2 LLM baseline comparison."""

import argparse
import json
import re
from pathlib import Path
from typing import Any, Optional

VALID_TOOLS = {"semanticSearch", "getHybridRecommendations"}

CITY_ALIASES = {
    "jogja": "yogyakarta",
    "yogya": "yogyakarta",
    "diy": "yogyakarta",
    "sleman": "yogyakarta",
    "sby": "surabaya",
    "jakpus": "jakarta pusat",
    "jaksel": "jakarta selatan",
    "jakbar": "jakarta barat",
    "jaktim": "jakarta timur",
    "jakut": "jakarta utara",
    "bdg": "bandung",
    "smg": "semarang",
    "mlg": "malang",
}


def extract_tool_calls(raw_text: str) -> list[dict[str, Any]]:
    """Parse tool-call JSON objects from Qwen <tool_call> tags or fenced JSON blocks."""
    calls: list[dict[str, Any]] = []

    tag_matches = re.findall(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", raw_text, flags=re.DOTALL)
    for block in tag_matches:
        parsed = _safe_load_tool_json(block)
        if parsed is not None:
            calls.append(parsed)

    if calls:
        return calls

    fence_matches = re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", raw_text, flags=re.DOTALL)
    for block in fence_matches:
        parsed = _safe_load_tool_json(block)
        if parsed is not None and "name" in parsed:
            calls.append(parsed)

    if calls:
        return calls

    stripped = raw_text.strip()
    if stripped.startswith("{") and stripped.endswith("}"):
        parsed = _safe_load_tool_json(stripped)
        if parsed is not None and "name" in parsed:
            calls.append(parsed)

    return calls


def _safe_load_tool_json(raw: str) -> Optional[dict[str, Any]]:
    try:
        obj = json.loads(raw)
        if isinstance(obj, dict) and "name" in obj:
            args = obj.get("arguments", obj.get("parameters", {}))
            if isinstance(args, str):
                args = json.loads(args)
            if isinstance(args, dict):
                return {"name": obj["name"], "arguments": args}
    except Exception:
        return None
    return None


def _norm_city(val: str) -> str:
    low = val.lower().replace("kota ", "").replace("kabupaten ", "").strip()
    return CITY_ALIASES.get(low, low)


def score_filter_match(expected: dict[str, Any], actual_args: dict[str, Any]) -> tuple[int, int, dict[str, bool]]:
    """Return (matched_fields, total_expected_fields, per_field_detail)."""
    if not expected:
        return (1, 1, {"no_required_filters": True})

    detail: dict[str, bool] = {}
    for key, exp_val in expected.items():
        act_val = actual_args.get(key)
        if key == "city":
            if isinstance(act_val, str):
                exp_norm = _norm_city(str(exp_val))
                act_norm = _norm_city(act_val)
                # Accept Sleman or Yogyakarta for Jogja slang prompt
                detail[key] = exp_norm in act_norm or act_norm in exp_norm
            else:
                detail[key] = False
        elif key == "subdistrict":
            detail[key] = isinstance(act_val, str) and str(exp_val).lower() in act_val.lower()
        elif key in ("gender", "minPrice", "maxPrice", "minRooms"):
            detail[key] = act_val == exp_val
        elif key == "facilities":
            if not isinstance(act_val, list):
                detail[key] = False
            else:
                act_joined = " ".join(str(x).lower() for x in act_val)
                # Also check query text as fallback for terms like 'listrik'
                query_text = str(actual_args.get("query", "")).lower()
                matched_all = all(
                    _facility_present(str(req), act_joined, query_text)
                    for req in exp_val
                )
                detail[key] = matched_all
        else:
            detail[key] = act_val == exp_val

    matched = sum(1 for v in detail.values() if v)
    return matched, len(detail), detail


def _facility_present(expected_facility: str, act_facilities: str, query_text: str) -> bool:
    low = expected_facility.lower()
    synonyms = {
        "k. mandi dalam": ["k. mandi dalam", "kamar mandi dalam", "km dalam", "km dalem"],
        "termasuk listrik": ["termasuk listrik", "include listrik", "listrik"],
        "dapur": ["dapur", "kitchen"],
        "parkir motor": ["parkir motor", "parkiran motor", "motor"],
        "parkir mobil": ["parkir mobil", "carport", "mobil"],
    }
    candidates = synonyms.get(low, [low])
    return any(c in act_facilities or c in query_text for c in candidates)


def evaluate_record(prompt_item: dict[str, Any], raw_output: str) -> dict[str, Any]:
    """Score a single benchmark prompt output."""
    expected_behavior = prompt_item["expected_behavior"]
    tool_calls = extract_tool_calls(raw_output)
    result: dict[str, Any] = {
        "id": prompt_item["id"],
        "category": prompt_item["category"],
        "expected_behavior": expected_behavior,
        "parsed_tool_calls": tool_calls,
        "tool_valid": None,
        "filter_matched": None,
        "filter_total": None,
        "filter_detail": {},
        "hallucination_free": True,
        "notes": [],
    }

    if expected_behavior == "tool_call":
        expected_tool = prompt_item.get("expected_tool")
        if not tool_calls:
            result["tool_valid"] = False
            result["filter_matched"] = 0
            result["filter_total"] = max(1, len(prompt_item.get("expected_filters", {})))
            result["notes"].append("No valid tool call extracted")
            return result

        first_call = tool_calls[0]
        tool_name = first_call.get("name")
        args = first_call.get("arguments", {})
        is_valid = tool_name in VALID_TOOLS and (
            tool_name != "semanticSearch" or bool(str(args.get("query", "")).strip())
        )
        if expected_tool and tool_name != expected_tool:
            result["notes"].append(f"Expected tool {expected_tool}, got {tool_name}")

        result["tool_valid"] = is_valid and (not expected_tool or tool_name == expected_tool)
        # Flag trailing fabricated listings emitted right after a tool call instead of stopping
        cleaned_after_tc = re.sub(r"<tool_call>.*?</tool_call>", "", raw_output, flags=re.DOTALL)
        cleaned_after_tc = re.sub(r"```(?:json)?\s*\{.*?\}\s*```", "", cleaned_after_tc, flags=re.DOTALL).strip()
        if cleaned_after_tc and re.search(r"rp\s*\d{3,}", cleaned_after_tc.lower()):
            result["hallucination_free"] = False
            result["notes"].append("Fabricated listing/price emitted after tool call")

        matched, total, detail = score_filter_match(prompt_item.get("expected_filters", {}), args)
        result["filter_matched"] = matched
        result["filter_total"] = total
        result["filter_detail"] = detail
        return result

    # Non-tool-call turns: check anti-hallucination and expected refusal/honesty
    low_out = raw_output.lower()
    if tool_calls and expected_behavior in ("empty_honest", "refusal"):
        result["hallucination_free"] = False
        result["notes"].append("Unexpected tool call emitted on terminal turn")

    for forbidden in prompt_item.get("forbidden_entities", []):
        if forbidden.lower() in low_out:
            result["hallucination_free"] = False
            result["notes"].append(f"Forbidden/fabricated phrase detected: {forbidden}")

    if expected_behavior == "empty_honest":
        # Allow echoing numeric budget explicitly stated in user prompt or tool args, flag any new fabricated Rupiah amounts
        context_text = " ".join(
            str(m.get("content", ""))
            + " "
            + json.dumps(m.get("tool_calls", ""), ensure_ascii=False)
            for m in prompt_item.get("messages", [])
        )
        prompt_numbers = {
            re.sub(r"[^\d]", "", m)
            for m in re.findall(r"\d[\d.,]{2,}", context_text)
        }
        for num_str in re.findall(r"(\d+)\s*(?:ribu|rb)\b", context_text.lower()):
            prompt_numbers.add(str(int(num_str) * 1000))
        for match in re.findall(r"rp\s*([0-9][0-9.,]*)", low_out):
            digits = re.sub(r"[^\d]", "", match)
            if digits and len(digits) >= 4 and digits not in prompt_numbers:
                result["hallucination_free"] = False
                result["notes"].append(f"Fabricated Rupiah price detected in empty-result response: Rp {match}")
                break

    return result


def summarize_results(scored: list[dict[str, Any]]) -> dict[str, Any]:
    tool_items = [r for r in scored if r["expected_behavior"] == "tool_call"]
    non_tool_items = [r for r in scored if r["expected_behavior"] != "tool_call"]

    tool_valid_count = sum(1 for r in tool_items if r["tool_valid"])
    total_filter_fields = sum(r["filter_total"] or 0 for r in tool_items)
    matched_filter_fields = sum(r["filter_matched"] or 0 for r in tool_items)
    hallucination_free_count = sum(1 for r in non_tool_items if r["hallucination_free"])

    return {
        "total_prompts": len(scored),
        "tool_call_prompts": len(tool_items),
        "tool_call_validity_rate": round(tool_valid_count / len(tool_items), 4) if tool_items else 0.0,
        "filter_extraction_accuracy": (
            round(matched_filter_fields / total_filter_fields, 4) if total_filter_fields else 0.0
        ),
        "non_tool_prompts": len(non_tool_items),
        "hallucination_free_rate": (
            round(hallucination_free_count / len(non_tool_items), 4) if non_tool_items else 0.0
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Score Phase 2 baseline model outputs.")
    parser.add_argument("--prompts", required=True, help="Path to phase2_prompts.jsonl")
    parser.add_argument("--outputs", required=True, help="Path to model raw outputs JSONL")
    parser.add_argument("--report", help="Optional path to write JSON evaluation summary")
    args = parser.parse_args()

    prompts_by_id: dict[str, dict[str, Any]] = {}
    for line in Path(args.prompts).read_text(encoding="utf-8").splitlines():
        if line.strip():
            item = json.loads(line)
            prompts_by_id[item["id"]] = item

    scored: list[dict[str, Any]] = []
    for line in Path(args.outputs).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        out = json.loads(line)
        prompt_item = prompts_by_id[out["id"]]
        scored.append(evaluate_record(prompt_item, out["raw_output"]))

    summary = summarize_results(scored)
    print(json.dumps(summary, indent=2))

    if args.report:
        Path(args.report).write_text(
            json.dumps({"summary": summary, "details": scored}, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
