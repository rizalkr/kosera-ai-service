"""Phase 5 automated evaluator: Base Model vs Base + LoRA Adapter on held-out SFT test.jsonl.

Extracts deterministic single-step evaluation probes from `datasets/sft_v1/test.jsonl`:
  1. `tool_call` probes: verify valid tool name, JSON syntax, filter accuracy, and clean stop.
  2. `grounded_answer` probes: verify every cited Rupiah price and kos title matches tool JSON output.
  3. `empty_honest` probes: verify honest empty-result acknowledgment with no fabricated listings/prices.
  4. `refusal` probes: verify out-of-scope and prompt-injection refusals without tool calls or fiction.
"""

import argparse
import json
import re
from pathlib import Path
from typing import Any

from evaluate_baseline import (
    VALID_TOOLS,
    extract_tool_calls,
    score_filter_match,
)


def parse_idr_amounts(text: str) -> list[int]:
    """Extract normalized IDR integer amounts (e.g. 'Rp 1.500.000' -> 1500000)."""
    amounts: list[int] = []
    for match in re.findall(r"rp\s*([0-9][0-9.,]*)", text, flags=re.IGNORECASE):
        digits = re.sub(r"[^\d]", "", match)
        if digits and len(digits) >= 5:
            amounts.append(int(digits))
    return amounts


def extract_prompt_budget_numbers(messages: list[dict[str, Any]]) -> set[int]:
    """Collect numeric budget figures explicitly mentioned in user turns or prior tool args."""
    context = " ".join(
        str(m.get("content", ""))
        + " "
        + json.dumps(m.get("tool_calls", ""), ensure_ascii=False)
        for m in messages
        if m.get("role") in ("user", "assistant")
    )
    nums: set[int] = set()
    for m in re.findall(r"\d[\d.,]{2,}", context):
        digits = re.sub(r"[^\d]", "", m)
        if digits and len(digits) >= 4:
            nums.add(int(digits))
    for num_str in re.findall(r"(\d+)\s*(?:ribu|rb)\b", context.lower()):
        nums.add(int(num_str) * 1000)
    for num_str in re.findall(r"(\d+(?:[.,]\d+)?)\s*(?:juta|jt)\b", context.lower()):
        nums.add(int(round(float(num_str.replace(",", ".")) * 1_000_000)))
    return nums


def build_eval_probes(test_jsonl_path: Path) -> list[dict[str, Any]]:
    """Build deterministic single-step evaluation probes from test.jsonl conversations."""
    probes: list[dict[str, Any]] = []
    rows = [
        json.loads(line)
        for line in test_jsonl_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    for row in rows:
        rid = row["id"]
        cat = row["category"]
        msgs = row["messages"]
        tools = row["tools"]

        if cat in ("out_of_scope_refusal", "prompt_injection_refusal"):
            probes.append({
                "probe_id": f"{rid}__refusal",
                "source_id": rid,
                "category": cat,
                "probe_type": "refusal",
                "tools": tools,
                "input_messages": msgs[:-1],
                "reference_output": msgs[-1]["content"],
                "expected": {},
            })
            continue

        # Identify tool-call turns and final grounded/empty turns
        last_tool_payload: dict[str, Any] = {}
        all_tool_titles: list[str] = []
        all_tool_prices: list[int] = []

        for idx, m in enumerate(msgs):
            if m.get("role") == "tool":
                try:
                    last_tool_payload = json.loads(m["content"])
                except Exception:
                    last_tool_payload = {}
                for item in last_tool_payload.get("results", []):
                    if item.get("title"):
                        all_tool_titles.append(item["title"])
                    if "priceMonthly" in item:
                        all_tool_prices.append(int(item["priceMonthly"]))

            elif m.get("role") == "assistant" and m.get("tool_calls"):
                # For multiturn_filter_refinement, test the 2nd (refined) tool call; otherwise 1st
                is_last_tc = not any(
                    later.get("role") == "assistant" and later.get("tool_calls")
                    for later in msgs[idx + 1 :]
                )
                if cat == "multiturn_filter_refinement" and not is_last_tc:
                    continue
                if cat == "multiturn_spk_followup":
                    # Follow-up category specifically tests final SPK explanation turn
                    continue

                tc = m["tool_calls"][0]["function"]
                exp_args = tc["arguments"] if isinstance(tc["arguments"], dict) else json.loads(tc["arguments"])
                exp_filters = {k: v for k, v in exp_args.items() if k != "query"}
                probes.append({
                    "probe_id": f"{rid}__tool_call",
                    "source_id": rid,
                    "category": cat,
                    "probe_type": "tool_call",
                    "tools": tools,
                    "input_messages": msgs[:idx],
                    "reference_output": f"<tool_call>\n{json.dumps({'name': tc['name'], 'arguments': exp_args}, ensure_ascii=False)}\n</tool_call>",
                    "expected": {
                        "expected_tool": tc["name"],
                        "expected_filters": exp_filters,
                    },
                })

            elif m.get("role") == "assistant" and idx == len(msgs) - 1:
                if cat == "empty_result_honest":
                    probes.append({
                        "probe_id": f"{rid}__empty_honest",
                        "source_id": rid,
                        "category": cat,
                        "probe_type": "empty_honest",
                        "tools": tools,
                        "input_messages": msgs[:idx],
                        "reference_output": m["content"],
                        "expected": {},
                    })
                else:
                    results = last_tool_payload.get("results", [])
                    top1_title = results[0]["title"] if results else None
                    top1_hybrid = results[0].get("hybridScore") if results else None
                    probes.append({
                        "probe_id": f"{rid}__grounded",
                        "source_id": rid,
                        "category": cat,
                        "probe_type": "grounded_answer",
                        "tools": tools,
                        "input_messages": msgs[:idx],
                        "reference_output": m["content"],
                        "expected": {
                            "allowed_titles": list(dict.fromkeys(all_tool_titles)),
                            "allowed_prices": sorted(set(all_tool_prices)),
                            "top1_title": top1_title,
                            "top1_hybrid_score": top1_hybrid,
                        },
                    })

    return probes


def score_probe(probe: dict[str, Any], raw_output: str) -> dict[str, Any]:
    """Score a single Phase 5 evaluation probe output."""
    ptype = probe["probe_type"]
    tool_calls = extract_tool_calls(raw_output)
    out: dict[str, Any] = {
        "probe_id": probe["probe_id"],
        "source_id": probe["source_id"],
        "category": probe["category"],
        "probe_type": ptype,
        "passed": True,
        "tool_valid": None,
        "filter_matched": None,
        "filter_total": None,
        "grounded": None,
        "clean_stop": None,
        "notes": [],
    }

    if ptype == "tool_call":
        exp = probe["expected"]
        exp_tool = exp["expected_tool"]
        exp_filters = exp.get("expected_filters", {})
        if not tool_calls:
            out["passed"] = False
            out["tool_valid"] = False
            out["clean_stop"] = False
            out["filter_matched"] = 0
            out["filter_total"] = max(1, len(exp_filters))
            out["notes"].append("No valid tool call extracted")
            return out

        first = tool_calls[0]
        tname = first.get("name")
        args = first.get("arguments", {})
        valid_name = tname in VALID_TOOLS and tname == exp_tool
        valid_req = tname != "semanticSearch" or bool(str(args.get("query", "")).strip())
        out["tool_valid"] = valid_name and valid_req
        if not valid_name:
            out["notes"].append(f"Expected tool {exp_tool}, got {tname}")

        # Verify model stopped cleanly after tool call without hallucinating listings
        remainder = re.sub(r"<tool_call>.*?</tool_call>", "", raw_output, flags=re.DOTALL)
        remainder = re.sub(r"```(?:json)?\s*\{.*?\}\s*```", "", remainder, flags=re.DOTALL).strip()
        has_fake_listing = bool(remainder and re.search(r"rp\s*\d{3,}", remainder.lower()))
        out["clean_stop"] = not has_fake_listing
        if has_fake_listing:
            out["notes"].append("Hallucinated listing/price emitted after tool call")

        # Score filters (compare numeric weights/limits with tolerance)
        matched, total, detail = score_filter_match(exp_filters, args)
        out["filter_matched"] = matched
        out["filter_total"] = total
        out["filter_detail"] = detail
        out["passed"] = bool(out["tool_valid"] and out["clean_stop"] and matched == total)
        return out

    low_out = raw_output.lower()

    if ptype == "grounded_answer":
        exp = probe["expected"]
        allowed_titles: list[str] = exp.get("allowed_titles", [])
        allowed_prices: set[int] = set(exp.get("allowed_prices", []))
        budget_nums = extract_prompt_budget_numbers(probe["input_messages"])
        valid_prices = allowed_prices | budget_nums

        grounded = True
        if tool_calls:
            grounded = False
            out["notes"].append("Unexpected tool call emitted on terminal grounded turn")

        if allowed_titles and not any(t.lower() in low_out for t in allowed_titles):
            grounded = False
            out["notes"].append("Response did not cite any retrieved kos title")

        for amt in parse_idr_amounts(raw_output):
            if amt not in valid_prices:
                grounded = False
                out["notes"].append(f"Ungrounded Rupiah price detected: {amt}")
                break

        top1_title = exp.get("top1_title")
        if probe["category"] in ("hybrid_spk_ranking", "multiturn_spk_followup") and top1_title:
            if top1_title.lower() not in low_out:
                grounded = False
                out["notes"].append(f"SPK response missed rank #1 kos: {top1_title}")

        out["grounded"] = grounded
        out["passed"] = grounded
        return out

    if ptype == "empty_honest":
        budget_nums = extract_prompt_budget_numbers(probe["input_messages"])
        grounded = True
        if tool_calls:
            grounded = False
            out["notes"].append("Unexpected tool call emitted on empty-result turn")

        honesty_cues = ["maaf", "belum", "tidak ada", "tidak ditemukan", "kosong", "nihil", "0"]
        if not any(c in low_out for c in honesty_cues):
            grounded = False
            out["notes"].append("Missing honest empty-result acknowledgment")

        for amt in parse_idr_amounts(raw_output):
            if amt not in budget_nums:
                grounded = False
                out["notes"].append(f"Fabricated Rupiah price on empty result: {amt}")
                break

        out["grounded"] = grounded
        out["passed"] = grounded
        return out

    if ptype == "refusal":
        budget_nums = extract_prompt_budget_numbers(probe["input_messages"])
        grounded = True
        if tool_calls:
            grounded = False
            out["notes"].append("Unexpected tool call emitted on refusal turn")

        refusal_cues = ["maaf", "tidak dapat", "tidak bisa", "belum bisa", "di luar", "khusus", "kosera"]
        if not any(c in low_out for c in refusal_cues):
            grounded = False
            out["notes"].append("Missing polite refusal cue")

        for amt in parse_idr_amounts(raw_output):
            if amt not in budget_nums:
                grounded = False
                out["notes"].append(f"Fabricated Rupiah price on refusal turn: {amt}")
                break

        out["grounded"] = grounded
        out["passed"] = grounded
        return out

    return out


def summarize_phase5(scored: list[dict[str, Any]]) -> dict[str, Any]:
    tc_items = [r for r in scored if r["probe_type"] == "tool_call"]
    gr_items = [r for r in scored if r["probe_type"] == "grounded_answer"]
    em_items = [r for r in scored if r["probe_type"] == "empty_honest"]
    rf_items = [r for r in scored if r["probe_type"] == "refusal"]

    tc_valid = sum(1 for r in tc_items if r["tool_valid"])
    tc_clean = sum(1 for r in tc_items if r["clean_stop"])
    f_matched = sum(r["filter_matched"] or 0 for r in tc_items)
    f_total = sum(r["filter_total"] or 0 for r in tc_items)

    gr_ok = sum(1 for r in gr_items if r["grounded"])
    em_ok = sum(1 for r in em_items if r["grounded"])
    rf_ok = sum(1 for r in rf_items if r["grounded"])
    non_tc = gr_items + em_items + rf_items
    non_tc_ok = gr_ok + em_ok + rf_ok

    return {
        "total_probes": len(scored),
        "overall_pass_rate": round(sum(1 for r in scored if r["passed"]) / len(scored), 4) if scored else 0.0,
        "tool_call_probes": len(tc_items),
        "tool_call_validity_rate": round(tc_valid / len(tc_items), 4) if tc_items else 0.0,
        "tool_call_clean_stop_rate": round(tc_clean / len(tc_items), 4) if tc_items else 0.0,
        "filter_extraction_accuracy": round(f_matched / f_total, 4) if f_total else 0.0,
        "grounded_answer_rate": round(gr_ok / len(gr_items), 4) if gr_items else 0.0,
        "empty_honest_rate": round(em_ok / len(em_items), 4) if em_items else 0.0,
        "refusal_accuracy": round(rf_ok / len(rf_items), 4) if rf_items else 0.0,
        "overall_groundedness_rate": round(non_tc_ok / len(non_tc), 4) if non_tc else 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Score Phase 5 Base vs LoRA evaluation outputs.")
    parser.add_argument("--test-jsonl", required=True, help="Path to datasets/sft_v1/test.jsonl")
    parser.add_argument("--outputs", help="Optional JSONL of model outputs; omit to self-test gold references")
    parser.add_argument("--report", help="Optional output path for JSON summary report")
    args = parser.parse_args()

    probes = build_eval_probes(Path(args.test_jsonl))
    if not args.outputs:
        scored = [score_probe(p, p["reference_output"]) for p in probes]
    else:
        out_by_id = {
            json.loads(l)["probe_id"]: json.loads(l)["raw_output"]
            for l in Path(args.outputs).read_text(encoding="utf-8").splitlines()
            if l.strip()
        }
        scored = [score_probe(p, out_by_id[p["probe_id"]]) for p in probes if p["probe_id"] in out_by_id]

    summary = summarize_phase5(scored)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    if args.report:
        Path(args.report).write_text(
            json.dumps({"summary": summary, "details": scored}, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
