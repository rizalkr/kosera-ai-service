#!/usr/bin/env python3
"""Export anonymized chat_feedback rows from PostgreSQL into an SFT v2 curation queue.

Usage examples:
  python3 scripts/export_feedback_to_sft.py
  python3 scripts/export_feedback_to_sft.py --rating all --limit 200
  python3 scripts/export_feedback_to_sft.py --output datasets/sft_v2/feedback_review_queue.jsonl
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any


PROJECT_DIR = Path(__file__).resolve().parent.parent
KOSERA_SPK_ENV = Path("/home/rizalkurnia/Projects/kosera-spk/.env.local")


def resolve_database_url(cli_db_url: str | None) -> str:
    """Resolve DATABASE_URL from CLI flag, environment, or kosera-spk/.env.local."""
    if cli_db_url and cli_db_url.strip():
        return cli_db_url.strip()

    env_url = os.environ.get("DATABASE_URL", "").strip()
    if env_url:
        return env_url

    if KOSERA_SPK_ENV.exists():
        for raw_line in KOSERA_SPK_ENV.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("DATABASE_URL="):
                value = line.split("=", 1)[1].strip().strip('"').strip("'")
                if value:
                    return value

    raise RuntimeError(
        "DATABASE_URL not found. Pass --database-url or set DATABASE_URL in environment."
    )


def fetch_feedback_rows(
    database_url: str,
    rating_filter: str,
    limit: int,
) -> list[dict[str, Any]]:
    """Query chat_feedback rows as JSON objects using psycopg/psycopg2 or psql CLI."""
    where_clause = ""
    if rating_filter in ("up", "down"):
        where_clause = f"WHERE rating = '{rating_filter}'"

    sql_query = f"""
    SELECT COALESCE(
      json_agg(row_to_json(t)),
      '[]'::json
    )::text
    FROM (
      SELECT
        id,
        session_hash,
        user_prompt,
        assistant_response,
        tools_used,
        rating,
        comment,
        to_char(created_at AT TIME ZONE 'UTC', 'YYYY-MM-DD"T"HH24:MI:SS"Z"') AS created_at
      FROM chat_feedback
      {where_clause}
      ORDER BY created_at DESC, id DESC
      LIMIT {int(limit)}
    ) t;
    """

    # Try psycopg (v3) or psycopg2 first if available in the active Python environment
    for module_name in ("psycopg", "psycopg2"):
        try:
            pg = __import__(module_name)
            with pg.connect(database_url) as conn:
                with conn.cursor() as cur:
                    cur.execute(sql_query)
                    row = cur.fetchone()
                    payload = row[0] if row and row[0] else "[]"
                    return json.loads(payload)
        except ImportError:
            continue

    # Fallback to psql CLI (zero third-party Python dependencies required)
    proc = subprocess.run(
        ["psql", database_url, "-X", "-A", "-t", "-c", sql_query],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"psql query failed: {proc.stderr.strip()}")

    raw_output = proc.stdout.strip() or "[]"
    return json.loads(raw_output)


def build_sft_review_record(
    row: dict[str, Any],
    system_prompt: str,
) -> dict[str, Any]:
    """Convert a chat_feedback DB row into an SFT v2 review-queue JSONL item."""
    rating = str(row.get("rating", "down"))
    tools_used = row.get("tools_used")
    if not isinstance(tools_used, list):
        tools_used = []

    category = (
        "feedback_downvoted_NeedsRewrite"
        if rating == "down"
        else "feedback_upvoted_Candidate"
    )

    return {
        "id": f"feedback_{row.get('id')}",
        "category": category,
        "split": "review_queue",
        "curation_status": "needs_human_review" if rating == "down" else "candidate_positive",
        "feedback_meta": {
            "feedback_id": row.get("id"),
            "session_hash": row.get("session_hash"),
            "rating": rating,
            "tools_used": tools_used,
            "comment": row.get("comment"),
            "created_at": row.get("created_at"),
        },
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": str(row.get("user_prompt", "")).strip()},
            {"role": "assistant", "content": str(row.get("assistant_response", "")).strip()},
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export anonymized chat_feedback rows into an SFT v2 JSONL review queue."
    )
    parser.add_argument(
        "--database-url",
        default=None,
        help="PostgreSQL connection URL (defaults to DATABASE_URL or kosera-spk/.env.local)",
    )
    parser.add_argument(
        "--rating",
        choices=["down", "up", "all"],
        default="down",
        help="Filter feedback rating to export (default: down)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=500,
        help="Maximum number of feedback rows to export (default: 500)",
    )
    parser.add_argument(
        "--output",
        default=str(PROJECT_DIR / "datasets" / "sft_v2" / "feedback_review_queue.jsonl"),
        help="Output JSONL path for SFT v2 review queue",
    )
    args = parser.parse_args()

    system_prompt_path = PROJECT_DIR / "configs" / "system_prompt.txt"
    system_prompt = (
        system_prompt_path.read_text(encoding="utf-8").strip()
        if system_prompt_path.exists()
        else "Kamu adalah Asisten AI Kosera SPK."
    )

    db_url = resolve_database_url(args.database_url)
    rows = fetch_feedback_rows(db_url, args.rating, args.limit)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    exported_count = 0
    down_count = 0
    up_count = 0

    with output_path.open("w", encoding="utf-8") as f:
        for row in rows:
            record = build_sft_review_record(row, system_prompt)
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            exported_count += 1
            if row.get("rating") == "down":
                down_count += 1
            elif row.get("rating") == "up":
                up_count += 1

    print(
        json.dumps(
            {
                "status": "ok",
                "rating_filter": args.rating,
                "exported": exported_count,
                "downvoted": down_count,
                "upvoted": up_count,
                "output_path": str(output_path),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"[export_feedback_to_sft] ERROR: {exc}", file=sys.stderr)
        sys.exit(1)
