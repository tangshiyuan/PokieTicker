"""Check and collect results from the configured provider Batch API.

Usage: python -m backend.batch_collect <batch_id>
"""

import json
import sys

from backend.ai import get_provider
from backend.database import ensure_schema, get_conn
from backend.pipeline.layer1 import save_layer1_response


def check_status(batch_id: str) -> dict:
    """Check batch status."""
    ensure_schema()
    provider_name = _get_batch_provider(batch_id)
    provider = get_provider(provider_name)
    batch = provider.get_batch_status(batch_id)

    conn = get_conn()
    conn.execute(
        "UPDATE batch_jobs SET status = ? WHERE batch_id = ?",
        (batch.status, batch_id),
    )
    conn.commit()
    conn.close()

    return {
        "status": batch.status,
        "processing": batch.request_counts.get("processing", 0),
        "succeeded": batch.request_counts.get("succeeded", 0),
        "errored": batch.request_counts.get("errored", 0),
        "canceled": batch.request_counts.get("canceled", 0),
        "expired": batch.request_counts.get("expired", 0),
    }


def collect_results(batch_id: str) -> dict:
    """Collect results from a completed batch."""
    ensure_schema()
    provider_name = _get_batch_provider(batch_id)
    provider = get_provider(provider_name)
    conn = get_conn()

    # Load mapping
    rows = conn.execute(
        "SELECT custom_id, symbol, article_ids FROM batch_request_map WHERE batch_id = ?",
        (batch_id,),
    ).fetchall()

    mapping = {}
    for r in rows:
        mapping[r["custom_id"]] = {
            "symbol": r["symbol"],
            "article_ids": json.loads(r["article_ids"]),
        }

    stats = {"processed": 0, "relevant": 0, "irrelevant": 0, "errors": 0}

    for result in provider.iter_batch_results(batch_id):
        custom_id = result.custom_id
        info = mapping.get(custom_id)
        if not info:
            stats["errors"] += 1
            continue

        symbol = info["symbol"]
        article_ids = info["article_ids"]

        if result.error:
            stats["errors"] += len(article_ids)
            continue

        try:
            chunk_stats = save_layer1_response(conn, symbol, article_ids, result.text)
            for key, value in chunk_stats.items():
                stats[key] += value
        except (json.JSONDecodeError, KeyError) as e:
            print(f"  Parse error for {custom_id}: {e}")
            stats["errors"] += len(article_ids)

    conn.execute(
        "UPDATE batch_jobs SET status = 'collected', completed = ?, finished_at = datetime('now') WHERE batch_id = ?",
        (stats["processed"], batch_id),
    )
    conn.commit()
    conn.close()

    return stats


def main():
    ensure_schema()
    if len(sys.argv) < 2:
        print("Usage: python -m backend.batch_collect <batch_id>")
        # If no batch_id, show all batch jobs
        conn = get_conn()
        jobs = conn.execute("SELECT * FROM batch_jobs ORDER BY created_at DESC").fetchall()
        conn.close()
        if jobs:
            print("\nExisting batch jobs:")
            for j in jobs:
                provider = j["provider"] if "provider" in j.keys() else "anthropic"
                print(f"  {j['batch_id']}  provider={provider}  status={j['status']}  total={j['total']}  created={j['created_at']}")
        return

    batch_id = sys.argv[1]

    print(f"Checking batch: {batch_id}")
    status = check_status(batch_id)
    print(f"Status: {status['status']}")
    print(f"  Succeeded: {status['succeeded']}")
    print(f"  Processing: {status['processing']}")
    print(f"  Errored: {status['errored']}")

    if status["status"] == "ended":
        print("\nBatch completed! Collecting results...")
        stats = collect_results(batch_id)
        print(f"\n=== Results ===")
        print(f"Processed: {stats['processed']}")
        print(f"Relevant: {stats['relevant']}")
        print(f"Irrelevant: {stats['irrelevant']}")
        print(f"Errors: {stats['errors']}")
    elif status["status"] == "in_progress":
        print("\nBatch still processing. Run this command again later.")
    else:
        print(f"\nBatch status: {status['status']}")


def _get_batch_provider(batch_id: str) -> str:
    conn = get_conn()
    row = conn.execute("SELECT provider FROM batch_jobs WHERE batch_id = ?", (batch_id,)).fetchone()
    conn.close()
    return row["provider"] if row and row["provider"] else "anthropic"


if __name__ == "__main__":
    main()
