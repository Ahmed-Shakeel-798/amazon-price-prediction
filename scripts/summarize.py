"""
Day 2: rewrite every product in the lite dataset with a Groq batch job.

    uv run python -m scripts.summarize submit            # upload the jobs (--limit 20 for a trial)
    uv run python -m scripts.summarize collect           # download whatever has finished
    uv run python -m scripts.summarize push <hf-user>    # upload <hf-user>/items_lite

Needs GROQ_API_KEY (on a plan that includes batch jobs) and HF_TOKEN in .env.
Nothing runs on your machine, so you can close it between commands. Finished
results stay in data/summaries/, and running submit again only sends what is missing.
"""

import argparse
import json
from pathlib import Path

from dotenv import load_dotenv
from groq import Groq

from pricer.items import Item
from pricer.preprocessor import request_body

SOURCE = "items_raw_lite"
TARGET = "items_lite"
SPLITS = ("train", "validation", "test", "test_real")
CHUNK = 1_000
WORK = Path("data/summaries")
PENDING = WORK / "pending.json"  # ids of batches Groq is still working on


def load_splits(user: str) -> dict[str, list[Item]]:
    """Download the raw lite dataset and number the items, so results can be matched back."""
    splits = dict(zip(SPLITS, Item.from_hub(f"{user}/{SOURCE}", SPLITS)))
    for index, item in enumerate(item for items in splits.values() for item in items):
        item.id = index
    return splits


def finished() -> dict[int, str]:
    """id -> summary, for every successful line in every downloaded result file."""
    done = {}
    for path in WORK.glob("out_*.jsonl"):
        for line in path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            response = row.get("response") or {}
            if response.get("status_code") == 200:
                summary = response["body"]["choices"][0]["message"]["content"]
                if summary:
                    done[int(row["custom_id"])] = summary
    return done


def pending() -> list[str]:
    return json.loads(PENDING.read_text()) if PENDING.exists() else []


def submit(groq: Groq, items: list[Item], limit: int | None) -> None:
    if pending():
        raise SystemExit("Batches are still running: use `collect` first, so nothing is paid for twice.")
    done = finished()
    todo = [item for item in items if item.id not in done][:limit]
    print(f"{len(done):,} already done, sending {len(todo):,}")
    batch_ids = []
    for start in range(0, len(todo), CHUNK):
        path = WORK / "in.jsonl"
        with path.open("w", encoding="utf-8") as f:
            for item in todo[start : start + CHUNK]:
                line = {"custom_id": str(item.id), "method": "POST",
                        "url": "/v1/chat/completions", "body": request_body(item.full)}
                f.write(json.dumps(line) + "\n")
        with path.open("rb") as f:
            file_id = groq.files.create(file=f, purpose="batch").id
        batch = groq.batches.create(
            completion_window="24h", endpoint="/v1/chat/completions", input_file_id=file_id
        )
        batch_ids.append(batch.id)
        PENDING.write_text(json.dumps(batch_ids))  # saved each time, so a crash loses nothing
        print(f"  submitted {batch.id}")


def collect(groq: Groq) -> None:
    waiting = []
    for batch_id in pending():
        batch = groq.batches.retrieve(batch_id)
        if batch.status in ("completed", "expired", "cancelled") and batch.output_file_id:
            groq.files.content(batch.output_file_id).write_to_file(WORK / f"out_{batch_id}.jsonl")
        elif batch.status not in ("completed", "expired", "cancelled", "failed"):
            waiting.append(batch_id)
        print(f"  {batch_id}: {batch.status}")
    PENDING.write_text(json.dumps(waiting))
    print(f"{len(finished()):,} summaries ready, {len(waiting)} batches still running")


def push(splits: dict[str, list[Item]], user: str) -> None:
    done = finished()
    items = [item for items in splits.values() for item in items]
    missing = sum(item.id not in done for item in items)
    if missing:
        raise SystemExit(f"{missing:,} products have no summary yet: run submit, then collect.")
    for item in items:
        item.summary, item.full, item.id = done[item.id], None, None
    Item.push_to_hub(f"{user}/{TARGET}", splits["train"], splits["validation"], splits["test"],
                     test_real=splits["test_real"])
    print(f"Pushed {user}/{TARGET}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["submit", "collect", "push"])
    parser.add_argument("user", nargs="?", default="Ahmed-Shakeel-798", help="your Hugging Face username")
    parser.add_argument("--limit", type=int, help="only send this many (for a cheap trial)")
    args = parser.parse_args()

    load_dotenv(override=True)
    WORK.mkdir(parents=True, exist_ok=True)

    if args.command == "collect":
        collect(Groq())
        return
    splits = load_splits(args.user)
    if args.command == "submit":
        submit(Groq(), [item for items in splits.values() for item in items], args.limit)
    else:
        push(splits, args.user)


if __name__ == "__main__":
    main()
