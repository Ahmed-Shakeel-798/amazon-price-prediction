"""
Load a whole category in parallel: read the JSONL in chunks of lines and let
several worker processes parse them at the same time.

Why processes and not threads? Parsing is pure Python CPU work (json.loads,
regexes, pydantic). Python's GIL lets only one thread run Python code at a time,
so threads wouldn't help. Separate processes each have their own interpreter
and really run in parallel, one per CPU core.
"""

import json
import os
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import Iterator

from tqdm.auto import tqdm

from pricer.items import Item
from pricer.parser import parse
from pricer.raw import download

CHUNK_SIZE = 1000                       # lines per task sent to a worker
WORKERS = max((os.cpu_count() or 2) - 1, 1)  # leave one core for the main process


def parse_chunk(lines: list[str], category: str) -> list[Item]:
    """Runs inside a worker: raw JSON lines -> the Items that pass the parser."""
    items = []
    for line in lines:
        item = parse(json.loads(line), category)
        if item is not None:
            items.append(item)
    return items


def chunks(path: Path, size: int = CHUNK_SIZE) -> Iterator[list[str]]:
    """Read the file lazily, yielding lists of `size` lines."""
    with open(path, encoding="utf-8") as f:
        chunk = []
        for line in f:
            chunk.append(line)
            if len(chunk) == size:
                yield chunk
                chunk = []
        if chunk:
            yield chunk


class ItemLoader:
    def __init__(self, category: str):
        self.category = category
        self.total = 0      # raw products read
        self.minutes = 0.0  # time taken by the last load

    def load(self, workers: int = WORKERS) -> list[Item]:
        start = datetime.now()
        print(f"Loading {self.category}", flush=True)
        path = download(self.category)
        results, self.total = [], 0

        if workers <= 1:  # sequential, for comparison
            for chunk in tqdm(chunks(path), desc=self.category, unit="chunk"):
                self.total += len(chunk)
                results.extend(parse_chunk(chunk, self.category))
        else:
            # Keep a bounded queue of tasks in flight. Executor.map would read the
            # WHOLE file into memory up front to create every task at once; with a
            # 5 GB file that's a crash. The deque also keeps results in file order.
            in_flight = deque()
            with ProcessPoolExecutor(max_workers=workers) as pool:
                for chunk in tqdm(chunks(path), desc=self.category, unit="chunk"):
                    self.total += len(chunk)
                    in_flight.append(pool.submit(parse_chunk, chunk, self.category))
                    if len(in_flight) >= workers * 4:
                        results.extend(in_flight.popleft().result())
                while in_flight:
                    results.extend(in_flight.popleft().result())

        self.minutes = (datetime.now() - start).total_seconds() / 60
        print(f"Completed {self.category}: {len(results):,} of {self.total:,} kept "
              f"in {self.minutes:.1f} mins", flush=True)
        return results


def save_items(items: list[Item], path: Path) -> None:
    """One Item per line as JSON: a checkpoint so we never have to re-parse."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for item in items:
            f.write(item.model_dump_json() + "\n")


def load_items(path: Path) -> list[Item]:
    with open(path, encoding="utf-8") as f:
        return [Item.model_validate_json(line) for line in f]
