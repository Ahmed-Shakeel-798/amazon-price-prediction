"""
Access to the raw Amazon Reviews 2023 product metadata on the HuggingFace Hub.

Why not `load_dataset("McAuley-Lab/Amazon-Reviews-2023", ..., trust_remote_code=True)`
like the course notebook? That relies on a dataset *loading script*, which newer
versions of `datasets` (4.x) no longer run. Reading the JSONL files directly is
also friendlier to a slow connection:

- `peek()` streams only the first N lines over HTTP (a few MB), no full download.
- `download()` uses hf_hub_download, which caches the file and resumes
  an interrupted download instead of starting over.
"""

import json
from pathlib import Path
from typing import Iterator

from huggingface_hub import HfFileSystem, hf_hub_download

REPO_ID = "McAuley-Lab/Amazon-Reviews-2023"


def remote_filename(category: str) -> str:
    return f"raw/meta_categories/meta_{category}.jsonl"


def peek(category: str, n: int = 1000) -> list[dict]:
    """Stream just the first n products of a category - no full download."""
    fs = HfFileSystem()
    rows = []
    with fs.open(f"datasets/{REPO_ID}/{remote_filename(category)}", "r", encoding="utf-8") as f:
        for line in f:
            rows.append(json.loads(line))
            if len(rows) >= n:
                break
    return rows


def download(category: str) -> Path:
    """Download (or reuse from cache) the full JSONL for a category. Resumable."""
    return Path(hf_hub_download(REPO_ID, remote_filename(category), repo_type="dataset"))


def iter_raw(category: str, limit: int | None = None) -> Iterator[dict]:
    """Yield raw product dicts from the downloaded file, one line at a time."""
    path = download(category) # downloads the whole file actually.
    with open(path, encoding="utf-8") as f: # opens the local file
        for i, line in enumerate(f):
            if limit is not None and i >= limit: # stop the read early
                break
            yield json.loads(line) # hand back one product, returns a dict
