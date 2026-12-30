"""
Rewrite a messy product description into a short, consistent summary with an LLM.

The same prompt is used to prepare the training data AND, later, on any new product we
want to price. A model only works well on text shaped like the text it learned from.

The LLM runs on your own machine with Ollama: free, no API key, works offline.
"""

import json
from urllib.request import Request, urlopen

MODEL = "gemma3:1b"  # about 800 MB; any model shown by `ollama list` also works
URL = "http://localhost:11434/api/chat"

SYSTEM_PROMPT = """Create a concise description of a product. Respond only in this format. Do not include part numbers.
Title: Rewritten short precise title
Category: eg Electronics
Brand: Brand name
Description: 1 sentence description
Details: 1 sentence on features"""


def summarize(text: str, model: str = MODEL) -> tuple[str, float]:
    """Rewrite one product. Returns (summary, seconds taken)."""
    body = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": text},
        ],
        "stream": False,
        "options": {"temperature": 0.2},  # low: stick to the facts
    }
    request = Request(URL, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urlopen(request, timeout=600) as response:
        reply = json.load(response)
    return reply["message"]["content"], reply.get("total_duration", 0) / 1e9
