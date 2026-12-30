"""
Rewrite a messy product description into a short, consistent summary with an LLM.

The same prompt is used to prepare the training data AND, later, on any new product we
want to price. A model only works well on text shaped like the text it learned from.
"""

MODEL = "openai/gpt-oss-20b"  # open-weights model, hosted by Groq: nothing to download

SYSTEM_PROMPT = """Create a concise description of a product. Respond only in this format. Do not include part numbers.
Title: Rewritten short precise title
Category: eg Electronics
Brand: Brand name
Description: 1 sentence description
Details: 1 sentence on features"""


def request_body(text: str) -> dict:
    """One rewrite request. Live calls and batch jobs both send exactly this."""
    return {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": text},
        ],
        "reasoning_effort": "low",  # summarising needs little thinking, and thinking is billed
    }


def summarize(client, text: str) -> tuple[str, int, int]:
    """Rewrite one product now. Returns (summary, input tokens, output tokens)."""
    response = client.chat.completions.create(**request_body(text))
    usage = response.usage
    return response.choices[0].message.content, usage.prompt_tokens, usage.completion_tokens
