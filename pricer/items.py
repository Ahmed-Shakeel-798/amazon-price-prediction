"""
The clean data model: one Item = one product we can train on.

Raw products have 14 messy fields (prices that may be None, lists of text,
nested dicts...). An Item keeps only what we need, with fixed types, so every
later step (plots, dedup, sampling, training) can rely on its shape.
"""

from typing import Optional

from pydantic import BaseModel


class Item(BaseModel):
    """A product with a known price"""

    title: str
    category: str
    price: float
    full: Optional[str] = None      # cleaned text: title + description + features + details (Lab 3)
    weight: Optional[float] = None  # in pounds, parsed from details (Lab 3)

    # Not used today - filled in on later days. Kept so our dataset has the
    # same columns as the course's, and we can swap between them.
    summary: Optional[str] = None
    prompt: Optional[str] = None
    id: Optional[int] = None

    def __repr__(self) -> str:
        return f"<{self.title} = ${self.price}>"
