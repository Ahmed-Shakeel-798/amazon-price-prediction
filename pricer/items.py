"""
The clean data model: one Item = one product we can train on.

Raw products have 14 messy fields (prices that may be None, lists of text,
nested dicts...). An Item keeps only what we need, with fixed types, so every
later step (plots, dedup, sampling, training) can rely on its shape.
"""

from typing import Optional, Self

from datasets import Dataset, DatasetDict, load_dataset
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

    @staticmethod
    def push_to_hub(dataset_name: str, train: list[Self], val: list[Self], test: list[Self],
                    private: bool = True, **extra_splits: list[Self]) -> None:
        """Upload Items to the Hugging Face Hub as a dataset with train/validation/test splits.
        Extra splits can be passed by name, e.g. test_real=[...]. Private unless private=False."""
        splits = {"train": train, "validation": val, "test": test, **extra_splits}
        DatasetDict(
            {name: Dataset.from_list([item.model_dump() for item in items]) for name, items in splits.items()}
        ).push_to_hub(dataset_name, private=private)

    @classmethod
    def from_hub(cls, dataset_name: str, splits=("train", "validation", "test")) -> tuple[list[Self], ...]:
        """Download a dataset from the Hub and turn each split back into Items."""
        ds = load_dataset(dataset_name)
        return tuple([cls.model_validate(row) for row in ds[split]] for split in splits)
