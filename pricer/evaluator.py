"""
One fair way to score any price guesser.

A "pricer" is just a function: it takes an Item and returns a dollar guess. Every model
this week gets the same test items and the same score, so they can be compared.
"""

from typing import Callable

import matplotlib.pyplot as plt
import numpy as np

from pricer.items import Item


def evaluate(pricer: Callable[[Item], float], items: list[Item], title: str) -> float:
    """Average dollar error over `items`, with a chart of guesses against real prices."""
    truth = np.array([item.price for item in items])
    guess = np.array([pricer(item) for item in items], dtype=float)
    error = float(np.abs(guess - truth).mean())

    plt.figure(figsize=(5, 5))
    plt.scatter(truth, guess, s=8, alpha=0.4)
    plt.plot([0, 1000], [0, 1000], "--", color="grey")  # a perfect guess lands on this line
    plt.xlim(0, 1000)
    plt.ylim(0, 1000)
    plt.xlabel("real price ($)")
    plt.ylabel("guess ($)")
    plt.title(f"{title}: off by ${error:,.2f} on average")
    plt.show()
    return error
