"""Little stuff that doesn't fit anywhere else."""
import random

import numpy as np

LUCKY_NUMBER = 123


def pick_lucky_number(seed: int = LUCKY_NUMBER) -> None:
    """Set the random seed so I get the same answers every time I run it."""
    random.seed(seed)
    np.random.seed(seed)
