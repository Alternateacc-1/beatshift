"""Small synthetic DS1-like feature table and a fast config, shared by the CV tests."""

import numpy as np
import pandas as pd

from ecg.config import load_config

BASE = load_config()
CONFIG = BASE.model_copy(
    update={
        "gbm": BASE.gbm.model_copy(
            update={"max_rounds": 30, "stopping_rounds": 5, "min_child_samples": 5}
        ),
        "cv": BASE.cv.model_copy(update={"seeds": [0, 1]}),
    }
)
COLUMNS = ["a", "b"]


def toy_features(seed=0):
    """10 records, 2 per fold, with a few Q beats and F only in folds 0-3."""
    rng = np.random.default_rng(seed)
    parts = []
    for r in range(10):
        fold = r % 5
        classes = ["N"] * 60 + ["S"] * 8 + ["V"] * 10 + ["Q"] * 2
        if fold != 4:
            classes += ["F"] * 4
        y = np.array(classes)
        code = pd.Series(y).map({"N": 0, "S": 1, "V": 2, "F": 3, "Q": 0}).to_numpy()
        parts.append(
            pd.DataFrame(
                {
                    "record": f"r{r}",
                    "sample": np.arange(len(y)) * 300,
                    "fold": fold,
                    "aami_class": y,
                    "a": code + rng.normal(scale=0.3, size=len(y)),
                    "b": (code == 2) + rng.normal(scale=0.3, size=len(y)),
                }
            )
        )
    return pd.concat(parts, ignore_index=True)
