import json

import numpy as np
import pandas as pd
import pytest

from ecg.stage2.freeze import freeze_ensemble


def write_gbm_members(folder, n, cutoff=0.92, pipeline="causal"):
    folder.mkdir(parents=True)
    for i in range(n):
        (folder / f"fold{i}_seed0.txt").write_text(f"tree {i}\n", encoding="utf-8")
        about = {"pipeline": pipeline, "rr_cutoff": cutoff + i / 100}
        (folder / f"fold{i}_seed0.json").write_text(json.dumps(about), encoding="utf-8")


def toy_oof():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 4, size=200)
    logits = 2 * np.eye(4)[y] + rng.normal(size=(200, 4))
    oof = pd.DataFrame(logits, columns=[f"logit_{c}" for c in "NSVF"])
    oof["aami_class"] = np.array(list("NSVF"))[y]
    return oof


def test_freezing_records_each_member_cut_off_hash_and_a_temperature(tmp_path):
    write_gbm_members(tmp_path / "gbm_causal_rr2", 2)
    about = freeze_ensemble("gbm_causal_rr2", tmp_path / "gbm_causal_rr2", toy_oof(), 2)
    assert about["rr_cutoffs"] == {"fold0_seed0": 0.92, "fold1_seed0": 0.93}
    assert set(about["sha256"]) == {f"fold{i}_seed0.{s}" for i in (0, 1) for s in ("txt", "json")}
    assert about["temperature"] > 0


def test_a_missing_member_or_wrong_pipeline_stops(tmp_path):
    write_gbm_members(tmp_path / "a", 2)
    with pytest.raises(RuntimeError, match="expected 3"):
        freeze_ensemble("gbm_causal_rr2", tmp_path / "a", toy_oof(), 3)
    write_gbm_members(tmp_path / "b", 2, pipeline="offline")
    with pytest.raises(RuntimeError, match="another pipeline"):
        freeze_ensemble("gbm_causal_rr2", tmp_path / "b", toy_oof(), 2)
