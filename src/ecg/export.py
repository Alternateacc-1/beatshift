"""Export the 15-member causal CNN ensemble to one ONNX file: python -m ecg export.

The graph takes the central 252-sample causal window and the three raw causal RR features
of each beat. Inside it, every member standardises RR with its own training scaler,
divides its logits by the fitted temperature and applies softmax, and the graph returns
the mean of the 15 probability vectors: the computation of calibrate.ensemble_proba.

Before exporting, the frozen model files, temperatures and DS1-fitted json files are
checked against the pre-registration, and after exporting the ONNX output is compared
with the torch members run through final_eval's own code. Nothing here reads DS2 or INCART;
the headline metrics are copied from the saved final-evaluation tables.
"""

import json
from pathlib import Path

import mlflow
import numpy as np
import onnx
import onnxruntime as ort
import pandas as pd
import torch
from torch import nn

from ecg.calibrate import ensemble_proba
from ecg.config import MODELS_DIR, RESULTS_DIR, Config, config_hash, load_config
from ecg.data.download import sha256_of
from ecg.features import RR_SETS, feature_settings_hash
from ecg.final_eval import (
    FROZEN_MODEL_COMMIT,
    PREREG_PATH,
    check_config,
    check_frozen_files,
    check_prereg,
    check_provenance,
    cnn_member_logits,
    frozen_prereg_text,
    member_paths,
    registered_values,
)
from ecg.models.cnn import BeatCNN
from ecg.models.gbm import CLASS_NAMES
from ecg.preprocess import central_crop
from ecg.tracking import git_commit, start_run
from ecg.train import load_checkpoint

MODEL_NAME = "ecg_cnn_causal_v1"
SERVED_DIR = MODELS_DIR / MODEL_NAME
# The exporter writes opset 18; converting down to 17 fails on a node with axes as input.
OPSET = 18
PARITY_ATOL = 1e-4
PARITY_BEATS = 512
PARITY_SEED = 0
PIPELINE = "causal"
HEADLINE_COLUMNS = [
    "n_beats",
    "macro_f1",
    "macro_f1_ci_low",
    "macro_f1_ci_high",
    "macro_f1_nsv",
    "macro_f1_nsv_ci_low",
    "macro_f1_nsv_ci_high",
    "S_se",
    "S_ppv",
    "V_se",
    "V_ppv",
]


class EnsembleCNN(nn.Module):
    """The 15 members, each with its RR scaler and the shared temperature, averaged."""

    def __init__(self, members: list[BeatCNN], rr_mean, rr_sd, temperature: float):
        super().__init__()
        self.members = nn.ModuleList(members)
        self.register_buffer("rr_mean", torch.as_tensor(np.asarray(rr_mean), dtype=torch.float32))
        self.register_buffer("rr_sd", torch.as_tensor(np.asarray(rr_sd), dtype=torch.float32))
        self.temperature = temperature

    def forward(self, window: torch.Tensor, rr: torch.Tensor) -> torch.Tensor:
        """window: (n, 1, 252) causal windows; rr: (n, 3) raw causal RR; returns (n, 4)."""
        probabilities = []
        for i, member in enumerate(self.members):
            logits = member(window, (rr - self.rr_mean[i]) / self.rr_sd[i])
            probabilities.append(torch.softmax(logits / self.temperature, dim=1))
        return torch.stack(probabilities).mean(dim=0)


def cpu_config(config: Config) -> Config:
    """The same config with the CNN on the CPU (GPU TF32 rounding would blur the parity check)."""
    return config.model_copy(update={"cnn": config.cnn.model_copy(update={"device": "cpu"})})


def check_frozen(config: Config) -> float:
    """Refuse unless the config, model files and fitted files are the frozen ones; return T."""
    check_config(config)
    text = PREREG_PATH.read_text(encoding="utf-8")
    check_prereg(text, frozen_prereg_text())
    temperatures = check_frozen_files(registered_values(text))
    return temperatures[f"cnn_{PIPELINE}"]


def load_ensemble(config: Config, temperature: float) -> EnsembleCNN:
    """The 15 frozen causal CNNs on the CPU, in eval mode, wrapped as one module."""
    members, means, sds = [], [], []
    for _, _, path in member_paths("cnn", PIPELINE, config):
        model, checkpoint = load_checkpoint(path, "cpu")
        check_provenance(checkpoint["provenance"], PIPELINE, path)
        if checkpoint["rr_columns"] != RR_SETS[PIPELINE]:
            raise RuntimeError(f"{path.name} expects other RR inputs")
        members.append(model)
        means.append(checkpoint["rr_mean"])
        sds.append(checkpoint["rr_sd"])
    return EnsembleCNN(members, means, sds, temperature).eval()


def export_onnx(ensemble: EnsembleCNN, path: Path, window_length: int) -> None:
    """Write the ensemble as ONNX, with a dynamic number of beats."""
    n_rr = ensemble.rr_mean.shape[1]
    example = (torch.zeros(2, 1, window_length), torch.ones(2, n_rr))
    beats = torch.export.Dim("beats")
    program = torch.onnx.export(
        ensemble,
        example,
        dynamo=True,
        opset_version=OPSET,
        input_names=["window", "rr"],
        output_names=["proba"],
        dynamic_shapes={"window": {0: beats}, "rr": {0: beats}},
    )
    model = program.model_proto
    strip_node_metadata(model)
    onnx.save_model(model, str(path))


def strip_node_metadata(model: onnx.ModelProto) -> None:
    """Drop the exporter's per-node notes, such as stack traces.

    They hold absolute file paths and source line numbers, so without this the file (and its
    SHA-256) would change with the checkout folder or an edit that moves a line.
    """
    nodes = list(model.graph.node)
    for function in model.functions:
        nodes.extend(function.node)
    for node in nodes:
        del node.metadata_props[:]


def parity_inputs(config: Config, n_beats: int, seed: int) -> tuple[np.ndarray, pd.DataFrame]:
    """Random widened windows and plausible raw causal RR values (no recorded data needed)."""
    sig = config.signal
    rng = np.random.default_rng(seed)
    width = sig.window_before + sig.window_after + 2 * sig.shift_margin
    wide = rng.normal(0.0, 3.0, size=(n_beats, width)).astype(np.float32)
    rr = pd.DataFrame(
        {
            "causal_rr_prev": rng.uniform(0.3, 1.6, n_beats),
            "causal_rr_prev_local": rng.uniform(0.5, 1.6, n_beats),
            "causal_rr_prev_rec": rng.uniform(0.5, 1.6, n_beats),
        }
    )
    return wide, rr[RR_SETS[PIPELINE]]


def torch_proba(config: Config, wide: np.ndarray, rr: pd.DataFrame, temperature: float):
    """Reference probabilities: final_eval's member logits on the CPU, then ensemble_proba."""
    cpu = cpu_config(config)
    logits = [
        cnn_member_logits(path, PIPELINE, rr, wide, cpu)
        for _, _, path in member_paths("cnn", PIPELINE, cpu)
    ]
    return ensemble_proba(np.stack(logits), temperature)


def onnx_proba(path: Path, windows: np.ndarray, rr: np.ndarray) -> np.ndarray:
    """Run the ONNX file on central windows (n, 252) and raw RR (n, 3)."""
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    feeds = {
        "window": windows[:, None, :].astype(np.float32),
        "rr": rr.astype(np.float32),
    }
    return session.run(["proba"], feeds)[0].astype(np.float64)


def parity_difference(path: Path, config: Config, temperature: float) -> float:
    """Largest absolute difference between ONNX and torch probabilities on random inputs."""
    wide, rr = parity_inputs(config, PARITY_BEATS, PARITY_SEED)
    reference = torch_proba(config, wide, rr, temperature)
    central = central_crop(wide, config.signal.shift_margin)
    exported = onnx_proba(path, central, rr.to_numpy())
    return float(np.abs(exported - reference).max())


def headline_metrics() -> dict:
    """The causal CNN rows of the saved final-evaluation scores (no new evaluation)."""
    scores = pd.read_csv(RESULTS_DIR / "final" / "scores.csv")
    rows = scores[(scores["model"] == "cnn") & (scores["pipeline"] == PIPELINE)]
    rows = rows.set_index("set")[HEADLINE_COLUMNS]
    metrics = {name: {k: float(v) for k, v in row.items()} for name, row in rows.iterrows()}
    for row in metrics.values():
        row["n_beats"] = int(row["n_beats"])
    return metrics


def build_metadata(config: Config, onnx_path: Path, temperature: float, parity: float) -> dict:
    """Everything the API needs besides the ONNX file, with the hashes it was built from."""
    conformal_path = RESULTS_DIR / "conformal_thresholds.json"
    ood_path = RESULTS_DIR / "ood_bands.json"
    marginal = json.loads(conformal_path.read_text(encoding="utf-8"))[f"cnn_{PIPELINE}"]["marginal"]
    ood = json.loads(ood_path.read_text(encoding="utf-8"))
    members = [
        {"fold": fold, "seed": seed, "file": path.name, "sha256": sha256_of(path)}
        for fold, seed, path in member_paths("cnn", PIPELINE, config)
    ]
    sig = config.signal
    return {
        "model": MODEL_NAME,
        "description": "Causal 1D CNN with RR branch, 15-member ensemble (5 folds x 3 seeds)",
        "onnx_file": onnx_path.name,
        "onnx_sha256": sha256_of(onnx_path),
        "opset": OPSET,
        "window_length": sig.window_before + sig.window_after,
        "rr_columns": RR_SETS[PIPELINE],
        "class_names": CLASS_NAMES.tolist(),
        "temperature": temperature,
        "parity_max_abs_diff": parity,
        "members": members,
        "frozen_model_commit": FROZEN_MODEL_COMMIT,
        "exported_at_commit": git_commit(),
        "config_hash": config_hash(config),
        "feature_settings_hash": feature_settings_hash(config),
        "conformal": {
            "method": "marginal LAC",
            "alpha": config.conformal.alpha,
            # One q for every class, so the per-class values in the file are all equal.
            "q": marginal[CLASS_NAMES[0]],
            "source": "results/conformal_thresholds.json",
            "source_sha256": sha256_of(conformal_path),
        },
        "ood": {
            "bands": ood["bands"],
            "record_threshold_x": ood["record_threshold_x"],
            "source": "results/ood_bands.json",
            "source_sha256": sha256_of(ood_path),
        },
        "headline_metrics": headline_metrics(),
    }


def run_export(config: Config | None = None) -> None:
    """Check the frozen files, export to ONNX, check parity, write metadata.json."""
    config = config or load_config()
    temperature = check_frozen(config)
    ensemble = load_ensemble(config, temperature)
    SERVED_DIR.mkdir(parents=True, exist_ok=True)
    onnx_path = SERVED_DIR / "model.onnx"
    with start_run(config, "export") as run:
        export_onnx(ensemble, onnx_path, config.signal.window_before + config.signal.window_after)
        parity = parity_difference(onnx_path, config, temperature)
        if parity > PARITY_ATOL:
            raise RuntimeError(f"ONNX differs from torch by {parity:.2e} (limit {PARITY_ATOL})")
        metadata = build_metadata(config, onnx_path, temperature, parity)
        path = SERVED_DIR / "metadata.json"
        path.write_text(json.dumps(metadata, indent=1) + "\n", encoding="utf-8", newline="\n")
        mlflow.log_params({"opset": OPSET, "onnx_sha256": metadata["onnx_sha256"]})
        mlflow.log_metrics({"parity_max_abs_diff": parity, "onnx_bytes": onnx_path.stat().st_size})
        mlflow.log_artifact(str(path))
    print(f"{onnx_path} ({onnx_path.stat().st_size} bytes), parity {parity:.2e}")
    print(f"export: MLflow run {run.info.run_id}")
