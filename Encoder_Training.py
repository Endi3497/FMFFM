"""
Train three modality-specific encoders and align them with VICReg.

Each encoder compresses patch-level features into a shared latent dimension
(default: 128) for:
- virchow2
- lunit-vits8
- hoptimus1

Split files are read per fold from:
  <project_root>/labels/lung/internal/taskA/EGFR

Outputs:
- model checkpoints (every N epochs, default=5):
  <project_root>/results/lung/Foundation_model_for_Foundation_models/models/<setting_fold>/epochXXXX.pt
- train logs + downstream logs/AUROC:
  <project_root>/results/lung/Foundation_model_for_Foundation_models/logs/<setting_fold>/
- global summary rows:
  <project_root>/results/lung/Foundation_model_for_Foundation_models/summary.csv
"""

import argparse
import csv
import random
import subprocess
import sys
from collections import OrderedDict
from dataclasses import dataclass
from datetime import datetime
from itertools import combinations
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import h5py
except ImportError:
    h5py = None


MODEL_KEYS = ("virchow2", "lunit_vits8", "hoptimus1")
NORM_TYPES = ("bn", "ln")

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_VIRCHOW2_ROOT = (
    "/mnt/storage1/WSI/TCGA/TCGA-LUAD_full/Trident_process/"
    "20x_224px_0px_overlap/features_virchow2"
)
DEFAULT_LUNIT_VITS8_ROOT = (
    "/mnt/storage1/WSI/TCGA/TCGA-LUAD_full/Trident_process/"
    "20x_224px_0px_overlap/features_lunit-vits8"
)
DEFAULT_HOPTIMUS1_ROOT = (
    "/mnt/storage1/WSI/TCGA/TCGA-LUAD_full/Trident_process/"
    "20x_224px_0px_overlap/features_hoptimus1"
)
DEFAULT_DOWNSTREAM_VIRCHOW2_ROOT = (
    "/home/jy6923/tmp/data/TCGA-LUAD/20x_224px_0px_overlap/"
    "grandqc_parquet_virchow2"
)
DEFAULT_DOWNSTREAM_LUNIT_VITS8_ROOT = (
    "/home/jy6923/tmp/data/TCGA-LUAD/20x_224px_0px_overlap/"
    "grandqc_parquet_lunit-vits8"
)
DEFAULT_DOWNSTREAM_HOPTIMUS1_ROOT = (
    "/home/jy6923/tmp/data/TCGA-LUAD/20x_224px_0px_overlap/"
    "grandqc_parquet_hoptimus1"
)
DEFAULT_SPLIT_DIR = str(PROJECT_ROOT / "labels" / "lung" / "internal" / "taskA" / "EGFR")
DEFAULT_MODELS_DIR = str(
    PROJECT_ROOT / "results" / "lung" / "Foundation_model_for_Foundation_models" / "models"
)
DEFAULT_LOGS_DIR = str(
    PROJECT_ROOT / "results" / "lung" / "Foundation_model_for_Foundation_models" / "logs"
)
DEFAULT_DOWNSTREAM_SCRIPT = str(
    Path(__file__).resolve().with_name("classical_internal_training_and_inference.py")
)


@dataclass
class SlideMeta:
    usable_count: int
    counts: Dict[str, int]
    dims: Dict[str, int]


@dataclass
class FoldSplit:
    train_slide_ids: List[str]
    val_slide_ids: List[str]
    test_slide_ids: List[str]
    csv_path: Path


@dataclass
class LossMeter:
    loss_sum: float = 0.0
    sim_sum: float = 0.0
    std_sum: float = 0.0
    cov_sum: float = 0.0
    samples: int = 0
    batches: int = 0

    def update(self, losses: Dict[str, torch.Tensor], batch_size: int) -> None:
        self.loss_sum += float(losses["loss"].item()) * batch_size
        self.sim_sum += float(losses["sim_loss"].item()) * batch_size
        self.std_sum += float(losses["std_loss"].item()) * batch_size
        self.cov_sum += float(losses["cov_loss"].item()) * batch_size
        self.samples += batch_size
        self.batches += 1

    def average(self) -> Dict[str, float]:
        if self.samples == 0:
            raise RuntimeError("No samples were processed in this epoch.")
        return {
            "loss": self.loss_sum / self.samples,
            "sim_loss": self.sim_sum / self.samples,
            "std_loss": self.std_sum / self.samples,
            "cov_loss": self.cov_sum / self.samples,
            "samples": float(self.samples),
            "batches": float(self.batches),
        }


@dataclass
class ActiveSlideBuffer:
    slide_id: str
    arrays: Dict[str, np.ndarray]
    order: np.ndarray
    cursor: int = 0

    def remaining(self) -> int:
        return int(self.order.shape[0] - self.cursor)


class TextLogger:
    def __init__(self, path: Path):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fp = self.path.open("w", encoding="utf-8")

    def log(self, message: str) -> None:
        stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        line = f"{stamp} | {message}"
        print(line, flush=True)
        self._fp.write(line + "\n")
        self._fp.flush()

    def close(self) -> None:
        if self._fp and not self._fp.closed:
            self._fp.close()


class RamFeatureCache:
    """LRU RAM cache for slide-level features to reduce repeated network h5 reads."""

    def __init__(self, max_gb: float):
        self.max_bytes = int(max_gb * (1024**3))
        self.current_bytes = 0
        self.store = OrderedDict()

    def enabled(self) -> bool:
        return self.max_bytes > 0

    @staticmethod
    def _bytes_of(arrays: Dict[str, np.ndarray]) -> int:
        return int(sum(arr.nbytes for arr in arrays.values()))

    def get(self, slide_id: str) -> Optional[Dict[str, np.ndarray]]:
        if not self.enabled():
            return None
        if slide_id not in self.store:
            return None
        arrays = self.store.pop(slide_id)
        self.store[slide_id] = arrays
        return arrays

    def put(self, slide_id: str, arrays: Dict[str, np.ndarray]) -> None:
        if not self.enabled():
            return
        item_bytes = self._bytes_of(arrays)
        if item_bytes > self.max_bytes:
            return
        if slide_id in self.store:
            old = self.store.pop(slide_id)
            self.current_bytes -= self._bytes_of(old)
        self.store[slide_id] = arrays
        self.current_bytes += item_bytes
        self._evict()

    def _evict(self) -> None:
        while self.current_bytes > self.max_bytes and self.store:
            _, arrays = self.store.popitem(last=False)
            self.current_bytes -= self._bytes_of(arrays)

    def status(self) -> str:
        if not self.enabled():
            return "disabled"
        return (
            f"enabled(max={self.max_bytes / (1024**3):.1f}GB, "
            f"used={self.current_bytes / (1024**3):.1f}GB, "
            f"items={len(self.store)})"
        )


class FeatureEncoder(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int, norm_type: str):
        super().__init__()
        if hidden_dim > 0:
            if norm_type == "bn":
                norm = nn.BatchNorm1d(hidden_dim)
            elif norm_type == "ln":
                norm = nn.LayerNorm(hidden_dim)
            else:
                raise ValueError(f"Unsupported norm_type: {norm_type}")
            self.net = nn.Sequential(
                nn.Linear(input_dim, hidden_dim),
                norm,
                nn.GELU(),
                nn.Linear(hidden_dim, output_dim),
            )
        else:
            self.net = nn.Linear(input_dim, output_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class MultiEncoder(nn.Module):
    def __init__(
        self,
        input_dims: Dict[str, int],
        hidden_dim: int,
        output_dim: int,
        norm_type: str,
        model_keys: Sequence[str],
    ):
        super().__init__()
        self.model_keys = list(model_keys)
        self.encoders = nn.ModuleDict(
            {
                key: FeatureEncoder(
                    input_dim=input_dims[key],
                    hidden_dim=hidden_dim,
                    output_dim=output_dim,
                    norm_type=norm_type,
                )
                for key in self.model_keys
            }
        )

    def forward(self, inputs: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        return {key: self.encoders[key](inputs[key]) for key in self.model_keys}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train fold-wise triple encoders (virchow2/lunit-vits8/hoptimus1) with VICReg."
    )
    parser.add_argument("--virchow2_root", type=str, default=DEFAULT_VIRCHOW2_ROOT)
    parser.add_argument("--lunit_vits8_root", type=str, default=DEFAULT_LUNIT_VITS8_ROOT)
    parser.add_argument("--hoptimus1_root", type=str, default=DEFAULT_HOPTIMUS1_ROOT)
    parser.add_argument(
        "--active_models",
        type=str,
        default="all",
        help="Comma-separated subset of {virchow2,lunit_vits8,hoptimus1} or 'all'.",
    )

    parser.add_argument("--split_dir", type=str, default=DEFAULT_SPLIT_DIR)
    parser.add_argument("--fold_filename_pattern", type=str, default="EGFR_split_5fold_fold{fold}.csv")
    parser.add_argument("--folds", type=str, default="all", help="all or comma-separated folds (e.g. 0,1,2,3,4)")

    parser.add_argument("--models_dir", type=str, default=DEFAULT_MODELS_DIR)
    parser.add_argument("--logs_dir", type=str, default=DEFAULT_LOGS_DIR)

    parser.add_argument("--feature_key", type=str, default="features")
    parser.add_argument("--output_dim", type=int, default=128)
    parser.add_argument("--hidden_dim", type=int, default=512)
    parser.add_argument(
        "--norm_type",
        type=str,
        default="bn",
        choices=NORM_TYPES,
        help="Normalization type in encoder hidden block (bn|ln).",
    )
    parser.add_argument("--epochs", type=int, default=1000)
    parser.add_argument("--batch_size", type=int, default=512)
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-5)
    parser.add_argument("--patience", type=int, default=10, help="Deprecated/unused.")
    parser.add_argument(
        "--save_every_epochs",
        type=int,
        default=5,
        help="Save encoder checkpoint and run downstream evaluation every N epochs.",
    )
    parser.add_argument(
        "--summary_csv_path",
        type=str,
        default=None,
        help="Path to append summary rows. Default: <foundation_root>/summary.csv.",
    )
    parser.add_argument(
        "--downstream_script",
        type=str,
        default=DEFAULT_DOWNSTREAM_SCRIPT,
        help="Path to classical_internal_training_and_inference.py used for downstream AUROC.",
    )
    parser.add_argument(
        "--downstream_output_root",
        type=str,
        default=None,
        help="Base output root for downstream runs. Default: <fold_log_dir>/downstream_runs.",
    )
    parser.add_argument("--downstream_device", type=str, default="cuda:1")
    parser.add_argument("--downstream_epochs", type=int, default=50)
    parser.add_argument("--downstream_patience", type=int, default=20)
    parser.add_argument(
        "--downstream_virchow2_root",
        type=str,
        default=DEFAULT_DOWNSTREAM_VIRCHOW2_ROOT,
        help="Virchow2 parquet root passed to downstream MIL script.",
    )
    parser.add_argument(
        "--downstream_lunit_vits8_root",
        type=str,
        default=DEFAULT_DOWNSTREAM_LUNIT_VITS8_ROOT,
        help="Lunit-vits8 parquet root passed to downstream MIL script.",
    )
    parser.add_argument(
        "--downstream_hoptimus1_root",
        type=str,
        default=DEFAULT_DOWNSTREAM_HOPTIMUS1_ROOT,
        help="Hoptimus1 parquet root passed to downstream MIL script.",
    )

    parser.add_argument("--sim_coefficient", type=float, default=25.0)
    parser.add_argument("--std_coefficient", type=float, default=25.0)
    parser.add_argument("--cov_coefficient", type=float, default=5.0)
    parser.add_argument("--eps", type=float, default=1e-4, help="Epsilon used in VICReg std term.")

    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda:1", help="auto, cpu, cuda, cuda:0, ...")

    parser.add_argument(
        "--drop_last",
        type=int,
        default=1,
        choices=[0, 1],
        help="Drop last incomplete batch for training.",
    )
    parser.add_argument(
        "--max_train_patches_per_slide",
        type=int,
        default=0,
        help="0 means use all patches. Otherwise sample up to this many patches per slide per epoch.",
    )
    parser.add_argument(
        "--max_val_patches_per_slide",
        type=int,
        default=0,
        help="0 means use all validation patches. Otherwise sample up to this many patches per slide.",
    )
    parser.add_argument(
        "--save_last",
        type=int,
        default=0,
        choices=[0, 1],
        help="Also save/evaluate final epoch when it is not a save_every boundary.",
    )
    parser.add_argument(
        "--step_log_interval",
        type=int,
        default=100,
        help="Log step losses every N steps.",
    )
    parser.add_argument(
        "--train_unique_slides_per_batch",
        type=int,
        default=1,
        help=(
            "Training only: target number of different slides mixed into one batch. "
            "1 keeps legacy behavior (single-slide batches)."
        ),
    )
    parser.add_argument(
        "--ram_cache_max_gb",
        type=float,
        default=0,
        help="LRU RAM cache size in GB for full slide features. Set 0 to disable.",
    )
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def parse_folds(folds_arg: str) -> List[int]:
    text = folds_arg.strip().lower()
    if text == "all":
        return [0, 1, 2, 3, 4]

    folds: List[int] = []
    for token in folds_arg.split(","):
        token = token.strip()
        if not token:
            continue
        fold = int(token)
        if fold < 0 or fold > 4:
            raise ValueError(f"Fold must be between 0 and 4, got: {fold}")
        folds.append(fold)

    if not folds:
        raise ValueError("No valid folds were provided.")

    return sorted(set(folds))


def parse_active_models(active_models_arg: str) -> List[str]:
    text = active_models_arg.strip().lower()
    if text == "all":
        return list(MODEL_KEYS)

    requested = [t.strip() for t in active_models_arg.split(",") if t.strip()]
    if not requested:
        raise ValueError("No active models were provided.")

    invalid = [m for m in requested if m not in MODEL_KEYS]
    if invalid:
        raise ValueError(
            f"Invalid model(s): {invalid}. Valid options: {list(MODEL_KEYS)}"
        )

    active = list(dict.fromkeys(requested))
    if len(active) < 2:
        raise ValueError("At least two models are required for VICReg alignment.")
    return active


def unique_preserve_order(items: Iterable[str]) -> List[str]:
    return list(dict.fromkeys(items))


def read_fold_split(csv_path: Path) -> FoldSplit:
    if not csv_path.exists():
        raise FileNotFoundError(f"Fold CSV not found: {csv_path}")

    train_ids: List[str] = []
    val_ids: List[str] = []
    test_ids: List[str] = []

    with csv_path.open("r", encoding="utf-8") as fp:
        reader = csv.DictReader(fp)
        required_cols = {"slide_id", "split"}
        missing = required_cols - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{csv_path} is missing required columns: {sorted(missing)}")

        for row in reader:
            slide_id = str(row["slide_id"]).strip()
            split = str(row["split"]).strip().lower()
            if not slide_id:
                continue
            if split == "train":
                train_ids.append(slide_id)
            elif split == "val":
                val_ids.append(slide_id)
            elif split == "test":
                test_ids.append(slide_id)

    return FoldSplit(
        train_slide_ids=unique_preserve_order(train_ids),
        val_slide_ids=unique_preserve_order(val_ids),
        test_slide_ids=unique_preserve_order(test_ids),
        csv_path=csv_path,
    )


def format_tag(value) -> str:
    if isinstance(value, float):
        text = f"{value:g}"
    else:
        text = str(value)
    return text.replace("-", "m").replace(".", "p")


def resolve_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device_arg.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA device was requested but CUDA is not available.")
    return torch.device(device_arg)


def inspect_slide_meta(
    slide_id: str,
    roots: Dict[str, Path],
    feature_key: str,
    active_model_keys: Sequence[str],
) -> SlideMeta:
    counts: Dict[str, int] = {}
    dims: Dict[str, int] = {}

    for model_key in active_model_keys:
        h5_path = roots[model_key] / f"{slide_id}.h5"
        if not h5_path.exists():
            raise FileNotFoundError(f"Missing file for {model_key}: {h5_path}")

        with h5py.File(h5_path, "r") as fp:
            if feature_key not in fp:
                raise KeyError(f"'{feature_key}' not found in {h5_path}")
            ds = fp[feature_key]
            if ds.ndim != 2:
                raise ValueError(f"Expected 2D feature dataset in {h5_path}, got shape={ds.shape}")
            counts[model_key] = int(ds.shape[0])
            dims[model_key] = int(ds.shape[1])

    usable_count = min(counts.values())
    if usable_count < 1:
        raise ValueError(f"No usable patches in slide: {slide_id}")

    return SlideMeta(usable_count=usable_count, counts=counts, dims=dims)


def build_metadata(
    all_slide_ids: Sequence[str],
    roots: Dict[str, Path],
    feature_key: str,
    active_model_keys: Sequence[str],
) -> Tuple[Dict[str, SlideMeta], Dict[str, int]]:
    metadata: Dict[str, SlideMeta] = {}
    input_dims: Dict[str, int] = {}
    skipped: List[Tuple[str, str]] = []

    total = len(all_slide_ids)
    for idx, slide_id in enumerate(all_slide_ids, start=1):
        try:
            meta = inspect_slide_meta(
                slide_id=slide_id,
                roots=roots,
                feature_key=feature_key,
                active_model_keys=active_model_keys,
            )
        except Exception as exc:
            skipped.append((slide_id, str(exc)))
            if len(skipped) <= 5:
                print(f"[Metadata] skip slide={slide_id} reason={exc}", flush=True)
            continue

        metadata[slide_id] = meta
        for model_key, dim in meta.dims.items():
            if model_key in input_dims and input_dims[model_key] != dim:
                raise ValueError(
                    f"Inconsistent input dim for {model_key}: "
                    f"{input_dims[model_key]} vs {dim} (slide={slide_id})"
                )
            input_dims[model_key] = dim

        if idx % 50 == 0 or idx == total:
            print(f"[Metadata] scanned {idx}/{total} slides", flush=True)

    if skipped:
        print(f"[Metadata] skipped {len(skipped)} slide(s) due to file/shape issues.", flush=True)

    if not metadata:
        raise RuntimeError("No valid slides remained after metadata scan.")

    return metadata, input_dims


def filter_slides_with_metadata(slide_ids: Sequence[str], metadata: Dict[str, SlideMeta]) -> Tuple[List[str], int]:
    valid = [sid for sid in slide_ids if sid in metadata]
    dropped = len(slide_ids) - len(valid)
    return valid, dropped


def off_diagonal(x: torch.Tensor) -> torch.Tensor:
    n, m = x.shape
    if n != m:
        raise ValueError(f"off_diagonal expects square matrix, got {x.shape}")
    return x.flatten()[:-1].view(n - 1, n + 1)[:, 1:].flatten()


def vicreg_pair_components(
    z1: torch.Tensor,
    z2: torch.Tensor,
    eps: float,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    sim_loss = F.mse_loss(z1, z2)

    if z1.shape[0] < 2:
        # Variance/covariance terms are undefined for batch size 1.
        zero = torch.zeros((), dtype=z1.dtype, device=z1.device)
        return sim_loss, zero, zero

    std_z1 = torch.sqrt(z1.var(dim=0, unbiased=False) + eps)
    std_z2 = torch.sqrt(z2.var(dim=0, unbiased=False) + eps)
    std_loss = torch.mean(F.relu(1.0 - std_z1)) + torch.mean(F.relu(1.0 - std_z2))

    z1_centered = z1 - z1.mean(dim=0, keepdim=True)
    z2_centered = z2 - z2.mean(dim=0, keepdim=True)
    cov_z1 = (z1_centered.T @ z1_centered) / (z1.shape[0] - 1)
    cov_z2 = (z2_centered.T @ z2_centered) / (z2.shape[0] - 1)
    cov_loss = off_diagonal(cov_z1).pow(2).mean() + off_diagonal(cov_z2).pow(2).mean()

    return sim_loss, std_loss, cov_loss


def vicreg_multi_loss(
    embeddings: Dict[str, torch.Tensor],
    sim_coeff: float,
    std_coeff: float,
    cov_coeff: float,
    eps: float,
) -> Dict[str, torch.Tensor]:
    keys = list(embeddings.keys())
    if len(keys) < 2:
        raise ValueError("VICReg needs at least two embeddings.")

    sim_terms: List[torch.Tensor] = []
    std_terms: List[torch.Tensor] = []
    cov_terms: List[torch.Tensor] = []

    for k1, k2 in combinations(keys, 2):
        z1, z2 = embeddings[k1], embeddings[k2]
        sim_loss, std_loss, cov_loss = vicreg_pair_components(z1, z2, eps=eps)
        sim_terms.append(sim_loss)
        std_terms.append(std_loss)
        cov_terms.append(cov_loss)

    sim_loss = torch.stack(sim_terms).mean()
    std_loss = torch.stack(std_terms).mean()
    cov_loss = torch.stack(cov_terms).mean()
    loss = sim_coeff * sim_loss + std_coeff * std_loss + cov_coeff * cov_loss

    return {
        "loss": loss,
        "sim_loss": sim_loss,
        "std_loss": std_loss,
        "cov_loss": cov_loss,
    }


def load_slide_features(
    slide_id: str,
    roots: Dict[str, Path],
    feature_key: str,
    active_model_keys: Sequence[str],
    usable_count: int,
    max_patches_per_slide: int,
    rng: np.random.Generator,
    ram_cache: Optional[RamFeatureCache],
) -> Dict[str, np.ndarray]:
    full_arrays: Optional[Dict[str, np.ndarray]] = None
    if ram_cache is not None:
        full_arrays = ram_cache.get(slide_id)

    if full_arrays is None:
        full_arrays = {}
        for model_key in active_model_keys:
            h5_path = roots[model_key] / f"{slide_id}.h5"
            with h5py.File(h5_path, "r") as fp:
                ds = fp[feature_key]
                full_arrays[model_key] = np.asarray(ds[:usable_count], dtype=np.float32)
        if ram_cache is not None:
            ram_cache.put(slide_id, full_arrays)

    if max_patches_per_slide > 0 and usable_count > max_patches_per_slide:
        sampled_idx = rng.choice(usable_count, size=max_patches_per_slide, replace=False)
        sampled_idx = np.sort(sampled_idx)
        return {k: v[sampled_idx] for k, v in full_arrays.items()}

    return full_arrays


def iter_batches(
    arrays: Dict[str, np.ndarray],
    batch_size: int,
    shuffle: bool,
    drop_last: bool,
    rng: np.random.Generator,
) -> Iterable[Tuple[Dict[str, torch.Tensor], int]]:
    first_key = next(iter(arrays))
    n = arrays[first_key].shape[0]
    if n == 0:
        return

    order = np.arange(n)
    if shuffle:
        rng.shuffle(order)

    for start in range(0, n, batch_size):
        idx = order[start : start + batch_size]
        if len(idx) == 0:
            continue
        if drop_last and len(idx) < batch_size:
            continue

        batch_tensors = {key: torch.from_numpy(arrays[key][idx]) for key in arrays}
        yield batch_tensors, len(idx)


def run_one_step(
    model: MultiEncoder,
    optimizer: torch.optim.Optimizer,
    batch_tensors: Dict[str, torch.Tensor],
    device: torch.device,
    sim_coeff: float,
    std_coeff: float,
    cov_coeff: float,
    eps: float,
    train: bool,
) -> Dict[str, torch.Tensor]:
    batch_tensors = {
        key: tensor.to(device, non_blocking=True) for key, tensor in batch_tensors.items()
    }

    if train:
        optimizer.zero_grad(set_to_none=True)

    with torch.set_grad_enabled(train):
        embeddings = model(batch_tensors)
        losses = vicreg_multi_loss(
            embeddings=embeddings,
            sim_coeff=sim_coeff,
            std_coeff=std_coeff,
            cov_coeff=cov_coeff,
            eps=eps,
        )
        if train:
            losses["loss"].backward()
            optimizer.step()

    return losses


def log_step_losses(
    logger: TextLogger,
    phase: str,
    step: int,
    losses: Dict[str, torch.Tensor],
) -> None:
    logger.log(
        f"{phase}_step={step} | "
        f"{phase}_loss={float(losses['loss'].item()):.6f} | "
        f"sim_loss={float(losses['sim_loss'].item()):.6f} | "
        f"std_loss={float(losses['std_loss'].item()):.6f} | "
        f"cov_loss={float(losses['cov_loss'].item()):.6f}"
    )


def run_epoch_train_mixed_slides(
    model: MultiEncoder,
    slide_ids: Sequence[str],
    metadata: Dict[str, SlideMeta],
    roots: Dict[str, Path],
    feature_key: str,
    active_model_keys: Sequence[str],
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    batch_size: int,
    drop_last: bool,
    max_patches_per_slide: int,
    sim_coeff: float,
    std_coeff: float,
    cov_coeff: float,
    eps: float,
    rng: np.random.Generator,
    ram_cache: Optional[RamFeatureCache],
    logger: TextLogger,
    phase: str,
    start_step: int,
    step_log_interval: int,
    train_unique_slides_per_batch: int,
) -> Dict[str, float]:
    meter = LossMeter()
    step = start_step
    model.train()

    ordered_slides = list(slide_ids)
    rng.shuffle(ordered_slides)

    target_unique = max(1, min(train_unique_slides_per_batch, len(ordered_slides)))
    next_slide_idx = 0
    active_buffers: List[ActiveSlideBuffer] = []

    def refill_active() -> None:
        nonlocal next_slide_idx
        while len(active_buffers) < target_unique and next_slide_idx < len(ordered_slides):
            slide_id = ordered_slides[next_slide_idx]
            next_slide_idx += 1
            usable_count = metadata[slide_id].usable_count
            arrays = load_slide_features(
                slide_id=slide_id,
                roots=roots,
                feature_key=feature_key,
                active_model_keys=active_model_keys,
                usable_count=usable_count,
                max_patches_per_slide=max_patches_per_slide,
                rng=rng,
                ram_cache=ram_cache,
            )
            first_key = active_model_keys[0]
            n = arrays[first_key].shape[0]
            if n < 1:
                continue
            order = np.arange(n)
            rng.shuffle(order)
            active_buffers.append(
                ActiveSlideBuffer(slide_id=slide_id, arrays=arrays, order=order, cursor=0)
            )

    refill_active()

    while active_buffers:
        selected_count = min(target_unique, len(active_buffers))
        selected_indices = rng.choice(len(active_buffers), size=selected_count, replace=False)
        chunks: Dict[str, List[np.ndarray]] = {key: [] for key in active_model_keys}
        collected = 0

        for rank, buf_idx in enumerate(selected_indices):
            if collected >= batch_size:
                break
            entry = active_buffers[int(buf_idx)]
            remaining = entry.remaining()
            if remaining < 1:
                continue
            slides_left = selected_count - rank
            wanted = (batch_size - collected + slides_left - 1) // slides_left
            take = min(wanted, remaining)
            if take < 1:
                continue
            idx = entry.order[entry.cursor : entry.cursor + take]
            entry.cursor += take
            for key in active_model_keys:
                chunks[key].append(entry.arrays[key][idx])
            collected += take

        if collected < batch_size:
            for buf_idx in rng.permutation(len(active_buffers)):
                if collected >= batch_size:
                    break
                entry = active_buffers[int(buf_idx)]
                remaining = entry.remaining()
                if remaining < 1:
                    continue
                take = min(batch_size - collected, remaining)
                if take < 1:
                    continue
                idx = entry.order[entry.cursor : entry.cursor + take]
                entry.cursor += take
                for key in active_model_keys:
                    chunks[key].append(entry.arrays[key][idx])
                collected += take

        for idx in range(len(active_buffers) - 1, -1, -1):
            if active_buffers[idx].remaining() < 1:
                del active_buffers[idx]
        refill_active()

        if collected < 1:
            break
        if drop_last and collected < batch_size:
            break

        batch_tensors = {
            key: torch.from_numpy(np.concatenate(chunks[key], axis=0))
            for key in active_model_keys
        }
        losses = run_one_step(
            model=model,
            optimizer=optimizer,
            batch_tensors=batch_tensors,
            device=device,
            sim_coeff=sim_coeff,
            std_coeff=std_coeff,
            cov_coeff=cov_coeff,
            eps=eps,
            train=True,
        )
        meter.update(losses, batch_size=collected)
        step += 1
        if step_log_interval > 0 and (step % step_log_interval == 0):
            log_step_losses(logger=logger, phase=phase, step=step, losses=losses)

    return meter.average()


def run_epoch(
    model: MultiEncoder,
    slide_ids: Sequence[str],
    metadata: Dict[str, SlideMeta],
    roots: Dict[str, Path],
    feature_key: str,
    active_model_keys: Sequence[str],
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    batch_size: int,
    drop_last: bool,
    max_patches_per_slide: int,
    sim_coeff: float,
    std_coeff: float,
    cov_coeff: float,
    eps: float,
    train: bool,
    rng: np.random.Generator,
    ram_cache: Optional[RamFeatureCache],
    logger: TextLogger,
    phase: str,
    start_step: int,
    step_log_interval: int,
    train_unique_slides_per_batch: int,
) -> Dict[str, float]:
    if train and train_unique_slides_per_batch > 1:
        return run_epoch_train_mixed_slides(
            model=model,
            slide_ids=slide_ids,
            metadata=metadata,
            roots=roots,
            feature_key=feature_key,
            active_model_keys=active_model_keys,
            optimizer=optimizer,
            device=device,
            batch_size=batch_size,
            drop_last=drop_last,
            max_patches_per_slide=max_patches_per_slide,
            sim_coeff=sim_coeff,
            std_coeff=std_coeff,
            cov_coeff=cov_coeff,
            eps=eps,
            rng=rng,
            ram_cache=ram_cache,
            logger=logger,
            phase=phase,
            start_step=start_step,
            step_log_interval=step_log_interval,
            train_unique_slides_per_batch=train_unique_slides_per_batch,
        )

    meter = LossMeter()
    step = start_step

    ordered_slides = list(slide_ids)
    if train:
        rng.shuffle(ordered_slides)
        model.train()
    else:
        model.eval()

    for slide_id in ordered_slides:
        usable_count = metadata[slide_id].usable_count
        arrays = load_slide_features(
            slide_id=slide_id,
            roots=roots,
            feature_key=feature_key,
            active_model_keys=active_model_keys,
            usable_count=usable_count,
            max_patches_per_slide=max_patches_per_slide,
            rng=rng,
            ram_cache=ram_cache,
        )

        for batch_tensors, batch_n in iter_batches(
            arrays=arrays,
            batch_size=batch_size,
            shuffle=train,
            drop_last=drop_last if train else False,
            rng=rng,
        ):
            losses = run_one_step(
                model=model,
                optimizer=optimizer,
                batch_tensors=batch_tensors,
                device=device,
                sim_coeff=sim_coeff,
                std_coeff=std_coeff,
                cov_coeff=cov_coeff,
                eps=eps,
                train=train,
            )

            meter.update(losses, batch_size=batch_n)
            step += 1
            if step_log_interval > 0 and (step % step_log_interval == 0):
                log_step_losses(logger=logger, phase=phase, step=step, losses=losses)

        del arrays

    return meter.average()


def count_effective_patches(
    slide_ids: Sequence[str],
    metadata: Dict[str, SlideMeta],
    max_patches_per_slide: int,
) -> int:
    total = 0
    for slide_id in slide_ids:
        n = metadata[slide_id].usable_count
        if max_patches_per_slide > 0:
            n = min(n, max_patches_per_slide)
        total += n
    return total


def append_csv_row(path: Path, fieldnames: Sequence[str], row: Dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(fieldnames))
        if write_header:
            writer.writeheader()
        writer.writerow({k: row.get(k, "") for k in fieldnames})


def parse_float_or_nan(value: object) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def run_downstream_auroc(
    checkpoint_path: Path,
    fold: int,
    epoch: int,
    args: argparse.Namespace,
    fold_log_dir: Path,
) -> Tuple[float, Path, Path]:
    downstream_script = Path(args.downstream_script).expanduser().resolve()
    if not downstream_script.exists():
        raise FileNotFoundError(f"Downstream script not found: {downstream_script}")

    if args.downstream_output_root:
        downstream_base = Path(args.downstream_output_root).expanduser().resolve()
    else:
        downstream_base = fold_log_dir / "downstream_runs"
    downstream_run_root = downstream_base / f"fold{fold}" / f"epoch{epoch:04d}"
    downstream_run_root.mkdir(parents=True, exist_ok=True)

    downstream_log_path = fold_log_dir / f"downstream_epoch{epoch:04d}.log"
    cmd = [
        sys.executable,
        str(downstream_script),
        "--encoder_checkpoint",
        str(checkpoint_path),
        "--active_models",
        "from_ckpt",
        "--folds",
        str(fold),
        "--virchow2_root",
        args.downstream_virchow2_root,
        "--lunit_vits8_root",
        args.downstream_lunit_vits8_root,
        "--hoptimus1_root",
        args.downstream_hoptimus1_root,
        "--split_dir",
        args.split_dir,
        "--fold_filename_pattern",
        args.fold_filename_pattern,
        "--output_root",
        str(downstream_run_root),
        "--epochs",
        str(args.downstream_epochs),
        "--patience",
        str(args.downstream_patience),
        "--device",
        args.downstream_device,
        "--no-progress",
    ]
    with downstream_log_path.open("w", encoding="utf-8") as log_fp:
        subprocess.run(cmd, stdout=log_fp, stderr=subprocess.STDOUT, check=True)

    downstream_summary_csv = downstream_run_root / "summary" / "classical_internal_summary.csv"
    if not downstream_summary_csv.exists():
        raise FileNotFoundError(f"Downstream summary CSV not found: {downstream_summary_csv}")

    with downstream_summary_csv.open("r", encoding="utf-8", newline="") as fp:
        rows = list(csv.DictReader(fp))
    if not rows:
        raise RuntimeError(f"No downstream summary rows found in: {downstream_summary_csv}")

    auroc = parse_float_or_nan(rows[-1].get("auroc_mean"))
    return auroc, downstream_log_path, downstream_summary_csv


def train_one_fold(
    fold: int,
    split: FoldSplit,
    metadata: Dict[str, SlideMeta],
    input_dims: Dict[str, int],
    active_model_keys: Sequence[str],
    roots: Dict[str, Path],
    args: argparse.Namespace,
    run_stem: str,
    global_summary_csv_path: Path,
    device: torch.device,
) -> Dict[str, str]:
    train_ids, dropped_train = filter_slides_with_metadata(split.train_slide_ids, metadata)
    val_ids, dropped_val = filter_slides_with_metadata(split.val_slide_ids, metadata)

    if not train_ids:
        raise RuntimeError(f"Fold {fold}: no valid train slides after filtering.")
    if not val_ids:
        raise RuntimeError(f"Fold {fold}: no valid val slides after filtering.")

    fold_name = f"{run_stem}_fold{fold}"
    fold_model_dir = Path(args.models_dir) / fold_name
    fold_log_dir = Path(args.logs_dir) / fold_name
    fold_model_dir.mkdir(parents=True, exist_ok=True)
    fold_log_dir.mkdir(parents=True, exist_ok=True)

    train_log_path = fold_log_dir / "train.log"
    downstream_auroc_csv = fold_log_dir / "downstream_auroc.csv"
    logger = TextLogger(train_log_path)

    logger.log(f"Fold {fold} started")
    logger.log(f"CSV: {split.csv_path}")
    logger.log(f"Train slides: {len(train_ids)} (dropped={dropped_train})")
    logger.log(f"Val slides: {len(val_ids)} (dropped={dropped_val})")
    logger.log("Active models: " + ",".join(active_model_keys))
    logger.log(
        "Input dims: "
        + ", ".join([f"{key}={input_dims[key]}" for key in active_model_keys])
    )
    logger.log(f"Device: {device}")
    logger.log(
        "Config: "
        f"epochs={args.epochs}, batch_size={args.batch_size}, lr={args.learning_rate}, "
        f"hidden_dim={args.hidden_dim}, output_dim={args.output_dim}, norm_type={args.norm_type}, "
        f"sim={args.sim_coefficient}, std={args.std_coefficient}, cov={args.cov_coefficient}, "
        f"train_unique_slides_per_batch={args.train_unique_slides_per_batch}, "
        f"save_every_epochs={args.save_every_epochs}"
    )
    logger.log(f"Fold model dir: {fold_model_dir}")
    logger.log(f"Fold log dir: {fold_log_dir}")
    logger.log(f"Global summary CSV: {global_summary_csv_path}")

    train_patch_count = count_effective_patches(
        slide_ids=train_ids,
        metadata=metadata,
        max_patches_per_slide=args.max_train_patches_per_slide,
    )
    val_patch_count = count_effective_patches(
        slide_ids=val_ids,
        metadata=metadata,
        max_patches_per_slide=args.max_val_patches_per_slide,
    )
    logger.log(f"Effective train patches/epoch: {train_patch_count}")
    logger.log(f"Effective val patches/epoch: {val_patch_count}")

    fold_seed = args.seed + fold
    set_seed(fold_seed)

    model = MultiEncoder(
        input_dims=input_dims,
        hidden_dim=args.hidden_dim,
        output_dim=args.output_dim,
        norm_type=args.norm_type,
        model_keys=active_model_keys,
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    ram_cache = RamFeatureCache(max_gb=args.ram_cache_max_gb)
    logger.log(f"RAM feature cache: {ram_cache.status()}")

    fold_summary_fields = [
        "setting",
        "fold",
        "epoch",
        "auroc",
        "encoder_checkpoint",
        "train_log_path",
        "downstream_log_path",
        "downstream_summary_path",
        "timestamp",
    ]
    fold_local_fields = [
        "epoch",
        "auroc",
        "encoder_checkpoint",
        "downstream_log_path",
        "downstream_summary_path",
        "timestamp",
    ]

    global_train_step = 0
    global_val_step = 0
    saved_epochs: List[int] = []
    last_val_stats: Optional[Dict[str, float]] = None

    def save_and_run_downstream(epoch_to_save: int, val_stats_to_save: Dict[str, float]) -> None:
        checkpoint_path = fold_model_dir / f"epoch{epoch_to_save:04d}.pt"
        checkpoint = {
            "fold": fold,
            "epoch": epoch_to_save,
            "val_loss": float(val_stats_to_save["loss"]),
            "input_dims": input_dims,
            "output_dim": args.output_dim,
            "hidden_dim": args.hidden_dim,
            "norm_type": args.norm_type,
            "state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "args": vars(args),
        }
        torch.save(checkpoint, checkpoint_path)
        logger.log(f"Saved checkpoint: {checkpoint_path}")

        auroc, downstream_log_path, downstream_summary_path = run_downstream_auroc(
            checkpoint_path=checkpoint_path,
            fold=fold,
            epoch=epoch_to_save,
            args=args,
            fold_log_dir=fold_log_dir,
        )
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        row = {
            "setting": run_stem,
            "fold": fold,
            "epoch": epoch_to_save,
            "auroc": f"{auroc:.6f}",
            "encoder_checkpoint": str(checkpoint_path),
            "train_log_path": str(train_log_path),
            "downstream_log_path": str(downstream_log_path),
            "downstream_summary_path": str(downstream_summary_path),
            "timestamp": timestamp,
        }
        append_csv_row(global_summary_csv_path, fold_summary_fields, row)
        append_csv_row(downstream_auroc_csv, fold_local_fields, row)
        logger.log(f"Downstream AUROC @ epoch {epoch_to_save:04d}: {auroc:.6f}")
        logger.log(f"Downstream log: {downstream_log_path}")
        saved_epochs.append(epoch_to_save)

    for epoch in range(1, args.epochs + 1):
        train_rng = np.random.default_rng(fold_seed * 1000 + epoch)
        val_rng = np.random.default_rng(fold_seed * 2000 + epoch)

        train_stats = run_epoch(
            model=model,
            slide_ids=train_ids,
            metadata=metadata,
            roots=roots,
            feature_key=args.feature_key,
            active_model_keys=active_model_keys,
            optimizer=optimizer,
            device=device,
            batch_size=args.batch_size,
            drop_last=bool(args.drop_last),
            max_patches_per_slide=args.max_train_patches_per_slide,
            sim_coeff=args.sim_coefficient,
            std_coeff=args.std_coefficient,
            cov_coeff=args.cov_coefficient,
            eps=args.eps,
            train=True,
            rng=train_rng,
            ram_cache=ram_cache,
            logger=logger,
            phase="train",
            start_step=global_train_step,
            step_log_interval=args.step_log_interval,
            train_unique_slides_per_batch=args.train_unique_slides_per_batch,
        )
        global_train_step += int(train_stats["batches"])

        with torch.no_grad():
            val_stats = run_epoch(
                model=model,
                slide_ids=val_ids,
                metadata=metadata,
                roots=roots,
                feature_key=args.feature_key,
                active_model_keys=active_model_keys,
                optimizer=optimizer,
                device=device,
                batch_size=args.batch_size,
                drop_last=False,
                max_patches_per_slide=args.max_val_patches_per_slide,
                sim_coeff=args.sim_coefficient,
                std_coeff=args.std_coefficient,
                cov_coeff=args.cov_coefficient,
                eps=args.eps,
                train=False,
                rng=val_rng,
                ram_cache=ram_cache,
                logger=logger,
                phase="val",
                start_step=global_val_step,
                step_log_interval=args.step_log_interval,
                train_unique_slides_per_batch=1,
            )
        global_val_step += int(val_stats["batches"])
        last_val_stats = val_stats
        logger.log(
            f"Epoch {epoch:03d}/{args.epochs} | "
            f"train_step={global_train_step} | "
            f"train_loss={train_stats['loss']:.6f} | "
            f"train_sim={train_stats['sim_loss']:.6f} | "
            f"train_std={train_stats['std_loss']:.6f} | "
            f"train_cov={train_stats['cov_loss']:.6f} | "
            f"val_step={global_val_step} | "
            f"val_loss={val_stats['loss']:.6f} | "
            f"val_sim={val_stats['sim_loss']:.6f} | "
            f"val_std={val_stats['std_loss']:.6f} | "
            f"val_cov={val_stats['cov_loss']:.6f}"
        )

        if epoch % args.save_every_epochs == 0:
            save_and_run_downstream(epoch_to_save=epoch, val_stats_to_save=val_stats)

    if bool(args.save_last) and args.epochs > 0 and (args.epochs % args.save_every_epochs != 0):
        if last_val_stats is None:
            raise RuntimeError("No validation stats available for final save.")
        save_and_run_downstream(epoch_to_save=args.epochs, val_stats_to_save=last_val_stats)

    if not saved_epochs:
        logger.log("No checkpoints saved. Check --save_every_epochs and --epochs settings.")
    else:
        logger.log("Saved/evaluated epochs: " + ",".join(str(ep) for ep in saved_epochs))

    logger.log(f"Fold {fold} finished")
    logger.log(f"RAM feature cache(final): {ram_cache.status()}")
    logger.close()

    return {
        "fold": str(fold),
        "saved_epochs": ",".join(str(ep) for ep in saved_epochs),
        "model_dir": str(fold_model_dir),
        "log_path": str(train_log_path),
        "downstream_auroc_csv": str(downstream_auroc_csv),
    }


def main() -> None:
    args = parse_args()

    if h5py is None:
        raise ImportError(
            "h5py is required for this script. Please install it (e.g., `pip install h5py`)."
        )
    if args.train_unique_slides_per_batch < 1:
        raise ValueError("--train_unique_slides_per_batch must be >= 1.")
    if args.save_every_epochs < 1:
        raise ValueError("--save_every_epochs must be >= 1.")

    folds = parse_folds(args.folds)
    active_model_keys = parse_active_models(args.active_models)
    set_seed(args.seed)

    roots = {
        "virchow2": Path(args.virchow2_root),
        "lunit_vits8": Path(args.lunit_vits8_root),
        "hoptimus1": Path(args.hoptimus1_root),
    }
    split_dir = Path(args.split_dir)
    models_dir = Path(args.models_dir)
    logs_dir = Path(args.logs_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)
    foundation_root = models_dir.parent
    global_summary_csv_path = (
        Path(args.summary_csv_path).expanduser().resolve()
        if args.summary_csv_path
        else (foundation_root / "summary.csv")
    )

    fold_splits: Dict[int, FoldSplit] = {}
    union_slide_ids: List[str] = []
    for fold in folds:
        csv_path = split_dir / args.fold_filename_pattern.format(fold=fold)
        split = read_fold_split(csv_path)
        fold_splits[fold] = split
        union_slide_ids.extend(split.train_slide_ids)
        union_slide_ids.extend(split.val_slide_ids)
        union_slide_ids.extend(split.test_slide_ids)

    union_slide_ids = unique_preserve_order(union_slide_ids)
    if not union_slide_ids:
        raise RuntimeError("No slide IDs found from the requested folds.")

    print(f"[Setup] Total unique slides across requested folds: {len(union_slide_ids)}", flush=True)
    metadata, input_dims = build_metadata(
        all_slide_ids=union_slide_ids,
        roots=roots,
        feature_key=args.feature_key,
        active_model_keys=active_model_keys,
    )
    print(f"[Setup] Metadata built for {len(metadata)} slides", flush=True)
    print("[Setup] Active models -> " + ",".join(active_model_keys), flush=True)
    print(
        "[Setup] Input dims -> "
        + ", ".join([f"{key}={input_dims[key]}" for key in active_model_keys]),
        flush=True,
    )
    print(f"[Setup] Global summary CSV -> {global_summary_csv_path}", flush=True)

    device = resolve_device(args.device)

    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    run_stem = (
        "VICRegAlign"
        f"_models{'-'.join(active_model_keys)}"
        f"_bs{args.batch_size}"
        f"_lr{format_tag(args.learning_rate)}"
        f"_hd{args.hidden_dim}"
        f"_out{args.output_dim}"
        f"_norm{args.norm_type}"
        f"_sim{format_tag(args.sim_coefficient)}"
        f"_std{format_tag(args.std_coefficient)}"
        f"_cov{format_tag(args.cov_coefficient)}"
        f"_usb{args.train_unique_slides_per_batch}"
        f"_ep{args.epochs}"
        f"_{timestamp}"
    )

    summary_rows: List[Dict[str, str]] = []
    for fold in folds:
        summary = train_one_fold(
            fold=fold,
            split=fold_splits[fold],
            metadata=metadata,
            input_dims=input_dims,
            active_model_keys=active_model_keys,
            roots=roots,
            args=args,
            run_stem=run_stem,
            global_summary_csv_path=global_summary_csv_path,
            device=device,
        )
        summary_rows.append(summary)

    summary_path = logs_dir / f"{run_stem}_summary.txt"
    with summary_path.open("w", encoding="utf-8") as fp:
        for row in summary_rows:
            fp.write(
                f"fold={row['fold']}\t"
                f"saved_epochs={row['saved_epochs']}\t"
                f"model_dir={row['model_dir']}\t"
                f"log_path={row['log_path']}\t"
                f"downstream_auroc_csv={row['downstream_auroc_csv']}\n"
            )

    print(f"[Done] Summary saved to: {summary_path}", flush=True)
    print(f"[Done] Global summary appended to: {global_summary_csv_path}", flush=True)


if __name__ == "__main__":
    main()
