"""
Classical internal MIL training + test inference using frozen front-end encoders.

Front-end:
- Loads encoder checkpoint trained by Encoder_Training.py (MultiEncoder)
- Encodes per-patch parquet features into aligned latent vectors
- Fuses multi-model embeddings (mean/concat) or uses two-way gated mixing (shared+private)

Back-end:
- Uses the MIL architecture from reference_code_MIL.py
  (SingleStreamMILNet + gated/self-attn/mean pooling)
- Trains on split=train, validates on split=val
- Saves best model by val loss
- Runs inference on split=test and writes per-slide predictions
"""

import argparse
import csv
import hashlib
import logging
import math
import random
import re
from collections import defaultdict
from copy import deepcopy
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch.utils.data import DataLoader, Dataset
from encoder_training_hidden.models import MultiEncoder

try:
    import pyarrow.parquet as pq
except ImportError:
    pq = None

try:
    from tqdm.auto import tqdm
except Exception:  # pragma: no cover
    tqdm = None


MODEL_KEYS = ("virchow2", "lunit_vits8", "hoptimus1")
NORM_TYPES = ("bn", "ln")
NA_TOKENS = {"", "#N/A", "N/A", "NA", "NAN", "NONE", "NULL"}
PARQUET_SUFFIX = "_features_HavocCoordinates.parquet"

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_VIRCHOW2_ROOT = (
    "/home/jy6923/tmp/data/TCGA-LUAD/20x_224px_0px_overlap/"
    "grandqc_parquet_virchow2"
)
DEFAULT_LUNIT_VITS8_ROOT = (
    "/home/jy6923/tmp/data/TCGA-LUAD/20x_224px_0px_overlap/"
    "grandqc_parquet_lunit-vits8"
)
DEFAULT_HOPTIMUS1_ROOT = (
    "/home/jy6923/tmp/data/TCGA-LUAD/20x_224px_0px_overlap/"
    "grandqc_parquet_hoptimus1"
)
DEFAULT_SPLIT_DIR = str(PROJECT_ROOT / "labels" / "lung" / "internal" / "taskA" / "EGFR")
DEFAULT_OUTPUT_ROOT = str(
    PROJECT_ROOT
    / "results"
    / "lung"
    / "Foundation_model_for_Foundation_models"
    / "classical_internal"
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Train internal MIL with frozen encoder front-end and run test inference."
    )

    p.add_argument("--encoder_checkpoint", type=str, required=True)
    p.add_argument(
        "--active_models",
        type=str,
        default="from_ckpt",
        help="from_ckpt | all | comma subset of ckpt models (>=2), e.g. virchow2,hoptimus1",
    )
    p.add_argument("--fusion", type=str, default="mean", choices=["mean", "concat", "gated_mix4"])
    p.add_argument(
        "--gate_hidden_dim",
        type=int,
        default=256,
        help="Hidden dimension of patch-wise gating MLP used when fusion=gated_mix4.",
    )
    p.add_argument(
        "--gate_dropout",
        type=float,
        default=0.0,
        help="Dropout in gating MLP used when fusion=gated_mix4.",
    )
    p.add_argument(
        "--gate_temperature",
        type=float,
        default=1.5,
        help="Softmax temperature for gated_mix4 gate logits (>1.0 helps reduce collapse).",
    )
    p.add_argument(
        "--gate_balance_coeff",
        type=float,
        default=0.05,
        help="Coefficient for batch-level gate usage balance regularization in gated_mix4.",
    )
    p.add_argument(
        "--gate_entropy_coeff",
        type=float,
        default=0.01,
        help="Coefficient for per-patch gate entropy regularization in gated_mix4.",
    )
    p.add_argument(
        "--gate_input_mode",
        type=str,
        default="mean_dev",
        choices=["raw", "mean_dev"],
        help=(
            "Gate input representation for gated_mix4. "
            "'raw' uses concatenated raw foundation features, "
            "'mean_dev' uses shared mean + per-model deviations."
        ),
    )

    p.add_argument("--virchow2_root", type=str, default=DEFAULT_VIRCHOW2_ROOT)
    p.add_argument("--lunit_vits8_root", type=str, default=DEFAULT_LUNIT_VITS8_ROOT)
    p.add_argument("--hoptimus1_root", type=str, default=DEFAULT_HOPTIMUS1_ROOT)
    p.add_argument(
        "--feature_key",
        type=str,
        default="features",
        help=(
            "Optional fallback feature column for parquet formats that do not expose numeric "
            "columns (unused for grandqc parquet)."
        ),
    )
    p.add_argument(
        "--patch_ids_key",
        type=str,
        default="patch_id",
        help=(
            "Column name for patch ids in parquet "
            "(used only when selected patch-id filtering is enabled)."
        ),
    )
    p.add_argument(
        "--selected_patch_ids_csv",
        type=str,
        default="",
        help=(
            "Optional CSV to restrict MIL to selected patches only. "
            "Supported columns: slide_id + patch_index (int) or slide_id + patch_id (string)."
        ),
    )
    p.add_argument(
        "--coords_key",
        type=str,
        default="Coor",
        help=(
            "Column name for patch coordinates in parquet "
            "(used only when coord filtering is enabled)."
        ),
    )
    p.add_argument(
        "--selected_patch_coords_csv",
        type=str,
        default="",
        help=(
            "Optional CSV to restrict MIL to selected patches by coordinates. "
            "Supported columns: slide_id + (x,y) or (coord_x,coord_y)."
        ),
    )
    p.add_argument(
        "--patch_sample_ratio",
        type=float,
        default=1.0,
        help=(
            "Per-slide patch subsampling ratio in (0,1]. "
            "Applied after optional selected-patch filters. 1.0 means use all patches."
        ),
    )

    p.add_argument("--split_dir", type=str, default=DEFAULT_SPLIT_DIR)
    p.add_argument("--fold_filename_pattern", type=str, default="EGFR_split_5fold_fold{fold}.csv")
    p.add_argument("--folds", type=str, default="all", help="all or comma-separated folds")

    p.add_argument("--output_root", type=str, default=DEFAULT_OUTPUT_ROOT)

    # MIL architecture (from reference_code_MIL.py)
    p.add_argument(
        "--compress_dim",
        type=int,
        default=64,
        help="Deprecated/ignored in this script (front-end encoder already performs patch embedding).",
    )
    p.add_argument("--mlp_hidden_dim", type=str, default="0")
    p.add_argument("--dropout", type=float, default=0.0)
    p.add_argument("--pooling", type=str, default="gated", choices=["gated", "mean", "self_attn"])
    p.add_argument("--attn_hidden_dim", type=int, default=128)
    p.add_argument("--attn_dropout", type=float, default=0.0)
    p.add_argument("--attn_temperature", type=float, default=1.0)
    p.add_argument("--self_attn_dim", type=int, default=128)

    # Training
    p.add_argument("--batch_size", type=int, default=2, help="Slides per MIL batch")
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--grad_accum_steps", type=int, default=1)
    p.add_argument("--lr", type=float, default=0.01)
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--epochs", type=int, default=10000)
    p.add_argument("--patience", type=int, default=50)

    # Encoding / runtime
    p.add_argument(
        "--encode_batch_size",
        type=int,
        default=8192,
        help="Patch chunk size for front-end encoder forward.",
    )
    p.add_argument(
        "--encoder_amp",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable autocast during front-end encoding on CUDA.",
    )
    p.add_argument(
        "--amp",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable mixed precision for MIL training/eval on CUDA.",
    )
    p.add_argument(
        "--progress",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Show progress bars where available.",
    )

    p.add_argument("--device", type=str, default="cuda:1", help="auto|cpu|cuda|cuda:1...")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(device_arg: str) -> torch.device:
    arg = device_arg.strip().lower()
    if arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if arg.startswith("cuda") and not torch.cuda.is_available():
        print("WARNING: CUDA requested but unavailable. Falling back to CPU.")
        return torch.device("cpu")
    return torch.device(device_arg)


def parse_binary_label(value) -> Optional[int]:
    if value is None:
        return None
    s = str(value).strip()
    if s.upper() in NA_TOKENS:
        return None
    try:
        v = float(s)
    except ValueError:
        return None
    if math.isnan(v):
        return None
    if v == 0.0:
        return 0
    if v == 1.0:
        return 1
    return None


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
            raise ValueError(f"Fold must be between 0 and 4, got {fold}")
        folds.append(fold)
    if not folds:
        raise ValueError("No valid folds were provided.")
    return sorted(set(folds))


def unique_preserve_order(items: Iterable[str]) -> List[str]:
    return list(dict.fromkeys(items))


def stable_slide_seed(slide_id: str, base_seed: int) -> int:
    digest = hashlib.blake2b(slide_id.encode("utf-8"), digest_size=8).digest()
    sid_seed = int.from_bytes(digest, byteorder="little", signed=False)
    return (sid_seed ^ int(base_seed)) & 0xFFFFFFFFFFFFFFFF


def make_dirs(root: Path) -> Dict[str, Path]:
    out = {
        "root": root,
        "logs": root / "logs",
        "models": root / "models",
        "predictions": root / "predictions",
        "summary": root / "summary",
    }
    for p in out.values():
        p.mkdir(parents=True, exist_ok=True)
    return out


def get_logger(log_path: Path) -> logging.Logger:
    logger = logging.getLogger(f"classical_internal_{log_path.name}")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    if logger.handlers:
        logger.handlers.clear()

    fmt = logging.Formatter("%(asctime)s | %(message)s", "%Y-%m-%d %H:%M:%S")
    fh = logging.FileHandler(log_path)
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    sh = logging.StreamHandler()
    sh.setFormatter(fmt)
    logger.addHandler(sh)
    return logger


def strip_module_prefix(state_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    out = {}
    for k, v in state_dict.items():
        if k.startswith("module."):
            out[k[len("module."):]] = v
        else:
            out[k] = v
    return out


def normalize_encoder_state_dict_format(state_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """
    Support both encoder checkpoint formats:
    - New: encoders.<model>.*
    - Legacy: <model>_encoder.*
    """
    has_new = any(k.startswith("encoders.") for k in state_dict.keys())
    if has_new:
        return state_dict

    legacy_prefix_map = {
        "virchow2_encoder.": "encoders.virchow2.",
        "lunit_vits8_encoder.": "encoders.lunit_vits8.",
        "hoptimus1_encoder.": "encoders.hoptimus1.",
    }

    out: Dict[str, torch.Tensor] = {}
    for k, v in state_dict.items():
        mapped = None
        for old_prefix, new_prefix in legacy_prefix_map.items():
            if k.startswith(old_prefix):
                mapped = new_prefix + k[len(old_prefix):]
                break
        out[mapped if mapped is not None else k] = v
    return out


def infer_ckpt_model_keys(state_dict: Dict[str, torch.Tensor]) -> List[str]:
    found: List[str] = []
    for key in state_dict:
        if key.startswith("encoders."):
            parts = key.split(".")
            if len(parts) >= 3:
                found.append(parts[1])
    uniq = unique_preserve_order(found)
    ordered = [k for k in MODEL_KEYS if k in uniq]
    others = [k for k in uniq if k not in MODEL_KEYS]
    return ordered + others


def parse_active_models(active_models_arg: str, ckpt_model_keys: Sequence[str]) -> List[str]:
    text = active_models_arg.strip().lower()
    ckpt_set = set(ckpt_model_keys)

    if text in {"from_ckpt", "all"}:
        active = list(ckpt_model_keys)
    else:
        requested = [t.strip() for t in active_models_arg.split(",") if t.strip()]
        if not requested:
            raise ValueError("No active models were provided.")
        invalid = [m for m in requested if m not in ckpt_set]
        if invalid:
            raise ValueError(
                f"Requested model(s) not in checkpoint: {invalid}. "
                f"Checkpoint models: {list(ckpt_model_keys)}"
            )
        active = unique_preserve_order(requested)

    if len(active) < 1:
        raise ValueError("At least one model is required.")
    return active


def load_frozen_encoder(
    ckpt_path: str,
    active_models_arg: str,
    device: torch.device,
) -> Tuple[MultiEncoder, List[str], Dict[str, int], int, Dict]:
    ckpt = torch.load(ckpt_path, map_location="cpu")
    if not isinstance(ckpt, dict) or "state_dict" not in ckpt:
        raise ValueError(f"Invalid encoder checkpoint format: {ckpt_path}")

    state_dict = strip_module_prefix(ckpt["state_dict"])
    state_dict = normalize_encoder_state_dict_format(state_dict)
    ckpt_models = infer_ckpt_model_keys(state_dict)
    if not ckpt_models:
        raise ValueError("Failed to infer encoder model keys from checkpoint.")

    active_models = parse_active_models(active_models_arg, ckpt_models)

    input_dims_raw = ckpt.get("input_dims", {})
    if not input_dims_raw:
        raise ValueError("Checkpoint missing 'input_dims'.")
    input_dims = {m: int(input_dims_raw[m]) for m in active_models}

    hidden_dim = int(ckpt.get("hidden_dim", 0))
    output_dim = int(ckpt.get("output_dim", 128))
    ckpt_args = ckpt.get("args", {})
    norm_type = ckpt.get("norm_type", ckpt_args.get("norm_type", "bn"))
    norm_type = str(norm_type).strip().lower()
    if norm_type not in NORM_TYPES:
        raise ValueError(f"Unsupported norm_type in checkpoint: {norm_type}")

    encoder = MultiEncoder(
        input_dims=input_dims,
        hidden_dim=hidden_dim,
        output_dim=output_dim,
        projector_output_dim=0,
        norm_type=norm_type,
        model_keys=active_models,
    )

    filtered_state = {
        k: v
        for k, v in state_dict.items()
        if any(k.startswith(f"encoders.{m}.") for m in active_models)
    }
    encoder.load_state_dict(filtered_state, strict=True)
    encoder.to(device)
    encoder.eval()
    for p in encoder.parameters():
        p.requires_grad = False

    ckpt["resolved_norm_type"] = norm_type
    return encoder, active_models, input_dims, output_dim, ckpt


def normalize_private_state_dict_format(state_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """
    Normalize private-branch checkpoint keys to MultiEncoder-compatible format:
    private_encoders.<model>.* -> encoders.<model>.*
    """
    out: Dict[str, torch.Tensor] = {}
    for k, v in state_dict.items():
        if k.startswith("private_encoders."):
            out["encoders." + k[len("private_encoders."):]] = v
        else:
            out[k] = v
    return out


def load_frozen_two_way_encoders(
    ckpt_path: str,
    active_models_arg: str,
    device: torch.device,
) -> Tuple[MultiEncoder, MultiEncoder, List[str], Dict[str, int], int, Dict]:
    ckpt = torch.load(ckpt_path, map_location="cpu")
    if not isinstance(ckpt, dict) or "state_dict" not in ckpt:
        raise ValueError(f"Invalid encoder checkpoint format: {ckpt_path}")

    shared_state = strip_module_prefix(ckpt["state_dict"])
    shared_state = normalize_encoder_state_dict_format(shared_state)
    ckpt_models = infer_ckpt_model_keys(shared_state)
    if not ckpt_models:
        raise ValueError("Failed to infer encoder model keys from checkpoint.")

    active_models = parse_active_models(active_models_arg, ckpt_models)
    input_dims_raw = ckpt.get("input_dims", {})
    if not input_dims_raw:
        raise ValueError("Checkpoint missing 'input_dims'.")
    input_dims = {m: int(input_dims_raw[m]) for m in active_models}

    hidden_dim = int(ckpt.get("hidden_dim", 0))
    output_dim = int(ckpt.get("output_dim", 128))
    ckpt_args = ckpt.get("args", {})
    norm_type = ckpt.get("norm_type", ckpt_args.get("norm_type", "bn"))
    norm_type = str(norm_type).strip().lower()
    if norm_type not in NORM_TYPES:
        raise ValueError(f"Unsupported norm_type in checkpoint: {norm_type}")

    private_state_raw = ckpt.get("private_state_dict")
    if not isinstance(private_state_raw, dict) or not private_state_raw:
        raise ValueError(
            "fusion=gated_mix4 requires checkpoint with non-empty 'private_state_dict'."
        )
    private_hidden_dim = int(ckpt_args.get("twoway_private_hidden_dim", -1))
    if private_hidden_dim < 0:
        private_hidden_dim = hidden_dim

    shared_encoder = MultiEncoder(
        input_dims=input_dims,
        hidden_dim=hidden_dim,
        output_dim=output_dim,
        projector_output_dim=0,
        norm_type=norm_type,
        model_keys=active_models,
    )
    shared_filtered = {
        k: v
        for k, v in shared_state.items()
        if any(k.startswith(f"encoders.{m}.") for m in active_models)
    }
    shared_encoder.load_state_dict(shared_filtered, strict=True)
    shared_encoder.to(device)
    shared_encoder.eval()
    for p in shared_encoder.parameters():
        p.requires_grad = False

    private_state = strip_module_prefix(private_state_raw)
    private_state = normalize_private_state_dict_format(private_state)
    private_encoder = MultiEncoder(
        input_dims=input_dims,
        hidden_dim=private_hidden_dim,
        output_dim=output_dim,
        projector_output_dim=0,
        norm_type=norm_type,
        model_keys=active_models,
    )
    private_filtered = {
        k: v
        for k, v in private_state.items()
        if any(k.startswith(f"encoders.{m}.") for m in active_models) and ".projector." not in k
    }
    private_encoder.load_state_dict(private_filtered, strict=True)
    private_encoder.to(device)
    private_encoder.eval()
    for p in private_encoder.parameters():
        p.requires_grad = False

    ckpt["resolved_norm_type"] = norm_type
    ckpt["resolved_private_hidden_dim"] = private_hidden_dim
    return shared_encoder, private_encoder, active_models, input_dims, output_dim, ckpt


def load_raw_slide_features(
    slide_id: str,
    roots: Dict[str, Path],
    active_models: Sequence[str],
    feature_key: str,
    patch_ids_key: str = "patch_id",
    coords_key: str = "Coor",
    input_dims: Optional[Dict[str, int]] = None,
    selected_patch_index_map: Optional[Dict[str, List[int]]] = None,
    selected_patch_id_map: Optional[Dict[str, set]] = None,
    selected_patch_coord_map: Optional[Dict[str, set]] = None,
    patch_sample_ratio: float = 1.0,
    patch_sample_seed: int = 42,
) -> Dict[str, np.ndarray]:
    def resolve_parquet_path(root: Path, sid: str) -> Path:
        direct = root / f"{sid}{PARQUET_SUFFIX}"
        if direct.exists():
            return direct
        fallback = root / f"{sid}.parquet"
        if fallback.exists():
            return fallback
        matches = sorted(root.glob(f"{sid}*.parquet"))
        if len(matches) == 1:
            return matches[0]
        if len(matches) > 1:
            raise FileNotFoundError(
                f"Ambiguous parquet match for slide {sid} in {root}: {[str(m) for m in matches[:5]]}"
            )
        raise FileNotFoundError(
            f"Missing parquet file for slide {sid} in {root}. "
            f"Expected {direct.name} (or {sid}.parquet)"
        )

    def resolve_feature_columns(parquet_path: Path, model_key: str) -> List[str]:
        expected_dim = None
        if input_dims is not None and model_key in input_dims:
            expected_dim = int(input_dims[model_key])
        if expected_dim is not None:
            return [str(i) for i in range(expected_dim)]

        schema_names = list(pq.read_schema(parquet_path).names)
        numeric_cols = sorted([name for name in schema_names if name.isdigit()], key=lambda x: int(x))
        if numeric_cols:
            return numeric_cols
        if feature_key in schema_names:
            return [feature_key]
        raise KeyError(
            f"No usable feature columns in {parquet_path}. "
            f"Expected numeric columns or '{feature_key}'."
        )

    def read_optional_column(parquet_path: Path, column_name: str):
        try:
            table = pq.read_table(parquet_path, columns=[column_name])
        except Exception as exc:
            text = str(exc).lower()
            missing_tokens = (
                "no match for field",
                "field named",
                "not found",
                "missing column",
            )
            if any(tok in text for tok in missing_tokens):
                return None
            raise
        return table.column(column_name).to_pylist()

    def parse_coord(value) -> Optional[Tuple[int, int]]:
        if value is None:
            return None
        if isinstance(value, (list, tuple, np.ndarray)) and len(value) >= 2:
            try:
                return int(float(value[0])), int(float(value[1]))
            except (TypeError, ValueError):
                return None
        text = str(value).strip()
        if text == "":
            return None
        nums = re.findall(r"-?\d+(?:\.\d+)?", text)
        if len(nums) < 2:
            return None
        try:
            return int(float(nums[0])), int(float(nums[1]))
        except ValueError:
            return None

    def read_feature_array(parquet_path: Path, feature_cols: List[str]) -> np.ndarray:
        table = pq.read_table(parquet_path, columns=feature_cols)
        if len(feature_cols) == 1 and feature_cols[0] == feature_key:
            values = table.column(feature_key).to_pylist()
            arr = np.asarray(values, dtype=np.float32)
            if arr.ndim != 2:
                raise ValueError(
                    f"Expected 2D feature column '{feature_key}' in {parquet_path}, got shape={arr.shape}"
                )
            return arr

        try:
            arr = table.to_pandas().to_numpy(dtype=np.float32, copy=False)
        except ImportError as exc:
            raise ImportError("pandas is required to convert parquet features to numpy.") from exc
        if arr.ndim != 2:
            raise ValueError(f"Expected 2D features in {parquet_path}, got shape={arr.shape}")
        return arr

    arrays: Dict[str, np.ndarray] = {}
    patch_ids_by_model: Dict[str, np.ndarray] = {}
    coords_by_model: Dict[str, np.ndarray] = {}
    parquet_paths: Dict[str, Path] = {}
    counts: List[int] = []

    need_patch_id = bool(selected_patch_id_map and slide_id in selected_patch_id_map)
    need_coord = bool(selected_patch_coord_map and slide_id in selected_patch_coord_map)

    for model_key in active_models:
        parquet_path = resolve_parquet_path(roots[model_key], slide_id)
        parquet_paths[model_key] = parquet_path

        feature_cols = resolve_feature_columns(parquet_path, model_key)
        arr = read_feature_array(parquet_path, feature_cols)
        arrays[model_key] = arr
        counts.append(arr.shape[0])

        if need_patch_id:
            patch_ids = read_optional_column(parquet_path, patch_ids_key)
            if patch_ids is not None:
                patch_ids_by_model[model_key] = np.asarray([str(x) for x in patch_ids], dtype=object)

        if need_coord:
            raw_coords = read_optional_column(parquet_path, coords_key)
            if raw_coords is not None:
                parsed = [parse_coord(v) for v in raw_coords]
                coords = np.zeros((len(parsed), 2), dtype=np.int64)
                coords[:, :] = np.iinfo(np.int64).min
                for i, xy in enumerate(parsed):
                    if xy is not None:
                        coords[i, 0] = xy[0]
                        coords[i, 1] = xy[1]
                coords_by_model[model_key] = coords

    usable_count = min(counts)
    if usable_count < 1:
        raise ValueError(f"No usable patches for slide {slide_id}")

    trimmed = {k: v[:usable_count] for k, v in arrays.items()}

    selected_idx: Optional[np.ndarray] = None
    if selected_patch_index_map and slide_id in selected_patch_index_map:
        raw_idx = np.asarray(selected_patch_index_map[slide_id], dtype=np.int64)
        if raw_idx.size > 0:
            raw_idx = raw_idx[(raw_idx >= 0) & (raw_idx < usable_count)]
            if raw_idx.size > 0:
                selected_idx = np.unique(raw_idx)
    elif selected_patch_coord_map and slide_id in selected_patch_coord_map:
        wanted_coords = selected_patch_coord_map[slide_id]
        if wanted_coords:
            coords = None
            for model_key in active_models:
                candidate = coords_by_model.get(model_key)
                if candidate is not None:
                    coords = candidate
                    break
            if coords is None:
                searched_paths = [str(parquet_paths[m]) for m in active_models if m in parquet_paths]
                raise KeyError(
                    f"selected coord filtering requested for slide {slide_id}, "
                    f"but parquet column '{coords_key}' was not found in any active model file. "
                    f"searched={searched_paths}"
                )
            coords = coords[:usable_count]
            if coords.ndim != 2 or coords.shape[1] < 2:
                raise ValueError(
                    f"Expected coords array with shape [N,>=2] for slide {slide_id}, got {coords.shape}"
                )
            idx = []
            for i, xy in enumerate(coords):
                if (
                    int(xy[0]) != np.iinfo(np.int64).min
                    and int(xy[1]) != np.iinfo(np.int64).min
                    and (int(xy[0]), int(xy[1])) in wanted_coords
                ):
                    idx.append(i)
            if idx:
                selected_idx = np.asarray(idx, dtype=np.int64)
    elif selected_patch_id_map and slide_id in selected_patch_id_map:
        wanted_ids = selected_patch_id_map[slide_id]
        if wanted_ids:
            patch_ids = None
            for model_key in active_models:
                candidate = patch_ids_by_model.get(model_key)
                if candidate is not None:
                    patch_ids = candidate
                    break
            if patch_ids is None:
                searched_paths = [str(parquet_paths[m]) for m in active_models if m in parquet_paths]
                raise KeyError(
                    f"selected patch-id filtering requested for slide {slide_id}, "
                    f"but parquet column '{patch_ids_key}' was not found in any active model file. "
                    f"searched={searched_paths}"
                )
            patch_ids = patch_ids[:usable_count]
            normalized = np.asarray([str(x) for x in patch_ids], dtype=object)
            idx = [i for i, pid in enumerate(normalized) if pid in wanted_ids]
            if idx:
                selected_idx = np.asarray(idx, dtype=np.int64)

    if selected_idx is not None:
        if selected_idx.size < 1:
            raise ValueError(f"No selected patches remained for slide {slide_id}")
        filtered = {k: v[selected_idx] for k, v in trimmed.items()}
    else:
        filtered = trimmed

    if patch_sample_ratio <= 0.0 or patch_sample_ratio > 1.0:
        raise ValueError(f"patch_sample_ratio must be in (0, 1], got {patch_sample_ratio}")
    if patch_sample_ratio < 1.0:
        count = filtered[active_models[0]].shape[0]
        target = max(1, int(math.ceil(count * float(patch_sample_ratio))))
        if target < count:
            rng = np.random.default_rng(stable_slide_seed(slide_id, patch_sample_seed))
            idx = np.sort(rng.choice(count, size=target, replace=False))
            filtered = {k: v[idx] for k, v in filtered.items()}

    return filtered


def load_selected_patch_filters(
    csv_path: str,
) -> Tuple[Dict[str, List[int]], Dict[str, set]]:
    if not csv_path:
        return {}, {}
    path = Path(csv_path).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"selected_patch_ids_csv not found: {path}")

    index_map: Dict[str, List[int]] = defaultdict(list)
    id_map: Dict[str, set] = defaultdict(set)
    with path.open("r", encoding="utf-8", newline="") as fp:
        reader = csv.DictReader(fp)
        cols = set(reader.fieldnames or [])
        if "slide_id" not in cols:
            raise ValueError(f"{path} must contain 'slide_id' column.")
        has_index = "patch_index" in cols
        has_id = "patch_id" in cols
        if not has_index and not has_id:
            raise ValueError(f"{path} must contain 'patch_index' or 'patch_id' column.")

        for row in reader:
            slide_id = str(row.get("slide_id", "")).strip()
            if not slide_id:
                continue
            if has_index:
                value = str(row.get("patch_index", "")).strip()
                if value != "":
                    try:
                        index_map[slide_id].append(int(value))
                    except ValueError:
                        pass
            if has_id:
                value = str(row.get("patch_id", "")).strip()
                if value != "":
                    id_map[slide_id].add(value)

    return dict(index_map), dict(id_map)


def load_selected_coord_filters(csv_path: str) -> Dict[str, set]:
    if not csv_path:
        return {}
    path = Path(csv_path).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"selected_patch_coords_csv not found: {path}")

    coord_map: Dict[str, set] = defaultdict(set)
    with path.open("r", encoding="utf-8", newline="") as fp:
        reader = csv.DictReader(fp)
        cols = set(reader.fieldnames or [])
        if "slide_id" not in cols:
            raise ValueError(f"{path} must contain 'slide_id' column.")

        x_col = next((c for c in ("x", "coord_x", "coords_x") if c in cols), None)
        y_col = next((c for c in ("y", "coord_y", "coords_y") if c in cols), None)
        if x_col is None or y_col is None:
            raise ValueError(
                f"{path} must contain x/y columns (x,y) or (coord_x,coord_y) or (coords_x,coords_y)."
            )

        for row in reader:
            slide_id = str(row.get("slide_id", "")).strip()
            if not slide_id:
                continue
            x_text = str(row.get(x_col, "")).strip()
            y_text = str(row.get(y_col, "")).strip()
            if x_text == "" or y_text == "":
                continue
            try:
                x = int(float(x_text))
                y = int(float(y_text))
            except ValueError:
                continue
            coord_map[slide_id].add((x, y))

    return dict(coord_map)


@torch.no_grad()
def encode_fused_slide(
    raw_arrays: Dict[str, np.ndarray],
    encoder: MultiEncoder,
    active_models: Sequence[str],
    fusion: str,
    device: torch.device,
    encode_batch_size: int,
    use_amp: bool,
) -> torch.Tensor:
    n = raw_arrays[active_models[0]].shape[0]
    chunks: List[torch.Tensor] = []

    for start in range(0, n, encode_batch_size):
        end = min(start + encode_batch_size, n)
        inputs = {
            k: torch.from_numpy(raw_arrays[k][start:end]).to(device, non_blocking=True)
            for k in active_models
        }

        with torch.autocast(device_type=device.type, enabled=(use_amp and device.type == "cuda")):
            encoded = encoder(inputs)

        if fusion == "mean":
            fused = torch.stack([encoded[k] for k in active_models], dim=0).mean(dim=0)
        elif fusion == "concat":
            fused = torch.cat([encoded[k] for k in active_models], dim=1)
        else:
            raise ValueError(f"Unsupported fusion: {fusion}")

        chunks.append(fused.detach().cpu().float())

    return torch.cat(chunks, dim=0)


def read_fold_split(csv_path: Path) -> Dict[str, List[Dict[str, object]]]:
    if not csv_path.exists():
        raise FileNotFoundError(f"Fold CSV not found: {csv_path}")

    split_rows = {"train": [], "val": [], "test": []}
    seen = {"train": set(), "val": set(), "test": set()}
    with csv_path.open("r", encoding="utf-8") as fp:
        reader = csv.DictReader(fp)
        required = {"slide_id", "split", "label"}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{csv_path} missing columns: {sorted(missing)}")

        for row in reader:
            split = str(row["split"]).strip().lower()
            if split not in split_rows:
                continue
            slide_id = str(row["slide_id"]).strip()
            if not slide_id or slide_id in seen[split]:
                continue
            label = parse_binary_label(row["label"])
            if label is None:
                continue
            split_rows[split].append({"slide_id": slide_id, "label": int(label)})
            seen[split].add(slide_id)
    return split_rows


class EncodedBagDataset(Dataset):
    def __init__(self, rows: Sequence[Dict[str, object]], encoded_bags: Dict[str, torch.Tensor]):
        self.rows = list(rows)
        self.encoded_bags = encoded_bags

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx: int):
        row = self.rows[idx]
        sid = str(row["slide_id"])
        if sid not in self.encoded_bags:
            raise KeyError(f"Encoded bag missing for slide: {sid}")
        feats = self.encoded_bags[sid]
        label = float(row["label"])
        return feats, label, sid


class RawBagDataset(Dataset):
    def __init__(
        self,
        rows: Sequence[Dict[str, object]],
        roots: Dict[str, Path],
        active_models: Sequence[str],
        feature_key: str,
        patch_ids_key: str,
        coords_key: str,
        input_dims: Optional[Dict[str, int]],
        selected_patch_index_map: Optional[Dict[str, List[int]]],
        selected_patch_id_map: Optional[Dict[str, set]],
        selected_patch_coord_map: Optional[Dict[str, set]],
        patch_sample_ratio: float,
        patch_sample_seed: int,
    ):
        self.rows = list(rows)
        self.roots = roots
        self.active_models = list(active_models)
        self.feature_key = feature_key
        self.patch_ids_key = patch_ids_key
        self.coords_key = coords_key
        self.input_dims = input_dims
        self.selected_patch_index_map = selected_patch_index_map
        self.selected_patch_id_map = selected_patch_id_map
        self.selected_patch_coord_map = selected_patch_coord_map
        self.patch_sample_ratio = float(patch_sample_ratio)
        self.patch_sample_seed = int(patch_sample_seed)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx: int):
        row = self.rows[idx]
        sid = str(row["slide_id"])
        raw = load_raw_slide_features(
            slide_id=sid,
            roots=self.roots,
            active_models=self.active_models,
            feature_key=self.feature_key,
            patch_ids_key=self.patch_ids_key,
            coords_key=self.coords_key,
            input_dims=self.input_dims,
            selected_patch_index_map=self.selected_patch_index_map,
            selected_patch_id_map=self.selected_patch_id_map,
            selected_patch_coord_map=self.selected_patch_coord_map,
            patch_sample_ratio=self.patch_sample_ratio,
            patch_sample_seed=self.patch_sample_seed,
        )
        feats = {k: torch.from_numpy(raw[k]) for k in self.active_models}
        label = float(row["label"])
        return feats, label, sid


def collate_variable_patches(batch):
    feats_list, labels, slide_ids = zip(*batch)
    bsz = len(feats_list)
    dim = feats_list[0].shape[1]
    lengths = [x.shape[0] for x in feats_list]
    max_patches = max(lengths)

    x = torch.zeros((bsz, max_patches, dim), dtype=torch.float32)
    mask = torch.zeros((bsz, max_patches), dtype=torch.bool)
    for i, feat in enumerate(feats_list):
        n = feat.shape[0]
        x[i, :n] = feat
        mask[i, :n] = True

    y = torch.tensor(labels, dtype=torch.float32)
    return x, mask, y, list(slide_ids)


def collate_variable_patches_raw(batch):
    feats_list, labels, slide_ids = zip(*batch)
    model_keys = list(feats_list[0].keys())
    bsz = len(feats_list)
    lengths = [feats[model_keys[0]].shape[0] for feats in feats_list]
    max_patches = max(lengths)

    x: Dict[str, torch.Tensor] = {}
    for key in model_keys:
        dim = feats_list[0][key].shape[1]
        x[key] = torch.zeros((bsz, max_patches, dim), dtype=torch.float32)

    mask = torch.zeros((bsz, max_patches), dtype=torch.bool)
    for i, feats in enumerate(feats_list):
        n = feats[model_keys[0]].shape[0]
        for key in model_keys:
            x[key][i, :n] = feats[key]
        mask[i, :n] = True

    y = torch.tensor(labels, dtype=torch.float32)
    return x, mask, y, list(slide_ids)


class GatedAttentionPooling(nn.Module):
    def __init__(self, in_dim: int, attn_dim: int = 128, dropout: float = 0.0, temperature: float = 1.0):
        super().__init__()
        self.V = nn.Linear(in_dim, attn_dim)
        self.U = nn.Linear(in_dim, attn_dim)
        self.w = nn.Linear(attn_dim, 1, bias=False)
        self.ln = nn.LayerNorm(in_dim)
        self.dropout = nn.Dropout(dropout)
        self.temperature = temperature

    def forward(self, h: torch.Tensor, mask: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        h_norm = self.ln(h)
        v = torch.tanh(self.V(h_norm))
        u = torch.sigmoid(self.U(h_norm))
        logits = self.w(self.dropout(v * u)).squeeze(-1)

        if mask is not None:
            neg_fill = torch.finfo(logits.dtype).min
            logits = logits.masked_fill(~mask, neg_fill)

        attn = torch.softmax(logits / self.temperature, dim=1)
        if mask is not None:
            attn = attn * mask.float()
            attn = attn / attn.sum(dim=1, keepdim=True).clamp_min(1e-6)

        bag = torch.sum(attn.unsqueeze(-1) * h_norm, dim=1)
        return bag, attn


class ClassicalSelfAttentionPooling(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int = 128):
        super().__init__()
        self.query_proj = nn.Linear(in_dim, hidden_dim)
        self.key_proj = nn.Linear(in_dim, hidden_dim)
        self.value_proj = nn.Linear(in_dim, hidden_dim)
        self.scale = hidden_dim ** -0.5

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        q = self.query_proj(x)
        k = self.key_proj(x)
        v = self.value_proj(x)

        attn_logits = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        if mask is not None:
            key_mask = mask.unsqueeze(1)
            neg_fill = torch.finfo(attn_logits.dtype).min
            attn_logits = attn_logits.masked_fill(~key_mask, neg_fill)

        attn_weights = torch.softmax(attn_logits, dim=-1)
        context = torch.matmul(attn_weights, v)

        if mask is not None:
            context = context * mask.unsqueeze(-1)
            denom = mask.sum(dim=1, keepdim=True).clamp_min(1).float()
            bag = context.sum(dim=1) / denom
        else:
            bag = context.mean(dim=1)

        return bag, attn_weights


class SingleStreamMILNet(nn.Module):
    def __init__(
        self,
        input_dim: int,
        compress_dim: int = 64,
        mlp_hidden=0,
        dropout: float = 0.0,
        pooling: str = "gated",
        attn_hidden_dim: int = 128,
        attn_dropout: float = 0.0,
        attn_temperature: float = 1.0,
        self_attn_hidden_dim: int = 128,
    ):
        super().__init__()
        _ = compress_dim  # kept for backward CLI compatibility; not used.

        self.pooling = pooling.lower()
        if self.pooling == "gated":
            self.attn_pool = GatedAttentionPooling(
                in_dim=input_dim,
                attn_dim=attn_hidden_dim,
                dropout=attn_dropout,
                temperature=attn_temperature,
            )
            pool_out_dim = input_dim
        elif self.pooling == "mean":
            self.attn_pool = None
            pool_out_dim = input_dim
        elif self.pooling in {"self_attn", "self-attn", "self_attention"}:
            self.attn_pool = ClassicalSelfAttentionPooling(in_dim=input_dim, hidden_dim=self_attn_hidden_dim)
            pool_out_dim = self_attn_hidden_dim
        else:
            raise ValueError(f"Unsupported pooling '{pooling}'")

        if isinstance(mlp_hidden, str):
            hidden_list = [int(h) for h in mlp_hidden.split(",") if h.strip() and int(h) > 0]
        elif isinstance(mlp_hidden, (list, tuple)):
            hidden_list = [int(h) for h in mlp_hidden if int(h) > 0]
        else:
            hidden_list = [int(mlp_hidden)] if int(mlp_hidden) > 0 else []

        mlp_layers: List[nn.Module] = []
        in_dim = pool_out_dim
        for h in hidden_list:
            mlp_layers.extend([nn.Linear(in_dim, h), nn.ReLU()])
            if dropout > 0:
                mlp_layers.append(nn.Dropout(dropout))
            in_dim = h
        mlp_layers.append(nn.Linear(in_dim, 1))
        self.mlp = nn.Sequential(*mlp_layers)

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        h = x
        if self.pooling == "gated":
            pooled, _ = self.attn_pool(h, mask=mask)
        elif self.pooling == "mean":
            if mask is None:
                pooled = h.mean(dim=1)
            else:
                h = h * mask.unsqueeze(-1)
                pooled = h.sum(dim=1) / mask.sum(dim=1, keepdim=True).clamp_min(1).float()
        else:
            pooled, _ = self.attn_pool(h, mask=mask)

        logits = self.mlp(pooled).squeeze(-1)
        return logits


class TwoWayGatedMILNet(nn.Module):
    """
    Patch-wise gating over four components:
    - shared (mean of 3 shared branches)
    - private virchow2
    - private hoptimus1
    - private lunit_vits8
    Gate input modes:
    - raw: concatenated raw foundation features
    - mean_dev: shared mean + per-model deviations to shared
    """

    def __init__(
        self,
        shared_encoder: MultiEncoder,
        private_encoder: MultiEncoder,
        embedding_dim: int,
        raw_input_dims: Dict[str, int],
        active_models: Sequence[str],
        gate_hidden_dim: int,
        gate_dropout: float,
        gate_temperature: float,
        gate_input_mode: str,
        compress_dim: int,
        mlp_hidden,
        dropout: float,
        pooling: str,
        attn_hidden_dim: int,
        attn_dropout: float,
        attn_temperature: float,
        self_attn_hidden_dim: int,
    ):
        super().__init__()
        self.model_order = ["virchow2", "hoptimus1", "lunit_vits8"]
        missing = [m for m in self.model_order if m not in active_models]
        if missing:
            raise ValueError(
                "fusion=gated_mix4 requires active models to include "
                f"{self.model_order}, missing={missing}"
            )

        self.shared_encoder = shared_encoder
        self.private_encoder = private_encoder
        self.shared_encoder.eval()
        self.private_encoder.eval()
        for p in self.shared_encoder.parameters():
            p.requires_grad = False
        for p in self.private_encoder.parameters():
            p.requires_grad = False

        self.gate_temperature = float(gate_temperature)
        if self.gate_temperature <= 0:
            raise ValueError(f"gate_temperature must be > 0, got {self.gate_temperature}")

        self.gate_input_mode = str(gate_input_mode).strip().lower()
        if self.gate_input_mode not in {"raw", "mean_dev"}:
            raise ValueError(f"Unsupported gate_input_mode: {gate_input_mode}")

        if self.gate_input_mode == "raw":
            gate_in_dim = int(sum(raw_input_dims[m] for m in self.model_order))
            self.gate_common_norm = None
            self.gate_dev_norm = None
        else:
            # [shared_mean(D), dev_v(D), dev_h(D), dev_l(D), ||dev_v||, ||dev_h||, ||dev_l||]
            gate_in_dim = int((4 * embedding_dim) + 3)
            self.gate_common_norm = nn.LayerNorm(embedding_dim)
            self.gate_dev_norm = nn.LayerNorm(embedding_dim)

        self.gate_mlp = nn.Sequential(
            nn.Linear(gate_in_dim, gate_hidden_dim),
            nn.GELU(),
            nn.Dropout(gate_dropout),
            nn.Linear(gate_hidden_dim, 4),
        )

        self.mil = SingleStreamMILNet(
            input_dim=embedding_dim,
            compress_dim=compress_dim,
            mlp_hidden=mlp_hidden,
            dropout=dropout,
            pooling=pooling,
            attn_hidden_dim=attn_hidden_dim,
            attn_dropout=attn_dropout,
            attn_temperature=attn_temperature,
            self_attn_hidden_dim=self_attn_hidden_dim,
        )

    def forward(
        self,
        x: Dict[str, torch.Tensor],
        mask: Optional[torch.Tensor] = None,
        return_gate: bool = False,
    ):
        batch_size, max_patches = x[self.model_order[0]].shape[:2]
        flat_n = batch_size * max_patches

        flat_inputs = {k: x[k].reshape(flat_n, x[k].shape[-1]) for k in self.model_order}
        with torch.no_grad():
            shared_flat = self.shared_encoder(flat_inputs)
            private_flat = self.private_encoder(flat_inputs)

        shared_vec = torch.stack([shared_flat[m] for m in self.model_order], dim=0).mean(dim=0)
        private_v = private_flat["virchow2"]
        private_h = private_flat["hoptimus1"]
        private_l = private_flat["lunit_vits8"]

        if self.gate_input_mode == "raw":
            gate_in = torch.cat([flat_inputs[m] for m in self.model_order], dim=1)
        else:
            dev_v = private_v - shared_vec
            dev_h = private_h - shared_vec
            dev_l = private_l - shared_vec

            shared_for_gate = self.gate_common_norm(shared_vec)
            dev_v_for_gate = self.gate_dev_norm(dev_v)
            dev_h_for_gate = self.gate_dev_norm(dev_h)
            dev_l_for_gate = self.gate_dev_norm(dev_l)

            dev_v_norm = torch.norm(dev_v, p=2, dim=1, keepdim=True)
            dev_h_norm = torch.norm(dev_h, p=2, dim=1, keepdim=True)
            dev_l_norm = torch.norm(dev_l, p=2, dim=1, keepdim=True)

            gate_in = torch.cat(
                [
                    shared_for_gate,
                    dev_v_for_gate,
                    dev_h_for_gate,
                    dev_l_for_gate,
                    dev_v_norm,
                    dev_h_norm,
                    dev_l_norm,
                ],
                dim=1,
            )

        gate_logits = self.gate_mlp(gate_in)
        gate_weights = torch.softmax(gate_logits / self.gate_temperature, dim=1)

        fused_flat = (
            gate_weights[:, 0:1] * shared_vec
            + gate_weights[:, 1:2] * private_v
            + gate_weights[:, 2:3] * private_h
            + gate_weights[:, 3:4] * private_l
        )
        fused = fused_flat.view(batch_size, max_patches, -1)
        gate_weights = gate_weights.view(batch_size, max_patches, 4)

        if mask is not None:
            valid = mask.unsqueeze(-1).float()
            fused = fused * valid
            gate_weights = gate_weights * valid

        logits = self.mil(fused, mask=mask)
        if return_gate:
            return logits, gate_weights
        return logits


def build_dataloader(
    rows: Sequence[Dict[str, object]],
    encoded_bags: Dict[str, torch.Tensor],
    batch_size: int,
    num_workers: int,
    shuffle: bool,
    pin_memory: bool,
) -> DataLoader:
    ds = EncodedBagDataset(rows=rows, encoded_bags=encoded_bags)
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        collate_fn=collate_variable_patches,
        persistent_workers=(num_workers > 0),
    )


def build_raw_dataloader(
    rows: Sequence[Dict[str, object]],
    roots: Dict[str, Path],
    active_models: Sequence[str],
    feature_key: str,
    patch_ids_key: str,
    coords_key: str,
    input_dims: Optional[Dict[str, int]],
    selected_patch_index_map: Optional[Dict[str, List[int]]],
    selected_patch_id_map: Optional[Dict[str, set]],
    selected_patch_coord_map: Optional[Dict[str, set]],
    patch_sample_ratio: float,
    patch_sample_seed: int,
    batch_size: int,
    num_workers: int,
    shuffle: bool,
    pin_memory: bool,
) -> DataLoader:
    ds = RawBagDataset(
        rows=rows,
        roots=roots,
        active_models=active_models,
        feature_key=feature_key,
        patch_ids_key=patch_ids_key,
        coords_key=coords_key,
        input_dims=input_dims,
        selected_patch_index_map=selected_patch_index_map,
        selected_patch_id_map=selected_patch_id_map,
        selected_patch_coord_map=selected_patch_coord_map,
        patch_sample_ratio=patch_sample_ratio,
        patch_sample_seed=patch_sample_seed,
    )
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        collate_fn=collate_variable_patches_raw,
        persistent_workers=(num_workers > 0),
    )


def run_train_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: optim.Optimizer,
    device: torch.device,
    scaler: Optional[torch.amp.GradScaler],
    amp: bool,
    grad_accum_steps: int,
    gate_balance_coeff: float,
    gate_entropy_coeff: float,
    progress: bool,
    progress_desc: str,
) -> float:
    model.train()
    optimizer.zero_grad(set_to_none=True)
    total_loss = 0.0
    total = 0

    iterator = loader
    pbar = None
    if progress and tqdm is not None:
        pbar = tqdm(loader, total=len(loader), desc=progress_desc, leave=False, dynamic_ncols=True)
        iterator = pbar

    for step, (x, mask, y, _) in enumerate(iterator, start=1):
        if isinstance(x, dict):
            x = {k: v.to(device, non_blocking=True) for k, v in x.items()}
        else:
            x = x.to(device, non_blocking=True)
        mask = mask.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        with torch.autocast(device_type=device.type, enabled=amp):
            if isinstance(model, TwoWayGatedMILNet):
                outputs = model(x, mask, return_gate=True)
            else:
                outputs = model(x, mask)
            logits = outputs[0] if isinstance(outputs, tuple) else outputs
            gate_weights = outputs[1] if isinstance(outputs, tuple) and len(outputs) > 1 else None
            loss = criterion(logits, y)
            if gate_weights is not None and (gate_balance_coeff > 0 or gate_entropy_coeff > 0):
                valid = mask.unsqueeze(-1).float()
                patch_count = valid.sum().clamp_min(1.0)
                gate_usage = (gate_weights * valid).sum(dim=(0, 1)) / patch_count
                uniform = torch.full_like(gate_usage, 1.0 / float(gate_usage.shape[0]))
                balance_loss = torch.sum((gate_usage - uniform).pow(2))

                ent = -(gate_weights.clamp_min(1e-8) * gate_weights.clamp_min(1e-8).log()).sum(dim=-1)
                ent_mean = (ent * mask.float()).sum() / mask.float().sum().clamp_min(1.0)
                entropy_loss = math.log(float(gate_weights.shape[-1])) - ent_mean

                loss = loss + (gate_balance_coeff * balance_loss) + (gate_entropy_coeff * entropy_loss)
            scaled_loss = loss / grad_accum_steps

        if scaler is not None:
            scaler.scale(scaled_loss).backward()
        else:
            scaled_loss.backward()

        if step % grad_accum_steps == 0:
            if scaler is not None:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()
            optimizer.zero_grad(set_to_none=True)

        total_loss += loss.item() * y.size(0)
        total += y.size(0)
        if pbar is not None:
            pbar.set_postfix(loss=f"{(total_loss / max(total, 1)):.4f}")

    if len(loader) % grad_accum_steps != 0:
        if scaler is not None:
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()
        optimizer.zero_grad(set_to_none=True)

    if pbar is not None:
        pbar.close()

    return total_loss / max(total, 1)


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    pos_weight: Optional[torch.Tensor],
    amp: bool,
) -> Tuple[Dict[str, float], List[Dict[str, object]]]:
    model.eval()
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    wants_gate = isinstance(model, TwoWayGatedMILNet)

    all_labels = []
    all_probs = []
    all_gate_means: List[np.ndarray] = []
    total_loss = 0.0
    total = 0
    preds_rows: List[Dict[str, object]] = []

    for x, mask, y, slide_ids in loader:
        if isinstance(x, dict):
            x = {k: v.to(device, non_blocking=True) for k, v in x.items()}
        else:
            x = x.to(device, non_blocking=True)
        mask = mask.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        with torch.autocast(device_type=device.type, enabled=amp):
            if wants_gate:
                logits, gate_weights = model(x, mask, return_gate=True)
            else:
                outputs = model(x, mask)
                logits = outputs[0] if isinstance(outputs, tuple) else outputs
                gate_weights = None
            loss = criterion(logits, y)
            probs = torch.sigmoid(logits)

        probs_cpu = probs.detach().cpu().numpy()
        y_cpu = y.detach().cpu().numpy()
        gate_np = None
        if gate_weights is not None:
            valid = mask.unsqueeze(-1).float()
            gate_mean = (gate_weights * valid).sum(dim=1)
            denom = valid.sum(dim=1).clamp_min(1e-6)
            gate_mean = gate_mean / denom
            gate_np = gate_mean.detach().cpu().numpy()
            all_gate_means.append(gate_np)

        for idx, (sid, yy, pp) in enumerate(zip(slide_ids, y_cpu, probs_cpu)):
            row = {
                "slide_id": sid,
                "label": int(yy),
                "prob": float(pp),
                "pred": int(pp >= 0.5),
            }
            if gate_np is not None:
                row.update(
                    {
                        "gate_w_shared": float(gate_np[idx, 0]),
                        "gate_w_virchow2": float(gate_np[idx, 1]),
                        "gate_w_hoptimus1": float(gate_np[idx, 2]),
                        "gate_w_lunit_vits8": float(gate_np[idx, 3]),
                    }
                )
            preds_rows.append(row)

        all_labels.append(y.detach().cpu())
        all_probs.append(probs.detach().cpu())
        total_loss += loss.item() * y.size(0)
        total += y.size(0)

    labels_np = torch.cat(all_labels).numpy() if all_labels else np.array([])
    probs_np = torch.cat(all_probs).numpy() if all_probs else np.array([])
    preds_np = (probs_np >= 0.5).astype(np.int64) if len(probs_np) else np.array([])

    metrics = {
        "loss": total_loss / max(total, 1),
        "accuracy": accuracy_score(labels_np, preds_np) if total else np.nan,
        "precision": precision_score(labels_np, preds_np, zero_division=0) if total else np.nan,
        "recall": recall_score(labels_np, preds_np, zero_division=0) if total else np.nan,
        "f1": f1_score(labels_np, preds_np, zero_division=0) if total else np.nan,
        "auroc": np.nan,
        "auprc": np.nan,
    }
    try:
        metrics["auroc"] = roc_auc_score(labels_np, probs_np)
    except Exception:
        pass
    try:
        metrics["auprc"] = average_precision_score(labels_np, probs_np)
    except Exception:
        pass
    if all_gate_means:
        gate_mat = np.concatenate(all_gate_means, axis=0)
        metrics["gate_w_shared_mean"] = float(np.mean(gate_mat[:, 0]))
        metrics["gate_w_virchow2_mean"] = float(np.mean(gate_mat[:, 1]))
        metrics["gate_w_hoptimus1_mean"] = float(np.mean(gate_mat[:, 2]))
        metrics["gate_w_lunit_vits8_mean"] = float(np.mean(gate_mat[:, 3]))
    return metrics, preds_rows


def aggregate_metrics(metrics_list: List[Dict[str, float]], keys: Sequence[str]) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for k in keys:
        vals = [float(m[k]) for m in metrics_list if m.get(k) == m.get(k)]
        out[f"{k}_mean"] = float(np.mean(vals)) if vals else np.nan
        out[f"{k}_std"] = float(np.std(vals)) if vals else np.nan
    return out


def save_csv(path: Path, rows: List[Dict[str, object]], fieldnames: Optional[List[str]] = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    if fieldnames is None:
        fieldnames = list(rows[0].keys())
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def run_fold(
    args: argparse.Namespace,
    fold: int,
    split_rows: Dict[str, List[Dict[str, object]]],
    encoded_bags: Dict[str, torch.Tensor],
    mil_input_dim: int,
    device: torch.device,
    out_dirs: Dict[str, Path],
    run_name: str,
    logger: logging.Logger,
    encoder_ckpt_meta: Dict,
    active_models: Sequence[str],
    roots: Dict[str, Path],
    shared_encoder: Optional[MultiEncoder] = None,
    private_encoder: Optional[MultiEncoder] = None,
    raw_input_dims: Optional[Dict[str, int]] = None,
    selected_patch_index_map: Optional[Dict[str, List[int]]] = None,
    selected_patch_id_map: Optional[Dict[str, set]] = None,
    selected_patch_coord_map: Optional[Dict[str, set]] = None,
):
    train_rows = split_rows["train"]
    val_rows = split_rows["val"]
    test_rows = split_rows["test"]

    if not train_rows:
        raise RuntimeError(f"Fold {fold}: empty train rows.")
    if not val_rows:
        raise RuntimeError(f"Fold {fold}: empty val rows.")
    if not test_rows:
        raise RuntimeError(f"Fold {fold}: empty test rows.")

    pin_memory = device.type == "cuda"
    if args.fusion == "gated_mix4":
        if shared_encoder is None or private_encoder is None or raw_input_dims is None:
            raise ValueError(
                "fusion=gated_mix4 requires shared/private encoders and raw_input_dims."
            )
        train_loader = build_raw_dataloader(
            rows=train_rows,
            roots=roots,
            active_models=active_models,
            feature_key=args.feature_key,
            patch_ids_key=args.patch_ids_key,
            coords_key=args.coords_key,
            input_dims=raw_input_dims,
            selected_patch_index_map=selected_patch_index_map,
            selected_patch_id_map=selected_patch_id_map,
            selected_patch_coord_map=selected_patch_coord_map,
            patch_sample_ratio=args.patch_sample_ratio,
            patch_sample_seed=args.seed,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            shuffle=True,
            pin_memory=pin_memory,
        )
        val_loader = build_raw_dataloader(
            rows=val_rows,
            roots=roots,
            active_models=active_models,
            feature_key=args.feature_key,
            patch_ids_key=args.patch_ids_key,
            coords_key=args.coords_key,
            input_dims=raw_input_dims,
            selected_patch_index_map=selected_patch_index_map,
            selected_patch_id_map=selected_patch_id_map,
            selected_patch_coord_map=selected_patch_coord_map,
            patch_sample_ratio=args.patch_sample_ratio,
            patch_sample_seed=args.seed,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            shuffle=False,
            pin_memory=pin_memory,
        )
        test_loader = build_raw_dataloader(
            rows=test_rows,
            roots=roots,
            active_models=active_models,
            feature_key=args.feature_key,
            patch_ids_key=args.patch_ids_key,
            coords_key=args.coords_key,
            input_dims=raw_input_dims,
            selected_patch_index_map=selected_patch_index_map,
            selected_patch_id_map=selected_patch_id_map,
            selected_patch_coord_map=selected_patch_coord_map,
            patch_sample_ratio=args.patch_sample_ratio,
            patch_sample_seed=args.seed,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            shuffle=False,
            pin_memory=pin_memory,
        )
        model = TwoWayGatedMILNet(
            shared_encoder=shared_encoder,
            private_encoder=private_encoder,
            embedding_dim=mil_input_dim,
            raw_input_dims=raw_input_dims,
            active_models=active_models,
            gate_hidden_dim=args.gate_hidden_dim,
            gate_dropout=args.gate_dropout,
            gate_temperature=args.gate_temperature,
            gate_input_mode=args.gate_input_mode,
            compress_dim=args.compress_dim,
            mlp_hidden=args.mlp_hidden_dim,
            dropout=args.dropout,
            pooling=args.pooling,
            attn_hidden_dim=args.attn_hidden_dim,
            attn_dropout=args.attn_dropout,
            attn_temperature=args.attn_temperature,
            self_attn_hidden_dim=args.self_attn_dim,
        ).to(device)
    else:
        train_loader = build_dataloader(
            rows=train_rows,
            encoded_bags=encoded_bags,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            shuffle=True,
            pin_memory=pin_memory,
        )
        val_loader = build_dataloader(
            rows=val_rows,
            encoded_bags=encoded_bags,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            shuffle=False,
            pin_memory=pin_memory,
        )
        test_loader = build_dataloader(
            rows=test_rows,
            encoded_bags=encoded_bags,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            shuffle=False,
            pin_memory=pin_memory,
        )
        model = SingleStreamMILNet(
            input_dim=mil_input_dim,
            compress_dim=args.compress_dim,
            mlp_hidden=args.mlp_hidden_dim,
            dropout=args.dropout,
            pooling=args.pooling,
            attn_hidden_dim=args.attn_hidden_dim,
            attn_dropout=args.attn_dropout,
            attn_temperature=args.attn_temperature,
            self_attn_hidden_dim=args.self_attn_dim,
        ).to(device)

    pos = sum(int(r["label"]) for r in train_rows)
    neg = len(train_rows) - pos
    pos_weight = (neg / pos) if pos > 0 else 1.0
    pos_weight_tensor = torch.tensor([pos_weight], dtype=torch.float32, device=device)

    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight_tensor)
    scaler = (
        torch.amp.GradScaler("cuda", enabled=(args.amp and device.type == "cuda"))
        if hasattr(torch, "amp")
        else None
    )

    logger.info("")
    logger.info("Fold %d | train/val/test=%d/%d/%d", fold, len(train_rows), len(val_rows), len(test_rows))
    logger.info("Class balance(train): neg=%d pos=%d | pos_weight=%.4f", neg, pos, pos_weight)
    logger.info("Note: compress_dim argument is ignored (using encoder output directly).")
    logger.info("Epoch | TrainLoss | ValLoss | ValAcc | ValAUC")
    logger.info("---------------------------------------------")

    best_val_loss = math.inf
    best_state = None
    best_epoch = 0
    no_improve = 0

    for epoch in range(1, args.epochs + 1):
        train_loss = run_train_epoch(
            model=model,
            loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
            scaler=scaler,
            amp=(args.amp and device.type == "cuda"),
            grad_accum_steps=args.grad_accum_steps,
            gate_balance_coeff=args.gate_balance_coeff,
            gate_entropy_coeff=args.gate_entropy_coeff,
            progress=(args.progress and tqdm is not None),
            progress_desc=f"Fold {fold} Epoch {epoch}",
        )
        val_metrics, _ = evaluate(
            model=model,
            loader=val_loader,
            device=device,
            pos_weight=pos_weight_tensor,
            amp=(args.amp and device.type == "cuda"),
        )
        logger.info(
            "%4d | %9.4f | %7.4f | %.4f | %.4f",
            epoch,
            train_loss,
            val_metrics["loss"],
            val_metrics["accuracy"],
            val_metrics["auroc"],
        )

        if val_metrics["loss"] < best_val_loss:
            best_val_loss = float(val_metrics["loss"])
            best_state = deepcopy(model.state_dict())
            best_epoch = epoch
            no_improve = 0
        else:
            no_improve += 1

        if no_improve >= args.patience:
            logger.info("Early stopping at epoch %d (best val_loss=%.4f)", epoch, best_val_loss)
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    test_metrics, test_preds = evaluate(
        model=model,
        loader=test_loader,
        device=device,
        pos_weight=pos_weight_tensor,
        amp=(args.amp and device.type == "cuda"),
    )
    logger.info(
        "Test metrics: loss=%.4f acc=%.4f auroc=%.4f auprc=%.4f f1=%.4f",
        test_metrics["loss"],
        test_metrics["accuracy"],
        test_metrics["auroc"],
        test_metrics["auprc"],
        test_metrics["f1"],
    )
    if args.fusion == "gated_mix4" and "gate_w_shared_mean" in test_metrics:
        logger.info(
            "Test gate means: shared=%.4f virchow2=%.4f hoptimus1=%.4f lunit_vits8=%.4f",
            test_metrics["gate_w_shared_mean"],
            test_metrics["gate_w_virchow2_mean"],
            test_metrics["gate_w_hoptimus1_mean"],
            test_metrics["gate_w_lunit_vits8_mean"],
        )

    model_path = out_dirs["models"] / f"{run_name}_fold{fold}.pt"
    save_payload = {
        "state_dict": model.state_dict(),
        "fold": fold,
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "mil_input_dim": mil_input_dim,
        "compress_dim": args.compress_dim,
        "mlp_hidden_dim": args.mlp_hidden_dim,
        "dropout": args.dropout,
        "pooling": args.pooling,
        "attn_hidden_dim": args.attn_hidden_dim,
        "attn_dropout": args.attn_dropout,
        "attn_temperature": args.attn_temperature,
        "self_attn_dim": args.self_attn_dim,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "encoder_checkpoint": args.encoder_checkpoint,
        "encoder_meta": encoder_ckpt_meta,
        "active_models": list(active_models),
        "fusion": args.fusion,
        "timestamp": datetime.now().strftime("%Y%m%d-%H%M%S"),
    }
    if args.fusion == "gated_mix4":
        save_payload["gate_hidden_dim"] = args.gate_hidden_dim
        save_payload["gate_dropout"] = args.gate_dropout
        save_payload["gate_temperature"] = args.gate_temperature
        save_payload["gate_balance_coeff"] = args.gate_balance_coeff
        save_payload["gate_entropy_coeff"] = args.gate_entropy_coeff
        save_payload["gate_input_mode"] = args.gate_input_mode
    torch.save(save_payload, model_path)
    logger.info("Saved MIL model: %s", model_path)

    pred_path = out_dirs["predictions"] / f"{run_name}_fold{fold}_test_predictions.csv"
    pred_fields = ["slide_id", "label", "prob", "pred"]
    if args.fusion == "gated_mix4":
        pred_fields.extend(
            [
                "gate_w_shared",
                "gate_w_virchow2",
                "gate_w_hoptimus1",
                "gate_w_lunit_vits8",
            ]
        )
    save_csv(pred_path, test_preds, fieldnames=pred_fields)
    logger.info("Saved test predictions: %s", pred_path)

    return model_path, pred_path, test_metrics


def main() -> None:
    if pq is None:
        raise ImportError("pyarrow is required. Please install it (e.g., pip install pyarrow).")

    args = parse_args()
    if args.gate_temperature <= 0:
        raise ValueError("--gate_temperature must be > 0.")
    if args.gate_balance_coeff < 0:
        raise ValueError("--gate_balance_coeff must be >= 0.")
    if args.gate_entropy_coeff < 0:
        raise ValueError("--gate_entropy_coeff must be >= 0.")
    if args.gate_input_mode not in {"raw", "mean_dev"}:
        raise ValueError("--gate_input_mode must be one of {raw, mean_dev}.")
    set_seed(args.seed)
    device = resolve_device(args.device)

    out_dirs = make_dirs(Path(args.output_root))
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    enc_stem = Path(args.encoder_checkpoint).stem

    roots = {
        "virchow2": Path(args.virchow2_root),
        "lunit_vits8": Path(args.lunit_vits8_root),
        "hoptimus1": Path(args.hoptimus1_root),
    }

    log_path = out_dirs["logs"] / f"classical_internal_{timestamp}.log"
    logger = get_logger(log_path)
    logger.info("Starting classical internal training + inference")
    logger.info("device=%s", device)
    logger.info("encoder_checkpoint=%s", args.encoder_checkpoint)
    if args.selected_patch_ids_csv and args.selected_patch_coords_csv:
        raise ValueError("Use only one of --selected_patch_ids_csv or --selected_patch_coords_csv.")
    if args.patch_sample_ratio <= 0.0 or args.patch_sample_ratio > 1.0:
        raise ValueError("--patch_sample_ratio must be in (0, 1].")
    selected_patch_index_map, selected_patch_id_map = load_selected_patch_filters(args.selected_patch_ids_csv)
    selected_patch_coord_map = load_selected_coord_filters(args.selected_patch_coords_csv)
    if args.selected_patch_ids_csv:
        logger.info(
            "Selected-patch filter enabled: %s | slides(index)=%d | slides(id)=%d | patch_ids_col=%s",
            str(Path(args.selected_patch_ids_csv).expanduser().resolve()),
            len(selected_patch_index_map),
            len(selected_patch_id_map),
            args.patch_ids_key,
        )
    if args.selected_patch_coords_csv:
        logger.info(
            "Selected-coord filter enabled: %s | slides(coords)=%d | coords_col=%s",
            str(Path(args.selected_patch_coords_csv).expanduser().resolve()),
            len(selected_patch_coord_map),
            args.coords_key,
        )
    if args.patch_sample_ratio < 1.0:
        logger.info(
            "Patch subsampling enabled: ratio=%.4f (deterministic per slide with seed=%d)",
            args.patch_sample_ratio,
            args.seed,
        )

    encoder: Optional[MultiEncoder] = None
    shared_encoder: Optional[MultiEncoder] = None
    private_encoder: Optional[MultiEncoder] = None
    raw_input_dims: Optional[Dict[str, int]] = None
    if args.fusion == "gated_mix4":
        shared_encoder, private_encoder, active_models, encoder_input_dims, encoder_out_dim, encoder_ckpt = (
            load_frozen_two_way_encoders(
                ckpt_path=args.encoder_checkpoint,
                active_models_arg=args.active_models,
                device=device,
            )
        )
        required = {"virchow2", "hoptimus1", "lunit_vits8"}
        missing = sorted(required - set(active_models))
        if missing:
            raise ValueError(
                f"fusion=gated_mix4 requires active models {sorted(required)}, missing={missing}"
            )
        raw_input_dims = dict(encoder_input_dims)
        logger.info(
            "Loaded two-way encoders for gated fusion. active_models=%s",
            ",".join(active_models),
        )
        logger.info(
            "Encoder dims: %s",
            ", ".join([f"{k}={encoder_input_dims[k]}" for k in active_models]),
        )
        logger.info(
            "Encoder output_dim=%d | encoder_norm_type=%s | private_hidden_dim=%s | fusion=%s",
            encoder_out_dim,
            encoder_ckpt.get("resolved_norm_type", "bn"),
            encoder_ckpt.get("resolved_private_hidden_dim"),
            args.fusion,
        )
        logger.info(
            "Gate config: input_mode=%s hidden_dim=%d dropout=%.3f temp=%.3f balance=%.4f entropy=%.4f",
            args.gate_input_mode,
            args.gate_hidden_dim,
            args.gate_dropout,
            args.gate_temperature,
            args.gate_balance_coeff,
            args.gate_entropy_coeff,
        )
    else:
        encoder, active_models, encoder_input_dims, encoder_out_dim, encoder_ckpt = load_frozen_encoder(
            ckpt_path=args.encoder_checkpoint,
            active_models_arg=args.active_models,
            device=device,
        )
        logger.info("Loaded encoder. active_models=%s", ",".join(active_models))
        logger.info("Encoder dims: %s", ", ".join([f"{k}={encoder_input_dims[k]}" for k in active_models]))
        logger.info(
            "Encoder output_dim=%d | encoder_norm_type=%s | fusion=%s",
            encoder_out_dim,
            encoder_ckpt.get("resolved_norm_type", "bn"),
            args.fusion,
        )

    folds = parse_folds(args.folds)
    split_dir = Path(args.split_dir)
    fold_rows = {}
    union_slide_ids: List[str] = []
    for fold in folds:
        csv_path = split_dir / args.fold_filename_pattern.format(fold=fold)
        rows = read_fold_split(csv_path)
        fold_rows[fold] = rows
        union_slide_ids.extend([r["slide_id"] for r in rows["train"]])
        union_slide_ids.extend([r["slide_id"] for r in rows["val"]])
        union_slide_ids.extend([r["slide_id"] for r in rows["test"]])

    union_slide_ids = unique_preserve_order(union_slide_ids)
    logger.info("Requested folds=%s | unique slides=%d", folds, len(union_slide_ids))

    encoded_bags: Dict[str, torch.Tensor] = {}
    if args.fusion in {"mean", "concat"}:
        if encoder is None:
            raise RuntimeError("Expected shared encoder for mean/concat fusion.")
        iterator = union_slide_ids
        if args.progress and tqdm is not None:
            iterator = tqdm(union_slide_ids, desc="Encoding slides", dynamic_ncols=True)

        for idx, slide_id in enumerate(iterator, start=1):
            raw = load_raw_slide_features(
                slide_id=slide_id,
                roots=roots,
                active_models=active_models,
                feature_key=args.feature_key,
                patch_ids_key=args.patch_ids_key,
                coords_key=args.coords_key,
                input_dims=encoder_input_dims,
                selected_patch_index_map=selected_patch_index_map or None,
                selected_patch_id_map=selected_patch_id_map or None,
                selected_patch_coord_map=selected_patch_coord_map or None,
                patch_sample_ratio=args.patch_sample_ratio,
                patch_sample_seed=args.seed,
            )
            fused = encode_fused_slide(
                raw_arrays=raw,
                encoder=encoder,
                active_models=active_models,
                fusion=args.fusion,
                device=device,
                encode_batch_size=args.encode_batch_size,
                use_amp=args.encoder_amp,
            )
            encoded_bags[slide_id] = fused
            if tqdm is None and (idx % 25 == 0 or idx == len(union_slide_ids)):
                logger.info("Encoded %d/%d slides", idx, len(union_slide_ids))
    else:
        logger.info("fusion=gated_mix4: skip precompute (raw features loaded per batch).")

    if args.fusion == "mean":
        mil_input_dim = encoder_out_dim
    elif args.fusion == "concat":
        mil_input_dim = encoder_out_dim * len(active_models)
    elif args.fusion == "gated_mix4":
        mil_input_dim = encoder_out_dim
    else:
        raise ValueError(f"Unsupported fusion: {args.fusion}")
    logger.info("MIL input_dim=%d", mil_input_dim)

    gate_mode_tag = f"_gmode{args.gate_input_mode}" if args.fusion == "gated_mix4" else ""
    run_name = (
        f"MIL_from_{enc_stem}"
        f"_models{'-'.join(active_models)}"
        f"_fuse{args.fusion}"
        f"{gate_mode_tag}"
        f"_BS{args.batch_size}"
        f"_LR{args.lr}"
        f"_WD{args.weight_decay}"
        f"_pool{args.pooling}"
        f"_{timestamp}"
    )

    encoder_ckpt_meta = {
        "hidden_dim": encoder_ckpt.get("hidden_dim"),
        "output_dim": encoder_ckpt.get("output_dim"),
        "norm_type": encoder_ckpt.get("resolved_norm_type"),
        "input_dims": encoder_ckpt.get("input_dims"),
        "args": encoder_ckpt.get("args", {}),
    }
    if args.fusion == "gated_mix4":
        encoder_ckpt_meta["private_hidden_dim"] = encoder_ckpt.get("resolved_private_hidden_dim")

    fold_metrics_rows = []
    for fold in folds:
        model_path, pred_path, test_metrics = run_fold(
            args=args,
            fold=fold,
            split_rows=fold_rows[fold],
            encoded_bags=encoded_bags,
            mil_input_dim=mil_input_dim,
            device=device,
            out_dirs=out_dirs,
            run_name=run_name,
            logger=logger,
            encoder_ckpt_meta=encoder_ckpt_meta,
            active_models=active_models,
            roots=roots,
            shared_encoder=shared_encoder,
            private_encoder=private_encoder,
            raw_input_dims=raw_input_dims,
            selected_patch_index_map=selected_patch_index_map or None,
            selected_patch_id_map=selected_patch_id_map or None,
            selected_patch_coord_map=selected_patch_coord_map or None,
        )
        fold_metrics_rows.append(
            {
                "fold": fold,
                "loss": test_metrics["loss"],
                "accuracy": test_metrics["accuracy"],
                "precision": test_metrics["precision"],
                "recall": test_metrics["recall"],
                "f1": test_metrics["f1"],
                "auroc": test_metrics["auroc"],
                "auprc": test_metrics["auprc"],
                "model_path": str(model_path),
                "pred_path": str(pred_path),
            }
        )

    fold_csv = out_dirs["summary"] / f"{run_name}_fold_test_metrics.csv"
    save_csv(
        fold_csv,
        fold_metrics_rows,
        fieldnames=[
            "fold",
            "loss",
            "accuracy",
            "precision",
            "recall",
            "f1",
            "auroc",
            "auprc",
            "model_path",
            "pred_path",
        ],
    )

    agg = aggregate_metrics(
        metrics_list=fold_metrics_rows,
        keys=["loss", "accuracy", "precision", "recall", "f1", "auroc", "auprc"],
    )
    agg_row = {
        "run_name": run_name,
        "encoder_checkpoint": args.encoder_checkpoint,
        "active_models": ",".join(active_models),
        "fusion": args.fusion,
        "folds": ",".join(map(str, folds)),
        "timestamp": timestamp,
        **agg,
    }
    agg_csv = out_dirs["summary"] / "classical_internal_summary.csv"
    write_header = not agg_csv.exists()
    with agg_csv.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(agg_row.keys()))
        if write_header:
            writer.writeheader()
        writer.writerow(agg_row)

    logger.info("Saved fold metrics CSV: %s", fold_csv)
    logger.info("Saved aggregate summary CSV: %s", agg_csv)
    logger.info("Done.")


if __name__ == "__main__":
    main()
