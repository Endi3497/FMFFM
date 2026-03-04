"""
Classical MIL baseline for lung tasks using all available parquet patches.

Workflow per (task, label):
1. Build TCGA internal rows from task CSV + parquet features.
2. Create deterministic 5-fold stratified CV with train/val/test split manifests.
3. Train a single-stream MIL model on all patches (variable bag length).
4. Evaluate fold test and CPTAC external test for each fold.
5. Save logs, models, split CSVs, external metrics, and summary CSV.
"""

import argparse
import csv
import logging
import math
import os
import random
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from torch.utils.data import DataLoader, Dataset

try:
    from tqdm.auto import tqdm
except Exception:  # pragma: no cover
    tqdm = None


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_TCGA_FEATURE_ROOT = str(PROJECT_ROOT / "features" / "tcga" / "grandqc_parquet")
DEFAULT_CPTAC_FEATURE_ROOT = str(PROJECT_ROOT / "features" / "cptac" / "grandqc_parquet")
DEFAULT_LABEL_ROOT = str(PROJECT_ROOT / "labels" / "lung")
DEFAULT_RESULTS_ROOT = str(PROJECT_ROOT / "results" / "lung_allpatches_classical")
DEFAULT_TASKS = "taskA,taskBC,taskH"
NA_TOKENS = {"", "#N/A", "N/A", "NA", "NAN", "NONE", "NULL"}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def normalize_col(c: str) -> str:
    if isinstance(c, str):
        return c.lstrip("\ufeff").strip()
    return c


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


def slide_id_from_filename(filename: str) -> str:
    name = str(filename).strip()
    if name.endswith(".svs"):
        name = name[:-4]
    return name


def get_logger(log_file: str) -> logging.Logger:
    logger = logging.getLogger(f"mil_classical_{os.path.basename(log_file)}")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    if logger.handlers:
        logger.handlers.clear()

    fmt = logging.Formatter("%(asctime)s | %(message)s", "%Y-%m-%d %H:%M:%S")
    fh = logging.FileHandler(log_file)
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    sh = logging.StreamHandler()
    sh.setFormatter(fmt)
    logger.addHandler(sh)
    return logger


def ensure_dirs(root: str) -> None:
    for sub in ("logs", "models", "external", "summary", "splits"):
        os.makedirs(os.path.join(root, sub), exist_ok=True)


def build_feature_index(feature_root: str) -> Dict[str, Dict[str, object]]:
    index: Dict[str, Dict[str, object]] = {}
    root = Path(feature_root)
    suffix = "_features_HavocCoordinates.parquet"
    for p in sorted(root.glob("*.parquet")):
        if not p.name.endswith(suffix):
            continue
        slide_id = p.name[: -len(suffix)]
        md = pq.read_metadata(p)
        index[slide_id] = {
            "feature_path": str(p),
            "patch_count": int(md.num_rows),
        }
    return index


@dataclass
class PreparedLabelData:
    internal_rows: List[Dict[str, object]]
    external_rows: List[Dict[str, object]]
    fold_splits: List[Dict[str, List[Dict[str, object]]]]


def load_rows_from_task_csv(
    csv_path: str,
    label_name: str,
    feature_index: Dict[str, Dict[str, object]],
) -> Tuple[List[Dict[str, object]], Dict[str, int]]:
    df = pd.read_csv(csv_path)
    df.columns = [normalize_col(c) for c in df.columns]

    if "File Name" not in df.columns:
        raise KeyError(f"'File Name' not found in {csv_path}")
    if label_name not in df.columns:
        raise KeyError(f"Label '{label_name}' not found in {csv_path}")

    rows: List[Dict[str, object]] = []
    stats = {
        "total": int(len(df)),
        "dropped_na": 0,
        "missing_feature": 0,
        "kept": 0,
    }

    for _, r in df.iterrows():
        y = parse_binary_label(r[label_name])
        if y is None:
            stats["dropped_na"] += 1
            continue

        slide_id = slide_id_from_filename(r["File Name"])
        feat = feature_index.get(slide_id)
        if feat is None:
            stats["missing_feature"] += 1
            continue

        rows.append(
            {
                "slide_id": slide_id,
                "label": int(y),
                "feature_path": feat["feature_path"],
                "patch_count": int(feat["patch_count"]),
                "track_name": str(r.get("track_name", "")),
            }
        )

    stats["kept"] = len(rows)
    return rows, stats


def safe_train_val_split(
    indices: np.ndarray,
    labels: np.ndarray,
    val_ratio: float,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray]:
    if val_ratio <= 0:
        return indices, np.array([], dtype=np.int64)

    if len(indices) < 2:
        return indices, np.array([], dtype=np.int64)

    y = labels[indices]
    unique = np.unique(y)
    stratify = y if len(unique) >= 2 else None

    try:
        train_idx, val_idx = train_test_split(
            indices,
            test_size=val_ratio,
            random_state=seed,
            stratify=stratify,
        )
        return np.asarray(train_idx), np.asarray(val_idx)
    except Exception:
        rng = np.random.default_rng(seed)
        perm = rng.permutation(indices)
        n_val = max(1, int(round(len(indices) * val_ratio)))
        n_val = min(n_val, len(indices) - 1)
        val_idx = perm[:n_val]
        train_idx = perm[n_val:]
        return np.asarray(train_idx), np.asarray(val_idx)


def create_five_fold_splits(
    rows: List[Dict[str, object]],
    seed: int,
    val_ratio: float,
) -> List[Dict[str, List[Dict[str, object]]]]:
    if len(rows) < 5:
        raise ValueError(f"Need at least 5 samples for 5-fold CV, got {len(rows)}")

    y = np.asarray([int(r["label"]) for r in rows], dtype=np.int64)
    idx = np.arange(len(rows), dtype=np.int64)

    n_classes = len(np.unique(y))
    if n_classes < 2:
        raise ValueError("Cannot run stratified 5-fold with only one class.")

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    folds: List[Dict[str, List[Dict[str, object]]]] = []

    for fold_id, (train_val_idx, test_idx) in enumerate(skf.split(idx, y)):
        train_idx, val_idx = safe_train_val_split(
            indices=np.asarray(train_val_idx),
            labels=y,
            val_ratio=val_ratio,
            seed=seed + fold_id,
        )

        fold_rows = {
            "train": [rows[i] for i in train_idx],
            "val": [rows[i] for i in val_idx],
            "test": [rows[i] for i in test_idx],
        }
        folds.append(fold_rows)

    return folds


def save_fold_manifest(
    out_csv: str,
    fold_rows: Dict[str, List[Dict[str, object]]],
    task: str,
    label_name: str,
) -> None:
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    fieldnames = [
        "task",
        "label_name",
        "split",
        "slide_id",
        "label",
        "patch_count",
        "feature_path",
        "track_name",
    ]
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for split in ("train", "val", "test"):
            for row in fold_rows[split]:
                w.writerow(
                    {
                        "task": task,
                        "label_name": label_name,
                        "split": split,
                        "slide_id": row["slide_id"],
                        "label": row["label"],
                        "patch_count": row["patch_count"],
                        "feature_path": row["feature_path"],
                        "track_name": row.get("track_name", ""),
                    }
                )


def discover_task_labels(label_root: str, tasks_filter: Optional[set], labels_filter: Optional[set]) -> List[Tuple[str, str]]:
    tcga_dir = Path(label_root) / "TCGA-LUAD"
    if not tcga_dir.exists():
        raise FileNotFoundError(f"TCGA label directory not found: {tcga_dir}")

    pairs: List[Tuple[str, str]] = []
    task_csvs = sorted(tcga_dir.glob("task*.csv"))
    for csv_path in task_csvs:
        task = csv_path.stem
        if tasks_filter and task not in tasks_filter:
            continue

        df = pd.read_csv(csv_path, nrows=1)
        df.columns = [normalize_col(c) for c in df.columns]
        label_cols = [c for c in df.columns if c not in ("track_name", "File Name")]

        for label_name in label_cols:
            if labels_filter and label_name not in labels_filter:
                continue
            pairs.append((task, label_name))

    return sorted(pairs)


def load_completed_pairs(summary_path: str) -> set:
    if not os.path.exists(summary_path):
        return set()

    with open(summary_path, newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames or "task" not in reader.fieldnames or "label" not in reader.fieldnames:
            return set()

        done = set()
        for row in reader:
            task = str(row.get("task", "")).strip()
            label = str(row.get("label", "")).strip()
            if task and label:
                done.add((task, label))
        return done


def prepare_label_data(
    args,
    task: str,
    label_name: str,
    tcga_index: Dict[str, Dict[str, object]],
    cptac_index: Dict[str, Dict[str, object]],
    logger: logging.Logger,
) -> PreparedLabelData:
    tcga_csv = os.path.join(args.label_root, "TCGA-LUAD", f"{task}.csv")
    cptac_csv = os.path.join(args.label_root, "CPTAC-LUAD", f"{task}.csv")

    if not os.path.exists(tcga_csv):
        raise FileNotFoundError(f"TCGA task CSV not found: {tcga_csv}")
    if not os.path.exists(cptac_csv):
        raise FileNotFoundError(f"CPTAC task CSV not found: {cptac_csv}")

    internal_rows, st_i = load_rows_from_task_csv(tcga_csv, label_name, tcga_index)
    external_rows, st_e = load_rows_from_task_csv(cptac_csv, label_name, cptac_index)

    logger.info(
        "📊 Internal rows: total=%d kept=%d dropped_na=%d missing_feature=%d",
        st_i["total"],
        st_i["kept"],
        st_i["dropped_na"],
        st_i["missing_feature"],
    )
    logger.info(
        "📊 External rows: total=%d kept=%d dropped_na=%d missing_feature=%d",
        st_e["total"],
        st_e["kept"],
        st_e["dropped_na"],
        st_e["missing_feature"],
    )

    if len(internal_rows) < 5:
        raise ValueError(f"Not enough internal rows for 5-fold CV: {len(internal_rows)}")
    if len(external_rows) == 0:
        raise ValueError("No valid external rows after filtering.")

    folds = create_five_fold_splits(internal_rows, seed=args.seed, val_ratio=args.val_ratio)
    return PreparedLabelData(internal_rows=internal_rows, external_rows=external_rows, fold_splits=folds)


class ParquetBagDataset(Dataset):
    def __init__(self, rows: Sequence[Dict[str, object]], input_dim: int):
        self.rows = list(rows)
        self.input_dim = int(input_dim)
        self.feature_cols = [str(i) for i in range(self.input_dim)]

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int):
        row = self.rows[idx]
        table = pq.read_table(row["feature_path"], columns=self.feature_cols)
        arr = table.to_pandas().to_numpy(dtype=np.float32, copy=False)
        feats = torch.from_numpy(arr)
        label = float(row["label"])
        slide_id = str(row["slide_id"])
        return feats, label, slide_id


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
        self.patch_proj = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, compress_dim),
            nn.ReLU(),
        )

        self.pooling = pooling.lower()
        if self.pooling == "gated":
            self.attn_pool = GatedAttentionPooling(
                in_dim=compress_dim,
                attn_dim=attn_hidden_dim,
                dropout=attn_dropout,
                temperature=attn_temperature,
            )
            pool_out_dim = compress_dim
        elif self.pooling == "mean":
            self.attn_pool = None
            pool_out_dim = compress_dim
        elif self.pooling in {"self_attn", "self-attn", "self_attention"}:
            self.attn_pool = ClassicalSelfAttentionPooling(in_dim=compress_dim, hidden_dim=self_attn_hidden_dim)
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
        h = self.patch_proj(x)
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


def unwrap_model(model: nn.Module) -> nn.Module:
    return model.module if isinstance(model, nn.DataParallel) else model


def make_model(args, device: torch.device) -> nn.Module:
    model = SingleStreamMILNet(
        input_dim=args.input_dim,
        compress_dim=args.compress_dim,
        mlp_hidden=args.mlp_hidden_dim,
        dropout=args.dropout,
        pooling=args.pooling,
        attn_hidden_dim=args.attn_hidden_dim,
        attn_dropout=args.attn_dropout,
        attn_temperature=args.attn_temperature,
        self_attn_hidden_dim=args.self_attn_dim,
    ).to(device)

    if args.data_parallel and device.type == "cuda" and torch.cuda.device_count() > 1:
        if args.gpu_ids:
            gpu_ids = [int(x.strip()) for x in args.gpu_ids.split(",") if x.strip()]
        else:
            gpu_ids = list(range(torch.cuda.device_count()))
        if len(gpu_ids) > 1:
            model = nn.DataParallel(model, device_ids=gpu_ids, output_device=gpu_ids[0])
    return model


def make_loaders(args, fold_rows: Dict[str, List[Dict[str, object]]]):
    train_ds = ParquetBagDataset(fold_rows["train"], input_dim=args.input_dim)
    val_ds = ParquetBagDataset(fold_rows["val"], input_dim=args.input_dim)
    test_ds = ParquetBagDataset(fold_rows["test"], input_dim=args.input_dim)

    loader_kwargs = {
        "num_workers": args.num_workers,
        "pin_memory": True,
        "collate_fn": collate_variable_patches,
    }

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, **loader_kwargs)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, **loader_kwargs)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, **loader_kwargs)
    return train_loader, val_loader, test_loader


def make_external_loader(args, rows: List[Dict[str, object]]):
    ds = ParquetBagDataset(rows, input_dim=args.input_dim)
    return DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        collate_fn=collate_variable_patches,
    )


def run_epoch(
    model,
    loader,
    criterion,
    optimizer,
    device,
    scaler,
    amp,
    grad_accum_steps,
    show_progress=False,
    progress_desc="",
):
    model.train()
    optimizer.zero_grad(set_to_none=True)

    total_loss = 0.0
    total = 0

    iterator = loader
    pbar = None
    if show_progress and tqdm is not None:
        pbar = tqdm(
            loader,
            total=len(loader),
            desc=progress_desc,
            leave=False,
            dynamic_ncols=True,
            mininterval=0.5,
        )
        iterator = pbar

    for step, (x, mask, y, _) in enumerate(iterator, start=1):
        x = x.to(device, non_blocking=True)
        mask = mask.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        with torch.autocast(device_type=device.type, enabled=amp):
            logits = model(x, mask)
            loss = criterion(logits, y)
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
            avg_loss = total_loss / max(total, 1)
            pbar.set_postfix(loss=f"{avg_loss:.4f}", bsz=int(y.size(0)))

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
def evaluate(model, loader, device, pos_weight=None, amp=True):
    model.eval()
    bce = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    all_labels = []
    all_probs = []
    total_loss = 0.0
    total = 0

    for x, mask, y, _ in loader:
        x = x.to(device, non_blocking=True)
        mask = mask.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        with torch.autocast(device_type=device.type, enabled=amp):
            logits = model(x, mask)
            loss = bce(logits, y)
            probs = torch.sigmoid(logits)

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

    return metrics


def train_fold(
    args,
    task: str,
    label_name: str,
    fold: int,
    fold_rows: Dict[str, List[Dict[str, object]]],
    external_rows: List[Dict[str, object]],
    device: torch.device,
    results_root: str,
    run_name: str,
    logger: logging.Logger,
    timeline: str,
):
    train_loader, val_loader, test_loader = make_loaders(args, fold_rows)
    ext_loader = make_external_loader(args, external_rows)

    model = make_model(args, device)

    pos = sum(int(r["label"]) for r in fold_rows["train"])
    neg = len(fold_rows["train"]) - pos
    pos_weight_value = (neg / pos) if pos > 0 else 1.0
    pos_weight_tensor = torch.tensor([pos_weight_value], dtype=torch.float32, device=device)

    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight_tensor)

    scaler = torch.amp.GradScaler("cuda", enabled=(args.amp and device.type == "cuda")) if hasattr(torch, "amp") else None

    logger.info("\n📂 Fold %d | task=%s label=%s", fold, task, label_name)
    logger.info(
        "   Train/Val/Test: %d/%d/%d | External: %d",
        len(fold_rows["train"]),
        len(fold_rows["val"]),
        len(fold_rows["test"]),
        len(external_rows),
    )
    logger.info("   Class balance(train): neg=%d pos=%d | pos_weight=%.4f", neg, pos, pos_weight_value)

    best_val = math.inf
    best_state = None
    no_improve = 0

    logger.info("🚀 Start training epochs=%d patience=%d", args.epochs, args.patience)
    logger.info("Epoch | TrainLoss | ValLoss | ValAcc | ValAUC")
    logger.info("---------------------------------------------")

    for epoch in range(1, args.epochs + 1):
        train_loss = run_epoch(
            model=model,
            loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
            scaler=scaler,
            amp=(args.amp and device.type == "cuda"),
            grad_accum_steps=args.grad_accum_steps,
            show_progress=args.progress,
            progress_desc=f"Fold {fold} Epoch {epoch}",
        )
        val_metrics = evaluate(
            model=model,
            loader=val_loader,
            device=device,
            pos_weight=pos_weight_tensor,
            amp=(args.amp and device.type == "cuda"),
        )
        val_loss = val_metrics["loss"]

        logger.info(
            "%4d | %9.4f | %7.4f | %.4f | %.4f",
            epoch,
            train_loss,
            val_loss,
            val_metrics["accuracy"],
            val_metrics["auroc"],
        )

        if val_loss < best_val:
            best_val = val_loss
            best_state = {k: v.cpu() for k, v in unwrap_model(model).state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1

        if no_improve >= args.patience:
            logger.info("⏹️ Early stopping at epoch %d (best val_loss=%.4f)", epoch, best_val)
            break

    if best_state is not None:
        unwrap_model(model).load_state_dict(best_state)

    test_metrics = evaluate(
        model=model,
        loader=test_loader,
        device=device,
        pos_weight=pos_weight_tensor,
        amp=(args.amp and device.type == "cuda"),
    )

    external_metrics = evaluate(
        model=model,
        loader=ext_loader,
        device=device,
        pos_weight=None,
        amp=(args.amp and device.type == "cuda"),
    )

    logger.info(
        "🧪 Internal fold test: loss=%.4f acc=%.4f auroc=%.4f auprc=%.4f f1=%.4f",
        test_metrics["loss"],
        test_metrics["accuracy"],
        test_metrics["auroc"],
        test_metrics["auprc"],
        test_metrics["f1"],
    )
    logger.info(
        "🌐 External fold test: loss=%.4f acc=%.4f auroc=%.4f auprc=%.4f f1=%.4f",
        external_metrics["loss"],
        external_metrics["accuracy"],
        external_metrics["auroc"],
        external_metrics["auprc"],
        external_metrics["f1"],
    )

    model_path = os.path.join(results_root, "models", f"{run_name}_fold{fold}.pt")
    torch.save(
        {
            "state_dict": unwrap_model(model).state_dict(),
            "input_dim": args.input_dim,
            "compress_dim": args.compress_dim,
            "mlp_hidden_dim": args.mlp_hidden_dim,
            "pooling": args.pooling,
            "attn_hidden_dim": args.attn_hidden_dim,
            "attn_dropout": args.attn_dropout,
            "attn_temperature": args.attn_temperature,
            "self_attn_dim": args.self_attn_dim,
            "dropout": args.dropout,
            "weight_decay": args.weight_decay,
            "lr": args.lr,
            "pos_weight": pos_weight_value,
            "timeline": timeline,
            "task": task,
            "label_name": label_name,
            "fold": fold,
        },
        model_path,
    )
    logger.info("📦 Saved model to %s", model_path)

    return model_path, test_metrics, external_metrics


def aggregate_metrics(metrics_list: List[Dict[str, float]], keys: Sequence[str]) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for k in keys:
        vals = [m[k] for m in metrics_list if m.get(k) == m.get(k)]
        out[f"{k}_mean"] = float(np.mean(vals)) if vals else np.nan
        out[f"{k}_std"] = float(np.std(vals)) if vals else np.nan
    return out


def run_label(
    args,
    task: str,
    label_name: str,
    tcga_index: Dict[str, Dict[str, object]],
    cptac_index: Dict[str, Dict[str, object]],
):
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    if device.type == "cuda" and args.data_parallel and torch.cuda.device_count() > 1:
        if args.gpu_ids:
            gpu_ids = [int(x.strip()) for x in args.gpu_ids.split(",") if x.strip()]
        else:
            gpu_ids = list(range(torch.cuda.device_count()))
        if gpu_ids:
            device = torch.device(f"cuda:{gpu_ids[0]}")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True

    ensure_dirs(args.results_root)

    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    pool_tag = args.pooling.lower().replace("-", "_")
    run_name = (
        f"{task}_{label_name}_BS{args.batch_size}_GA{args.grad_accum_steps}_LR{args.lr}"
        f"_WD{args.weight_decay}_mlp{args.mlp_hidden_dim}_pool{pool_tag}_{timestamp}_classical"
    )

    log_file = os.path.join(args.results_root, "logs", f"{run_name}.log")
    logger = get_logger(log_file)
    logger.info("\n%s\n🏁 Task %s | Label %s\n%s", "=" * 80, task, label_name, "=" * 80)
    logger.info(
        "Config: device=%s amp=%s batch_size=%d grad_accum=%d data_parallel=%s",
        device,
        args.amp,
        args.batch_size,
        args.grad_accum_steps,
        args.data_parallel,
    )

    prepared = prepare_label_data(args, task, label_name, tcga_index, cptac_index, logger)

    for fold_idx, fold_rows in enumerate(prepared.fold_splits):
        split_path = os.path.join(args.results_root, "splits", f"{task}_{label_name}_fold{fold_idx}.csv")
        save_fold_manifest(split_path, fold_rows, task=task, label_name=label_name)

    fold_internal_metrics = []
    fold_external_metrics = []

    for fold_idx, fold_rows in enumerate(prepared.fold_splits):
        _, int_metrics, ext_metrics = train_fold(
            args=args,
            task=task,
            label_name=label_name,
            fold=fold_idx,
            fold_rows=fold_rows,
            external_rows=prepared.external_rows,
            device=device,
            results_root=args.results_root,
            run_name=run_name,
            logger=logger,
            timeline=timestamp,
        )
        int_metrics["fold"] = fold_idx
        ext_metrics["fold"] = fold_idx
        int_metrics["timeline"] = timestamp
        ext_metrics["timeline"] = timestamp
        fold_internal_metrics.append(int_metrics)
        fold_external_metrics.append(ext_metrics)

    ext_prefix = f"{task}_{label_name}_{run_name}_{timestamp}"
    ext_dir = os.path.join(args.results_root, "external")
    os.makedirs(ext_dir, exist_ok=True)

    ext_fold_csv = os.path.join(ext_dir, f"{ext_prefix}_fold_results.csv")
    with open(ext_fold_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=sorted(fold_external_metrics[0].keys()))
        writer.writeheader()
        writer.writerows(fold_external_metrics)

    ext_agg = aggregate_metrics(
        fold_external_metrics,
        keys=["accuracy", "auroc", "auprc", "precision", "recall", "f1"],
    )
    ext_agg["timeline"] = timestamp
    ext_agg_csv = os.path.join(ext_dir, f"{ext_prefix}_aggregated.csv")
    with open(ext_agg_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=sorted(ext_agg.keys()))
        writer.writeheader()
        writer.writerow(ext_agg)

    int_agg = aggregate_metrics(
        fold_internal_metrics,
        keys=["accuracy", "auroc", "auprc", "precision", "recall", "f1"],
    )

    row = {
        "task": task,
        "label": label_name,
        "internal_acc_mean": int_agg.get("accuracy_mean", np.nan),
        "internal_acc_std": int_agg.get("accuracy_std", np.nan),
        "internal_auroc_mean": int_agg.get("auroc_mean", np.nan),
        "internal_auroc_std": int_agg.get("auroc_std", np.nan),
        "external_acc_mean": ext_agg.get("accuracy_mean", np.nan),
        "external_acc_std": ext_agg.get("accuracy_std", np.nan),
        "external_auroc_mean": ext_agg.get("auroc_mean", np.nan),
        "external_auroc_std": ext_agg.get("auroc_std", np.nan),
        "model_prefix": run_name,
        "external_csv": ext_agg_csv,
        "timeline": timestamp,
    }

    summary_dir = os.path.join(args.results_root, "summary")
    os.makedirs(summary_dir, exist_ok=True)
    summary_path = os.path.join(summary_dir, "classical_summary.csv")
    write_header = not os.path.exists(summary_path)
    with open(summary_path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if write_header:
            writer.writeheader()
        writer.writerow(row)

    logger.info("✅ External fold CSV: %s", ext_fold_csv)
    logger.info("✅ External aggregate CSV: %s", ext_agg_csv)
    logger.info("✅ Summary row written: %s", summary_path)
    return row


def parse_args():
    p = argparse.ArgumentParser(description="All-patch classical MIL baseline (parquet)")

    p.add_argument("--tasks", type=str, default=DEFAULT_TASKS, help="Comma task names or 'all'")
    p.add_argument("--labels", type=str, default="all", help="Comma label names or 'all'")

    p.add_argument("--label_root", type=str, default=DEFAULT_LABEL_ROOT)
    p.add_argument("--tcga_feature_root", type=str, default=DEFAULT_TCGA_FEATURE_ROOT)
    p.add_argument("--cptac_feature_root", type=str, default=DEFAULT_CPTAC_FEATURE_ROOT)
    p.add_argument("--results_root", type=str, default=DEFAULT_RESULTS_ROOT)

    p.add_argument("--n_splits", type=int, default=5)
    p.add_argument("--val_ratio", type=float, default=0.2)

    p.add_argument("--input_dim", type=int, default=1536)
    p.add_argument("--compress_dim", type=int, default=64)
    p.add_argument("--mlp_hidden_dim", type=str, default="0")
    p.add_argument("--dropout", type=float, default=0.0)

    p.add_argument("--pooling", type=str, default="gated", help="gated|mean|self_attn")
    p.add_argument("--attn_hidden_dim", type=int, default=128)
    p.add_argument("--attn_dropout", type=float, default=0.0)
    p.add_argument("--attn_temperature", type=float, default=1.0)
    p.add_argument("--self_attn_dim", type=int, default=128)

    p.add_argument("--batch_size", type=int, default=2)
    p.add_argument("--grad_accum_steps", type=int, default=1)
    p.add_argument("--num_workers", type=int, default=4)

    p.add_argument("--lr", type=float, default=0.01)
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--epochs", type=int, default=10000)
    p.add_argument("--patience", type=int, default=50)

    p.add_argument("--device", type=str, default="cuda")
    p.add_argument(
        "--data_parallel",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable DataParallel when multiple GPUs exist",
    )
    p.add_argument("--gpu_ids", type=str, default="", help="Comma GPU ids for DataParallel, e.g. '0,1'")
    p.add_argument(
        "--amp",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable mixed precision",
    )
    p.add_argument(
        "--progress",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Show per-epoch batch progress bar",
    )
    p.add_argument(
        "--skip_completed",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Skip task/label pairs already present in summary/classical_summary.csv",
    )

    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main():
    args = parse_args()

    if args.n_splits != 5:
        raise ValueError("This baseline is configured for exactly 5 folds (--n_splits must be 5).")
    if args.progress and tqdm is None:
        print("⚠️ tqdm is not available; progress bars are disabled.")

    set_seed(args.seed)
    ensure_dirs(args.results_root)

    tcga_index = build_feature_index(args.tcga_feature_root)
    cptac_index = build_feature_index(args.cptac_feature_root)

    print(f"🧩 Indexed TCGA parquet files: {len(tcga_index)}")
    print(f"🧩 Indexed CPTAC parquet files: {len(cptac_index)}")

    tasks_filter = None if args.tasks.lower() == "all" else {t.strip() for t in args.tasks.split(",") if t.strip()}
    labels_filter = None if args.labels.lower() == "all" else {l.strip() for l in args.labels.split(",") if l.strip()}

    targets = discover_task_labels(args.label_root, tasks_filter, labels_filter)
    if not targets:
        print("⚠️ No matching task/label pairs found.")
        return

    summary_path = os.path.join(args.results_root, "summary", "classical_summary.csv")
    if args.skip_completed:
        completed = load_completed_pairs(summary_path)
        before = len(targets)
        targets = [pair for pair in targets if pair not in completed]
        skipped = before - len(targets)
        if skipped:
            print(f"⏭️ Skipping {skipped} already-completed task/label pairs from {summary_path}")

    if not targets:
        print("✅ Nothing to run. All selected task/label pairs are already completed.")
        return

    print(f"🎯 Targets: {len(targets)} labels")
    summary_rows = []

    for task, label_name in targets:
        try:
            row = run_label(
                args=args,
                task=task,
                label_name=label_name,
                tcga_index=tcga_index,
                cptac_index=cptac_index,
            )
            summary_rows.append(row)
        except Exception as e:
            print(f"⚠️ Task {task} Label {label_name} failed: {e}")

    if summary_rows:
        summary_dir = os.path.join(args.results_root, "summary")
        summary_path = os.path.join(summary_dir, "classical_summary.csv")
        ts = datetime.now().strftime("%Y%m%d-%H%M%S")
        summary_snapshot = os.path.join(summary_dir, f"classical_summary_{ts}.csv")

        existing = []
        if os.path.exists(summary_path):
            with open(summary_path, newline="") as f:
                existing = list(csv.DictReader(f))

        merged = {(r["task"], r["label"]): r for r in existing}
        for r in summary_rows:
            merged[(r["task"], r["label"])] = {k: ("" if v is None else v) for k, v in r.items()}

        rows = sorted(merged.values(), key=lambda r: (r.get("task", ""), r.get("label", "")))
        fieldnames = sorted({k for r in rows for k in r.keys()})
        normalized = [{k: r.get(k, "") for k in fieldnames} for r in rows]

        with open(summary_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            w.writerows(normalized)

        with open(summary_snapshot, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            w.writerows(normalized)

        print(f"✅ Summary saved to {summary_path} and snapshot {summary_snapshot}")


if __name__ == "__main__":
    main()
