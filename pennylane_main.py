import time
import argparse
import logging
import os
import random
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from tqdm import tqdm
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

# PennyLane Model Import
from pennylane_model_test import HybridQViTEndToEnd

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_RESULTS_ROOT = str(PROJECT_ROOT / "results" / "lung_16" / "pennylane")
DEFAULT_FEATURE_BASE = str(PROJECT_ROOT / "UNI_Feature")
DEFAULT_LABEL_ROOT = str(PROJECT_ROOT / "labels" / "lung" / "internal")
# 기존 데이터 로더 파일명 유지 (오타가 있다면 해당 파일명으로 수정 필요: qiskit_native_data_loaer -> qiskit_native_data_loader)
try:
    from qiskit_native_data_loaer import get_dataloaders_ete
except ImportError:
    # 만약 파일명이 수정되었다면 아래를 시도
    from qiskit_native_data_loader import get_dataloaders_ete

def parse_args():
    parser = argparse.ArgumentParser(description="PennyLane Hybrid QViT Training (lightning.qubit + adjoint)")

    # Hyperparameters
    parser.add_argument("--epochs", type=int, default=10000)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--patience", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--label_smoothing", type=float, default=0.0)
    
    # Loss Config
    parser.add_argument("--loss_type", type=str, default="bce", choices=["bce", "focal"])
    parser.add_argument("--focal_gamma", type=float, default=1.0)
    parser.add_argument("--focal_alpha", type=float, default=0.75)

    # Data/Model Config
    parser.add_argument("--num_patches", type=int, default=None)
    parser.add_argument("--num_qubits", type=int, default=7)
    parser.add_argument("--vqc_layers", type=int, default=2)
    parser.add_argument("--compressor", type=str, default="mlp", choices=["mlp"])
    parser.add_argument("--compressed_dim", type=int, default=None)
    parser.add_argument("--raw_feature_dim", type=int, default=None)
    parser.add_argument("--attn_activation", type=str, default="softmax", choices=["softmax", "sigmoid"], help="Activation for attention weights")
    parser.add_argument("--mlp_hidden_dim", type=int, default=0)
    parser.add_argument("--mlp_dropout", type=float, default=0.0)
    parser.add_argument("--cls_hidden_dim", type=int, default=0)
    parser.add_argument("--cls_dropout", type=float, default=0.0)
    parser.add_argument("--early_stop_metric", type=str, default="loss", choices=["loss", "auroc"])

    # Paths (defaults are derived from feature_variant when None)
    parser.add_argument(
        "--feature_variant",
        type=str,
        default="Lung_16",
        choices=["Lung_16", "Lung_32", "Lung_64"],
        help="Select UNI_Feature variant (sets default feature roots and num_patches if not provided).",
    )
    parser.add_argument(
        "--local_feature_root", 
        type=str, 
        default=None,
        help="Path to local UNI features (default: <feature_variant>/internal/features_UNI)"
    )
    parser.add_argument(
        "--global_feature_root", 
        type=str, 
        default=None,
        help="Path to global UNI features (default: <feature_variant>/internal/features_UNI_global)"
    )
    parser.add_argument(
        "--label_root", 
        type=str, 
        default=DEFAULT_LABEL_ROOT,
        help="Path to label CSVs"
    )
    parser.add_argument(
        "--results_root",
        type=str,
        default=None,
        help="Base results directory (default: <project>/results/lung_<variant>/pennylane)",
    )
    
    parser.add_argument("--task", type=str, default="taskA")
    parser.add_argument("--label", type=str, default="KRAS")
    parser.add_argument("--fold", type=str, default="all")
    parser.add_argument("--num_threads", type=int, default=16)

    return parser.parse_args()


def _variant_to_int(feature_variant):
    try:
        return int(str(feature_variant).split("_")[-1])
    except Exception:
        return 16


def _apply_path_defaults(args):
    variant_num = _variant_to_int(args.feature_variant)
    feature_base = os.path.join(DEFAULT_FEATURE_BASE, args.feature_variant)

    if args.local_feature_root is None:
        args.local_feature_root = os.path.join(feature_base, "internal", "features_UNI")
    if args.global_feature_root is None:
        args.global_feature_root = os.path.join(feature_base, "internal", "features_UNI_global")
    if args.results_root is None:
        args.results_root = os.path.join(
            str(PROJECT_ROOT / "results"),
            f"lung_{variant_num}",
            "pennylane",
        )
    if args.num_patches is None:
        args.num_patches = variant_num

    return args


def _format_tag_value(val):
    """Format numeric values for file/run names (e.g., 0.5 -> 0_5)."""
    return str(val).replace(".", "_")


def setup_run_environment(args):
    results_root = args.results_root
    models_dir = os.path.join(results_root, "models")
    logs_dir = os.path.join(results_root, "internal_logs")
    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(logs_dir, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    mlp_tag = f"mlp{{{args.mlp_hidden_dim}_{_format_tag_value(args.mlp_dropout)}}}"
    cls_tag = f"cls{{{args.cls_hidden_dim}_{_format_tag_value(args.cls_dropout)}}}"
    vqc_tag = f"vqc{args.vqc_layers}"
    attn_tag = f"attn{args.attn_activation}"
    run_name = f"{args.task}_{args.label}_BS{args.batch_size}_LR{args.lr}_{mlp_tag}_{cls_tag}_{vqc_tag}_{attn_tag}_{timestamp}_ete"
    log_file = os.path.join(logs_dir, f"{run_name}.log")
    return run_name, models_dir, log_file


def log_arguments(args, logger):
    """Log all CLI arguments for reproducibility."""
    log = logger.info if logger else print
    log("\n📝 Arguments:")
    for k, v in sorted(vars(args).items()):
        log(f"   {k}: {v}")


def get_logger(log_file):
    logger_name = f"PennyLane_QViT_{os.path.basename(log_file)}"
    logger = logging.getLogger(logger_name)
    logger.setLevel(logging.INFO)
    logger.propagate = False
    if logger.handlers:
        logger.handlers.clear()

    formatter = logging.Formatter("%(asctime)s | %(message)s", "%Y-%m-%d %H:%M:%S")

    file_handler = logging.FileHandler(log_file)
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    return logger


def limit_cpu_usage(num_threads, logger):
    num_threads = max(1, num_threads)
    log = logger.info if logger else print
    log_warn = logger.warning if logger else print

    for var in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
    ):
        os.environ[var] = str(num_threads)
    os.environ["OMP_DYNAMIC"] = "FALSE"

    try:
        torch.set_num_threads(num_threads)
        torch.set_num_interop_threads(max(1, min(num_threads, 4)))
    except Exception as e:
        log_warn(f"⚠️ Unable to set torch thread limits: {e}")

    log(f"CPU threads capped at: {num_threads}")


class FocalLoss(nn.Module):
    """Binary focal loss with logits support and optional pos_weight."""

    def __init__(self, gamma=2.0, alpha=None, reduction="mean", pos_weight=None):
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha
        self.reduction = reduction
        if pos_weight is not None:
            self.register_buffer("pos_weight", pos_weight)
        else:
            self.pos_weight = None

    def forward(self, logits, targets):
        targets = targets.view_as(logits)
        bce_loss = F.binary_cross_entropy_with_logits(
            logits,
            targets,
            pos_weight=self.pos_weight,
            reduction="none",
        )

        probs = torch.sigmoid(logits)
        p_t = probs * targets + (1 - probs) * (1 - targets)

        if self.alpha is not None:
            alpha_t = self.alpha * targets + (1 - self.alpha) * (1 - targets)
        else:
            alpha_t = 1.0

        focal_factor = (1 - p_t) ** self.gamma
        loss = alpha_t * focal_factor * bce_loss

        if self.reduction == "mean":
            return loss.mean()
        if self.reduction == "sum":
            return loss.sum()
        return loss


def build_criterion(args, pos_weight_tensor):
    if args.loss_type == "focal":
        return FocalLoss(
            gamma=args.focal_gamma,
            alpha=args.focal_alpha,
            reduction="mean",
            pos_weight=None,  # pos_weight disabled for focal loss to mimic qiskit setting
        )
    return nn.BCEWithLogitsLoss(pos_weight=pos_weight_tensor)

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def evaluate(model, loader, criterion, device, return_details=False):
    model.eval()
    total_loss, total = 0, 0
    all_lbls, all_probs, all_preds, all_ids = [], [], [], []

    with torch.no_grad():
        for data, labels, slide_ids in loader:
            data, labels = data.to(device), labels.to(device)
            logits, _ = model(data)

            loss = criterion(logits, labels.float().unsqueeze(1))
            total_loss += loss.item() * data.size(0)
            total += data.size(0)

            probs = torch.sigmoid(logits).view(-1).cpu()
            all_lbls.append(labels.view(-1).cpu())
            all_probs.append(probs)
            all_preds.append((probs >= 0.5).long())
            all_ids.extend(slide_ids)

    if total == 0:
        return {
            "loss": 0.0,
            "accuracy": 0.0,
            "auroc": np.nan,
            "precision": 0.0,
            "recall": 0.0,
            "f1": 0.0,
            "auprc": np.nan,
        }

    lbls = torch.cat(all_lbls).numpy()
    probs = torch.cat(all_probs).numpy()
    preds = torch.cat(all_preds).numpy()

    metrics = {
        "loss": total_loss / total,
        "accuracy": accuracy_score(lbls, preds),
        "precision": precision_score(lbls, preds, zero_division=0),
        "recall": recall_score(lbls, preds, zero_division=0),
        "f1": f1_score(lbls, preds, zero_division=0),
        "auroc": np.nan,
        "auprc": np.nan,
    }
    try:
        metrics["auroc"] = roc_auc_score(lbls, probs)
    except ValueError:
        metrics["auroc"] = np.nan
    try:
        metrics["auprc"] = average_precision_score(lbls, probs)
    except ValueError:
        metrics["auprc"] = np.nan

    if not return_details:
        return metrics

    details = {
        "file_name": list(all_ids),
        "label": lbls,
        "prob": probs,
        "pred": preds,
    }
    return metrics, details

def format_metric(value):
    if value is None:
        return "nan"
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return str(value)
    if np.isnan(numeric):
        return "nan"
    return f"{numeric:.4f}"


def aggregate_and_log_metrics(all_metrics, logger):
    """Compute mean/std over folds and log the summary."""
    if not all_metrics:
        return

    keys = ["loss", "accuracy", "auroc", "precision", "recall", "f1", "auprc"]
    aggregated = {}
    for key in keys:
        vals = [m.get(key, np.nan) for m in all_metrics]
        aggregated[key] = {
            "mean": float(np.nanmean(vals)),
            "std": float(np.nanstd(vals)),
        }

    log = logger.info if logger else print
    log("\n📊 Fold-wise Summary (mean ± std):")
    for key in keys:
        mean = aggregated[key]["mean"]
        std = aggregated[key]["std"]
        log(f"   {key}: {format_metric(mean)} ± {format_metric(std)}")


def train_fold(args, fold, logger, run_name, models_dir, probs_dir):
    log = logger.info
    # Force CPU to avoid device transfers with PennyLane default.qubit
    device = torch.device("cpu")
    set_seed(args.seed)
    model_save_path = os.path.join(models_dir, f"{run_name}_fold{fold}.pt")
    
    # 1. Load Data
    train_loader, val_loader, test_loader = get_dataloaders_ete(
        label_name=args.label, fold=fold, batch_size=args.batch_size,
        local_feature_root=args.local_feature_root,
        global_feature_root=args.global_feature_root,
        label_root=args.label_root, target_patches=args.num_patches,
        task=args.task, num_workers=0
    )
    
    # Infer dims
    inferred_patches = None
    inferred_raw_dim = None
    if hasattr(train_loader.dataset, "peek_shape"):
        peek = train_loader.dataset.peek_shape()
        if peek:
            inferred_patches, inferred_raw_dim = peek
    args.raw_feature_dim = args.raw_feature_dim or inferred_raw_dim
    if args.raw_feature_dim is None:
        raise ValueError("Unable to infer raw_feature_dim; please pass --raw_feature_dim explicitly.")
    if inferred_patches:
        args.num_patches = inferred_patches
    
    expected_dim = 2 ** args.num_qubits
    if args.compressed_dim and args.compressed_dim != expected_dim:
        log(f"⚠️ compressed_dim {args.compressed_dim} != 2**num_qubits ({expected_dim}); overriding to {expected_dim}")
    args.compressed_dim = expected_dim

    # 2. Build Model (PennyLane)
    model = HybridQViTEndToEnd(
        num_patches=args.num_patches,
        raw_feature_dim=args.raw_feature_dim,
        compressed_dim=args.compressed_dim,
        mlp_hidden_dim=args.mlp_hidden_dim,
        mlp_dropout=args.mlp_dropout,
        num_qubits=args.num_qubits,
        num_layers=args.vqc_layers,
        compressor_type=args.compressor,
        num_classes=1,
        cls_hidden_dim=args.cls_hidden_dim,
        cls_dropout=args.cls_dropout,
        attn_activation=args.attn_activation,
    ).to(device)
    
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    # Class balance (pos_weight) same as qiskit pipeline
    train_labels = []
    for _, labels, _ in train_loader:
        train_labels.extend(labels.tolist())
    num_pos = sum(train_labels)
    num_neg = len(train_labels) - num_pos
    if num_pos > 0:
        pos_weight_val = num_neg / num_pos
        log(f"\n📊 Class Distribution:")
        log(f"   Negative (0): {num_neg} ({100*num_neg/len(train_labels):.1f}%)")
        log(f"   Positive (1): {num_pos} ({100*num_pos/len(train_labels):.1f}%)")
        log(f"   pos_weight: {pos_weight_val:.3f}")
    else:
        pos_weight_val = 1.0
        log(f"\n⚠️ No positives found; using pos_weight=1.0")
    pos_weight_tensor = torch.tensor([pos_weight_val]).to(device)

    # Loss
    criterion = build_criterion(args, pos_weight_tensor)
    if args.loss_type == "focal":
        log(f"🧮 Using Focal Loss (gamma={args.focal_gamma}, alpha={args.focal_alpha}, pos_weight disabled)")
    else:
        log(f"🧮 Using BCEWithLogitsLoss (pos_weight={pos_weight_val:.3f})")
    
    log(f"🚀 Training Fold {fold} on {device} (PennyLane de.qubit)")
    if device.type == "cuda":
        try:
            log(f"   GPU: {torch.cuda.get_device_name(device)}")
            log(f"   Memory: {torch.cuda.get_device_properties(device).total_memory / 1e9:.2f} GB")
        except Exception:
            pass
    log(f"\n🔧 Model Parameters:")
    log(f"   Total: {total_params:,}")
    log(f"   Trainable: {trainable_params:,}")
    
    monitor_metric = args.early_stop_metric
    best_val_metric = -float('inf') if monitor_metric == "auroc" else float('inf')
    patience_cnt = 0
    best_epoch = 0
    
    log(f"\n🚀 Start Training for {args.epochs} epochs (patience={args.patience})...")
    log(f"{'Epoch':>5} | {'Train Loss':>11} | {'Train Acc':>10} | {'Val Loss':>11} | {'Val Acc':>10} | {'Val AUC':>9} | {'Time':>8}")
    log("-" * 92)

    for epoch in range(args.epochs):
        epoch_start = time.time()
        model.train()
        train_loss, train_acc_accum, samples = 0, 0, 0
        
        pbar = tqdm(train_loader, desc=f"Ep {epoch+1}", leave=False)
        for data, labels, _ in pbar:
            data, labels = data.to(device), labels.to(device)
            
            optimizer.zero_grad()
            logits, _ = model(data)
            labels_float = labels.float().unsqueeze(1)
            if args.label_smoothing > 0:
                labels_float = labels_float * (1 - args.label_smoothing) + args.label_smoothing * 0.5
            loss = criterion(logits, labels_float)
            loss.backward() # PennyLane Adjoint works automatically here!
            optimizer.step()
            
            train_loss += loss.item() * data.size(0)
            preds = (torch.sigmoid(logits) >= 0.5).long()
            train_acc_accum += (preds.squeeze() == labels).sum().item()
            samples += data.size(0)
            
            pbar.set_postfix({"loss": loss.item()})
            
        avg_train_loss = train_loss / samples
        avg_train_acc = train_acc_accum / samples
        
        # Validation
        val_res = evaluate(model, val_loader, criterion, device)
        
        epoch_time = time.time() - epoch_start
        log(
            f"{epoch+1:5d} | {avg_train_loss:11.4f} | {avg_train_acc:10.4f} | "
            f"{val_res['loss']:11.4f} | {val_res['accuracy']:10.4f} | "
            f"{format_metric(val_res['auroc']):>9} | {epoch_time:7.2f}s"
        )
            
        # Early Stopping
        current = val_res.get(monitor_metric, np.nan)
        improved = (current > best_val_metric) if monitor_metric == "auroc" else (current < best_val_metric)
        
        if improved:
            best_val_metric = current
            best_epoch = epoch + 1
            patience_cnt = 0
            torch.save(model.state_dict(), model_save_path)
            log(f"   ✅ New best {monitor_metric}: {best_val_metric:.4f} (saved to {model_save_path})")
        else:
            patience_cnt += 1
            if patience_cnt >= args.patience:
                log(f"Early stop at {epoch+1}")
                break
                
    log(f"✅ Fold {fold} Done. Best {args.early_stop_metric}: {best_val_metric:.4f} at epoch {best_epoch}")

    if os.path.exists(model_save_path):
        model.load_state_dict(torch.load(model_save_path, map_location="cpu"))
        model = model.to(device)
        log("📥 Loaded best model checkpoint for test evaluation")

    # Save per-split probabilities (train/val/test)
    def _save_split(split_name, metrics_and_details):
        try:
            os.makedirs(probs_dir, exist_ok=True)
            metrics, details = metrics_and_details
            df = pd.DataFrame(details)
            df["fold"] = fold
            df["task"] = args.task
            df["label_name"] = args.label
            df["run_name"] = run_name
            df["split"] = split_name
            probs_path = os.path.join(probs_dir, f"{run_name}_fold{fold}_{split_name}_probs.csv")
            df.to_csv(probs_path, index=False)
            log(f"💾 Saved {split_name} per-sample probabilities to: {probs_path}")
            return metrics
        except Exception as e:
            log(f"⚠️ Failed to save {split_name} per-sample probabilities: {e}")
            return metrics_and_details[0]

    train_metrics = _save_split("train", evaluate(model, train_loader, criterion, device, return_details=True))
    val_metrics = _save_split("val", evaluate(model, val_loader, criterion, device, return_details=True))
    test_metrics, test_details = evaluate(model, test_loader, criterion, device, return_details=True)
    log(
        "🧪 Test metrics "
        f"(fold {fold}): loss={format_metric(test_metrics['loss'])} "
        f"acc={format_metric(test_metrics['accuracy'])} "
        f"auroc={format_metric(test_metrics['auroc'])} "
        f"precision={format_metric(test_metrics['precision'])} "
        f"recall={format_metric(test_metrics['recall'])} "
        f"f1={format_metric(test_metrics['f1'])} "
        f"auprc/aupc={format_metric(test_metrics['auprc'])}"
    )

    try:
        os.makedirs(probs_dir, exist_ok=True)
        df = pd.DataFrame(test_details)
        df["fold"] = fold
        df["task"] = args.task
        df["label_name"] = args.label
        df["run_name"] = run_name
        probs_path = os.path.join(probs_dir, f"{run_name}_fold{fold}_probs.csv")
        df.to_csv(probs_path, index=False)
        log(f"💾 Saved per-sample probabilities to: {probs_path}")
    except Exception as e:
        log(f"⚠️ Failed to save per-sample probabilities: {e}")

    return test_metrics

def main():
    args = _apply_path_defaults(parse_args())
    run_name, models_dir, log_file = setup_run_environment(args)
    probs_dir = os.path.join(args.results_root, "probs")
    logger = get_logger(log_file)
    log = logger.info

    # dtype 정합: Qiskit 경로와 동일하게 float32 기본값 유지
    torch.set_default_dtype(torch.float32)

    limit_cpu_usage(args.num_threads, logger)
    set_seed(args.seed)
    log(f"Seed set to: {args.seed}")

    log(f"Run Name: {run_name}")
    log(f"Logs saved to: {log_file}")
    log(f"Models will be saved to: {models_dir}")
    log_arguments(args, logger)

    folds = list(range(5)) if args.fold.lower() == "all" else [int(args.fold)]
    all_fold_metrics = []
    for f in folds:
        log(f"\n📂 Loading data for Fold {f}...")
        metrics = train_fold(args, f, logger, run_name, models_dir, probs_dir)
        if metrics:
            all_fold_metrics.append(metrics)

    if all_fold_metrics:
        aggregate_and_log_metrics(all_fold_metrics, logger)

if __name__ == "__main__":
    main()
