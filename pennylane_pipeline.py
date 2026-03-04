"""
Batch runner for internal training + external validation using the PennyLane model.

동작 개요
1) 지정된 하이퍼파라미터로 pennylane_main.py를 레이블별 순차 실행 (fold all).
2) 완료 후 생성된 체크포인트/로그를 찾아 내부 테스트 AUROC/ACC를 파싱.
3) 같은 모델 prefix로 pennylane_external_validation.py를 실행해 외부 AUROC/ACC를 읽음.
4) 라벨별 결과를 하나의 CSV로 저장.

주의: 실제 학습/검증을 실행하므로 시간이 오래 걸립니다.
"""

import argparse
import glob
import os
import re
import subprocess
import sys
import time
import signal
import statistics as stats
import concurrent.futures
import threading
import shlex
import atexit
from pathlib import Path

import pandas as pd


DEFAULT_LABELS = []
DEFAULT_INTERNAL_ROOT = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_INTERNAL_LABEL_ROOT = str(PROJECT_ROOT / "labels" / "lung" / "internal")
DEFAULT_EXTERNAL_LABEL_ROOT = str(PROJECT_ROOT / "labels" / "lung" / "external")
DEFAULT_VARIANT = 16
VARIANT_CHOICES = (16, 32, 64)


def parse_args():
    ap = argparse.ArgumentParser(description="Batch train+external-validate all labels (PennyLane)")
    ap.add_argument("--labels", type=str, default="all", help="Comma-separated labels or 'all'")
    ap.add_argument("--tasks", type=str, default="all", help="Comma-separated tasks or 'all'")
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--num_qubits", type=int, default=7)
    ap.add_argument("--mlp_hidden_dim", type=int, default=0)
    ap.add_argument("--cls_hidden_dim", type=int, default=0)
    ap.add_argument("--vqc_layers", type=int, default=6)
    ap.add_argument("--attn_activation", type=str, default="sigmoid", choices=["softmax", "sigmoid"], help="Attention activation (softmax|sigmoid)")
    ap.add_argument("--compressor", type=str, default="mlp", choices=["mlp"])
    ap.add_argument("--num_threads", type=int, default=4)
    ap.add_argument("--device", type=str, default="cpu")
    ap.add_argument(
        "--variant",
        type=int,
        default=DEFAULT_VARIANT,
        choices=VARIANT_CHOICES,
        help="UNI_Feature variant: 16/32/64 patches -> Lung_<variant> & results/lung_<variant>.",
    )
    ap.add_argument(
        "--uni_version",
        type=str,
        default="UNI1",
        choices=["UNI1", "UNI2"],
        help="When variant=16, choose UNI feature/output set: UNI1 -> Lung_16/results/lung_16, UNI2 -> Lung_16_UNI2/results/lung_16_UNI2. Ignored for other variants unless feature/results roots are manually set.",
    )
    ap.add_argument(
        "--feature_root",
        type=str,
        default=None,
        help="Override base UNI_Feature root (default: derived from variant, e.g., .../UNI_Feature/Lung_32).",
    )
    ap.add_argument(
        "--results_root",
        type=str,
        default=None,
        help="Override base results root for PennyLane (default: .../results/lung_<variant>/pennylane).",
    )
    ap.add_argument("--num_patches", type=int, default=None, help="Patches per slide; defaults to variant (16/32/64).")
    ap.add_argument("--internal_local_feature_root", type=str, default=None, help="Internal local UNI features path.")
    ap.add_argument("--internal_global_feature_root", type=str, default=None, help="Internal global UNI features path.")
    ap.add_argument("--external_local_feature_root", type=str, default=None, help="External local UNI features path.")
    ap.add_argument("--external_global_feature_root", type=str, default=None, help="External global UNI features path.")
    ap.add_argument("--internal_root", type=str, default=DEFAULT_INTERNAL_ROOT, help="Working dir containing pennylane_main.py")
    ap.add_argument(
        "--internal_label_root",
        type=str,
        default=DEFAULT_INTERNAL_LABEL_ROOT,
        help="Root containing internal label folders",
    )
    ap.add_argument(
        "--external_label_root",
        type=str,
        default=DEFAULT_EXTERNAL_LABEL_ROOT,
        help="Root containing external label folders",
    )
    ap.add_argument(
        "--external_output_dir",
        type=str,
        default=None,
        help="Where external CSVs are written",
    )
    ap.add_argument(
        "--models_dir",
        type=str,
        default=None,
        help="Where model checkpoints are stored",
    )
    ap.add_argument(
        "--logs_dir",
        type=str,
        default=None,
        help="Where training logs are stored",
    )
    ap.add_argument(
        "--summary_dir",
        type=str,
        default=None,
        help="Directory to save combined summary CSV",
    )
    ap.add_argument("--summary_csv", type=str, default=None, help="Path to save combined summary CSV (overrides summary_dir)")
    ap.add_argument(
        "--label_chunks",
        type=int,
        default=1,
        help="Split labels into this many sequential batches (e.g., 2 means half-and-half)",
    )
    ap.add_argument(
        "--pause_between_chunks",
        type=int,
        default=0,
        help="Seconds to sleep between label batches to reduce load",
    )
    ap.add_argument(
        "--max_parallel",
        type=int,
        default=6,
        help="Maximum number of labels to process concurrently inside a batch",
    )
    return ap.parse_args()


_current_proc = None
_active_procs = set()
_active_lock = threading.Lock()


def _terminate_all():
    global _active_procs
    with _active_lock:
        procs = list(_active_procs)
    for proc in procs:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        except Exception:
            pass


def _install_signal_handlers():
    def handler(signum, frame):
        print(f"\n⚠️ Received signal {signum}, terminating child processes...")
        _terminate_all()
        sys.exit(1)

    signal.signal(signal.SIGINT, handler)
    signal.signal(signal.SIGTERM, handler)

# Ensure child processes are cleaned up on normal interpreter exit as well.
atexit.register(_terminate_all)


def run_cmd(cmd, cwd="."):
    """Run a command in its own process group; ensure cleanup on exit."""
    if isinstance(cmd, str):
        args = shlex.split(cmd)
        display = cmd
    else:
        args = [str(c) for c in cmd]
        display = " ".join(shlex.quote(a) for a in args)
    print(f"▶️ Running: {display}")
    proc = subprocess.Popen(args, cwd=cwd, start_new_session=True)
    with _active_lock:
        _active_procs.add(proc)
    ret = proc.wait()
    with _active_lock:
        _active_procs.discard(proc)
    if ret != 0:
        raise RuntimeError(f"Command failed ({ret}): {display}")


def latest_matching(path_pattern):
    files = glob.glob(path_pattern)
    if not files:
        return None
    return max(files, key=os.path.getmtime)


def parse_internal_metrics(log_path):
    # 기대 패턴: "Test metrics (fold X): ... auroc=0.8 ..."
    aurocs = []
    accs = []
    with open(log_path, "r") as f:
        for line in f:
            if "Test metrics" in line:
                m_acc = re.search(r"acc=([0-9.]+)", line)
                m_auroc = re.search(r"auroc=([0-9.]+)", line)
                if m_acc:
                    accs.append(float(m_acc.group(1)))
                if m_auroc:
                    aurocs.append(float(m_auroc.group(1)))
    acc_mean = sum(accs) / len(accs) if accs else float("nan")
    auroc_mean = sum(aurocs) / len(aurocs) if aurocs else float("nan")
    acc_std = stats.pstdev(accs) if len(accs) > 0 else float("nan")
    auroc_std = stats.pstdev(aurocs) if len(aurocs) > 0 else float("nan")
    return {
        "acc_mean": acc_mean,
        "acc_std": acc_std,
        "auroc_mean": auroc_mean,
        "auroc_std": auroc_std,
    }


def parse_external_metrics(task, label, model_prefix, output_dir):
    # external_validation은 f"{task}_{label}_{model_prefix}_{timestamp}_aggregated.csv" 저장
    pattern = os.path.join(output_dir, f"{task}_{label}_{model_prefix}_*_aggregated.csv")
    latest = latest_matching(pattern)
    if not latest:
        return {
            "acc_mean": float("nan"),
            "acc_std": float("nan"),
            "auroc_mean": float("nan"),
            "auroc_std": float("nan"),
            "path": None,
        }
    df = pd.read_csv(latest)
    if "auroc_mean" in df.columns:
        auroc = df["auroc_mean"].iloc[0]
        auroc_std = df["auroc_std"].iloc[0] if "auroc_std" in df.columns else float("nan")
        acc = df["accuracy_mean"].iloc[0] if "accuracy_mean" in df.columns else float("nan")
        acc_std = df["accuracy_std"].iloc[0] if "accuracy_std" in df.columns else float("nan")
    else:
        auroc = df.get("auroc", pd.Series([float("nan")])).iloc[0]
        auroc_std = float("nan")
        acc = df.get("accuracy", pd.Series([float("nan")])).iloc[0]
        acc_std = float("nan")
    return {
        "acc_mean": acc,
        "acc_std": acc_std,
        "auroc_mean": auroc,
        "auroc_std": auroc_std,
        "path": latest,
    }


def _default_metrics():
    return {
        "acc_mean": float("nan"),
        "acc_std": float("nan"),
        "auroc_mean": float("nan"),
        "auroc_std": float("nan"),
    }


def _apply_variant_defaults(args):
    uni_version = (args.uni_version or "UNI1").upper()
    if args.variant != 16 and uni_version == "UNI2":
        print("⚠️ UNI2 선택은 variant=16에서만 지원됩니다. 기본 경로를 사용합니다.")
        uni_version = "UNI1"

    if args.feature_root:
        feature_root = Path(args.feature_root)
    else:
        if args.variant == 16 and uni_version == "UNI2":
            feature_root = PROJECT_ROOT / "UNI_Feature" / "Lung_16_UNI2"
        else:
            feature_root = PROJECT_ROOT / "UNI_Feature" / f"Lung_{args.variant}"

    if args.results_root:
        results_root = Path(args.results_root)
    else:
        if args.variant == 16 and uni_version == "UNI2":
            results_root = PROJECT_ROOT / "results" / "lung_16_UNI2" / "pennylane"
        else:
            results_root = PROJECT_ROOT / "results" / f"lung_{args.variant}" / "pennylane"

    if args.num_patches is None:
        args.num_patches = args.variant

    args.feature_root = str(feature_root)
    args.results_root = str(results_root)
    args.internal_local_feature_root = args.internal_local_feature_root or str(feature_root / "internal" / "features_UNI")
    args.internal_global_feature_root = args.internal_global_feature_root or str(feature_root / "internal" / "features_UNI_global")
    args.external_local_feature_root = args.external_local_feature_root or str(feature_root / "external" / "features_UNI")
    args.external_global_feature_root = args.external_global_feature_root or str(feature_root / "external" / "features_UNI_global")
    args.models_dir = args.models_dir or str(results_root / "models")
    args.logs_dir = args.logs_dir or str(results_root / "internal_logs")
    args.external_output_dir = args.external_output_dir or str(results_root / "external")
    args.summary_dir = args.summary_dir or str(results_root / "summary")
    args.uni_version = uni_version

    return args


def run_single_label(task, label, args):
    print(f"\n{'='*80}\n🏁 Task: {task} | Label: {label}\n{'='*80}")
    train_cmd = [
        "python",
        "pennylane_main.py",
        "--task",
        task,
        "--label",
        label,
        "--batch_size",
        str(args.batch_size),
        "--lr",
        str(args.lr),
        "--num_qubits",
        str(args.num_qubits),
        "--vqc_layers",
        str(args.vqc_layers),
        "--attn_activation",
        args.attn_activation,
        "--mlp_hidden_dim",
        str(args.mlp_hidden_dim),
        "--cls_hidden_dim",
        str(args.cls_hidden_dim),
        "--compressor",
        args.compressor,
        "--num_threads",
        str(args.num_threads),
        "--num_patches",
        str(args.num_patches),
        "--local_feature_root",
        args.internal_local_feature_root,
        "--global_feature_root",
        args.internal_global_feature_root,
        "--label_root",
        args.internal_label_root,
        "--results_root",
        args.results_root,
        "--fold",
        "all",
    ]
    run_cmd(train_cmd, cwd=args.internal_root)

    pattern = os.path.join(
        args.models_dir,
        f"{task}_{label}_BS{args.batch_size}_LR{args.lr}_mlp{{{args.mlp_hidden_dim}_*}}_cls{{{args.cls_hidden_dim}_*}}_vqc{args.vqc_layers}_*_ete_fold0.pt",
    )
    latest_model = latest_matching(pattern)
    if not latest_model:
        print(f"⚠️ 모델을 찾지 못했습니다: {pattern}")
        return None
    prefix = os.path.basename(latest_model).replace("_fold0.pt", "")
    print(f"   ➡️ Using model prefix: {prefix}")

    log_pattern = os.path.join(args.logs_dir, f"{prefix}.log")
    log_path = latest_matching(log_pattern)
    int_metrics = parse_internal_metrics(log_path) if log_path else _default_metrics()

    external_label_dir = os.path.join(args.external_label_root, task, label)
    if not os.path.isdir(external_label_dir):
        print(f"   ⚠️ External label missing, skipping external validation: {external_label_dir}")
        ext_metrics = {**_default_metrics(), "path": None}
        return {
            "task": task,
            "label": label,
            "internal_acc_mean": int_metrics["acc_mean"],
            "internal_acc_std": int_metrics["acc_std"],
            "internal_auroc_mean": int_metrics["auroc_mean"],
            "internal_auroc_std": int_metrics["auroc_std"],
            "external_acc_mean": ext_metrics["acc_mean"],
            "external_acc_std": ext_metrics["acc_std"],
            "external_auroc_mean": ext_metrics["auroc_mean"],
            "external_auroc_std": ext_metrics["auroc_std"],
            "model_prefix": prefix,
            "external_csv": ext_metrics["path"],
        }

    ext_cmd = [
        "python",
        "pennylane_external_validation.py",
        "--task",
        task,
        "--label",
        label,
        "--model_prefix",
        prefix,
        "--batch_size",
        str(args.batch_size),
        "--device",
        args.device,
        "--num_qubits",
        str(args.num_qubits),
        "--vqc_layers",
        str(args.vqc_layers),
        "--attn_activation",
        args.attn_activation,
        "--mlp_hidden_dim",
        str(args.mlp_hidden_dim),
        "--cls_hidden_dim",
        str(args.cls_hidden_dim),
        "--compressor",
        args.compressor,
        "--model_dir",
        args.models_dir,
        "--output_dir",
        args.external_output_dir,
        "--results_root",
        args.results_root,
        "--num_patches",
        str(args.num_patches),
        "--local_feature_root",
        args.external_local_feature_root,
        "--global_feature_root",
        args.external_global_feature_root,
        "--label_root",
        args.external_label_root,
    ]
    run_cmd(ext_cmd, cwd=args.internal_root)
    ext_metrics = parse_external_metrics(task, label, prefix, args.external_output_dir)

    return {
        "task": task,
        "label": label,
        "internal_acc_mean": int_metrics["acc_mean"],
        "internal_acc_std": int_metrics["acc_std"],
        "internal_auroc_mean": int_metrics["auroc_mean"],
        "internal_auroc_std": int_metrics["auroc_std"],
        "external_acc_mean": ext_metrics["acc_mean"],
        "external_acc_std": ext_metrics["acc_std"],
        "external_auroc_mean": ext_metrics["auroc_mean"],
        "external_auroc_std": ext_metrics["auroc_std"],
        "model_prefix": prefix,
        "external_csv": ext_metrics["path"],
    }


def _list_tasks(label_root):
    if not os.path.isdir(label_root):
        return []
    return sorted([d.name for d in os.scandir(label_root) if d.is_dir()])


def _list_labels(label_root, task):
    task_dir = os.path.join(label_root, task)
    if not os.path.isdir(task_dir):
        return []
    return sorted([d.name for d in os.scandir(task_dir) if d.is_dir()])


def _chunk_labels(labels, num_chunks):
    if num_chunks <= 1:
        return [labels]
    size = max(1, (len(labels) + num_chunks - 1) // num_chunks)
    return [labels[i : i + size] for i in range(0, len(labels), size)]


def _build_summary_filename(args):
    lr_tag = str(args.lr).replace(".", "")
    lr_tag = lr_tag if lr_tag else "0"
    return (
        f"lr{lr_tag}_bs{args.batch_size}_mlp{args.mlp_hidden_dim}_cls{args.cls_hidden_dim}"
        f"_qubits{args.num_qubits}_vqc{args.vqc_layers}_L2.csv"
    )


def main():
    _install_signal_handlers()
    args = _apply_variant_defaults(parse_args())
    tasks = _list_tasks(args.internal_label_root) if args.tasks.lower() == "all" else [t.strip() for t in args.tasks.split(",") if t.strip()]
    if not tasks:
        print(f"⚠️ No tasks found under internal_label_root={args.internal_label_root}")
        return

    label_filter = None if args.labels.lower() == "all" else {l.strip() for l in args.labels.split(",") if l.strip()}
    task_label_pairs = []
    for task in tasks:
        available_labels = _list_labels(args.internal_label_root, task)
        selected = available_labels if label_filter is None else [l for l in available_labels if l in label_filter]
        for label in selected:
            task_label_pairs.append((task, label))

    if not task_label_pairs:
        print(f"⚠️ No labels found for tasks {tasks} under internal_label_root={args.internal_label_root}")
        return
    summary = []

    batches = _chunk_labels(task_label_pairs, args.label_chunks)

    for batch_idx, batch in enumerate(batches, start=1):
        print(f"\n{'#'*80}\n🏁 Label batch {batch_idx}/{len(batches)} ({len(batch)} labels)\n{'#'*80}")
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.max_parallel)) as executor:
            future_to_label = {executor.submit(run_single_label, task, label, args): (task, label) for task, label in batch}
            for future in concurrent.futures.as_completed(future_to_label):
                task, label = future_to_label[future]
                try:
                    result = future.result()
                    if result:
                        summary.append(result)
                except Exception as exc:
                    print(f"⚠️ Task {task} Label {label} failed with exception: {exc}")

        if batch_idx < len(batches) and args.pause_between_chunks > 0:
            print(f"\n⏸️  Sleeping {args.pause_between_chunks}s before next batch...")
            time.sleep(args.pause_between_chunks)

    if summary:
        out_dir = args.summary_dir if args.summary_csv is None else os.path.dirname(args.summary_csv) or "."
        os.makedirs(out_dir, exist_ok=True)
        default_name = _build_summary_filename(args)
        out_path = args.summary_csv or os.path.join(out_dir, default_name)
        df = pd.DataFrame(summary)
        if {"task", "label"}.issubset(df.columns):
            df = df.sort_values(by=["task", "label"]).reset_index(drop=True)
        df.to_csv(out_path, index=False)
        print(f"\n✅ Summary saved to: {out_path}")
    else:
        print("\n⚠️ No results to summarize.")


if __name__ == "__main__":
    main()
