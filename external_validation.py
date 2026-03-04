"""
External inference for LUAD EGFR using:
1) Frozen encoder checkpoint from Encoder_Training.py
2) Trained MIL checkpoint from classical_internal_training_and_inference.py

Pipeline:
- Load external patch-level h5 features
- Encode patches with frozen front-end encoder
- Fuse multi-model embeddings (mean/concat)
- Run MIL inference on external test split
- Save per-slide predictions and summary metrics
"""

import argparse
import csv
import re
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch

from classical_internal_training_and_inference import (
    build_dataloader,
    evaluate,
    get_logger,
    h5py,
    load_frozen_encoder,
    load_raw_slide_features,
    load_selected_coord_filters,
    load_selected_patch_filters,
    make_dirs,
    parse_folds,
    read_fold_split,
    resolve_device,
    save_csv,
    set_seed,
    tqdm,
    encode_fused_slide,
    SingleStreamMILNet,
)


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_EXTERNAL_BASE = (
    "/mnt/storage1/WSI/PKG - CPTAC-LUAD-v13/trident_output/20x_224px_0px_overlap"
)
DEFAULT_VIRCHOW2_ROOT = f"{DEFAULT_EXTERNAL_BASE}/features_virchow2"
DEFAULT_LUNIT_VITS8_ROOT = f"{DEFAULT_EXTERNAL_BASE}/features_lunit-vits8"
DEFAULT_HOPTIMUS1_ROOT = f"{DEFAULT_EXTERNAL_BASE}/features_hoptimus1"
DEFAULT_EXTERNAL_SPLIT_DIR = str(PROJECT_ROOT / "labels" / "lung" / "external" / "taskA" / "EGFR")
DEFAULT_OUTPUT_ROOT = str(
    PROJECT_ROOT / "results" / "lung" / "Foundation_model_for_Foundation_models" / "external_validation"
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Run external inference with frozen encoder + trained MIL checkpoint."
    )

    p.add_argument("--encoder_checkpoint", type=str, required=True)
    p.add_argument(
        "--mil_checkpoint",
        type=str,
        default="",
        help="Single MIL checkpoint path. If set, this checkpoint is used for all selected folds.",
    )
    p.add_argument(
        "--mil_checkpoint_pattern",
        type=str,
        default="",
        help="MIL checkpoint pattern with {fold}, e.g. /path/to/model_fold{fold}.pt",
    )

    p.add_argument(
        "--active_models",
        type=str,
        default="auto",
        help="auto | from_ckpt | all | comma subset (e.g. virchow2,hoptimus1).",
    )
    p.add_argument(
        "--fusion",
        type=str,
        default="auto",
        choices=["auto", "mean", "concat"],
        help="Use MIL checkpoint fusion when auto.",
    )

    p.add_argument("--virchow2_root", type=str, default=DEFAULT_VIRCHOW2_ROOT)
    p.add_argument("--lunit_vits8_root", type=str, default=DEFAULT_LUNIT_VITS8_ROOT)
    p.add_argument("--hoptimus1_root", type=str, default=DEFAULT_HOPTIMUS1_ROOT)
    p.add_argument("--feature_key", type=str, default="features")
    p.add_argument(
        "--patch_ids_key",
        type=str,
        default="patch_ids",
        help="Dataset key for patch ids in h5 (used only when selected patch-id filtering is enabled).",
    )
    p.add_argument(
        "--selected_patch_ids_csv",
        type=str,
        default="",
        help=(
            "Optional CSV to restrict external inference to selected patches only. "
            "Supported columns: slide_id + patch_index (int) or slide_id + patch_id (string)."
        ),
    )
    p.add_argument(
        "--coords_key",
        type=str,
        default="coords",
        help="Dataset key for patch coordinates in h5 (used only when coord filtering is enabled).",
    )
    p.add_argument(
        "--selected_patch_coords_csv",
        type=str,
        default="",
        help=(
            "Optional CSV to restrict external inference to selected patches by coordinates. "
            "Supported columns: slide_id + (x,y) or (coord_x,coord_y)."
        ),
    )

    p.add_argument("--split_dir", type=str, default=DEFAULT_EXTERNAL_SPLIT_DIR)
    p.add_argument("--fold_filename_pattern", type=str, default="EGFR_split_5fold_fold{fold}.csv")
    p.add_argument("--folds", type=str, default="all", help="all or comma-separated folds")

    p.add_argument("--output_root", type=str, default=DEFAULT_OUTPUT_ROOT)
    p.add_argument(
        "--run_dir_name",
        type=str,
        default="auto",
        help="Subdirectory name under output_root. auto -> derive from encoder checkpoint setting + epoch.",
    )

    p.add_argument("--batch_size", type=int, default=2, help="Slides per MIL batch for inference.")
    p.add_argument("--num_workers", type=int, default=4)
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
        help="Enable mixed precision for MIL inference on CUDA.",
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


def resolve_mil_checkpoint_path(args: argparse.Namespace, fold: int) -> Path:
    if args.mil_checkpoint:
        path = Path(args.mil_checkpoint).expanduser().resolve()
    elif args.mil_checkpoint_pattern:
        path = Path(args.mil_checkpoint_pattern.format(fold=fold)).expanduser().resolve()
    else:
        raise ValueError("Either --mil_checkpoint or --mil_checkpoint_pattern must be provided.")
    if not path.exists():
        raise FileNotFoundError(f"MIL checkpoint not found: {path}")
    return path


def parse_active_models_for_encoder(user_arg: str, mil_ckpt: Dict) -> str:
    text = user_arg.strip().lower()
    if text != "auto":
        return user_arg
    ckpt_value = str(mil_ckpt.get("active_models", "")).strip()
    return ckpt_value if ckpt_value else "from_ckpt"


def parse_fusion_for_encoding(user_arg: str, mil_ckpt: Dict) -> str:
    if user_arg != "auto":
        return user_arg
    fusion = str(mil_ckpt.get("fusion", "mean")).strip().lower()
    if fusion not in {"mean", "concat"}:
        return "mean"
    return fusion


def load_mil_checkpoint(path: Path) -> Dict:
    ckpt = torch.load(path, map_location="cpu")
    if not isinstance(ckpt, dict) or "state_dict" not in ckpt:
        raise ValueError(f"Invalid MIL checkpoint format: {path}")
    return ckpt


def build_mil_model_from_ckpt(mil_ckpt: Dict, device: torch.device) -> SingleStreamMILNet:
    mil_input_dim = int(mil_ckpt.get("mil_input_dim", 0))
    if mil_input_dim <= 0:
        raise ValueError("MIL checkpoint missing valid 'mil_input_dim'.")

    model = SingleStreamMILNet(
        input_dim=mil_input_dim,
        compress_dim=int(mil_ckpt.get("compress_dim", 64)),
        mlp_hidden=mil_ckpt.get("mlp_hidden_dim", "0"),
        dropout=float(mil_ckpt.get("dropout", 0.0)),
        pooling=str(mil_ckpt.get("pooling", "gated")),
        attn_hidden_dim=int(mil_ckpt.get("attn_hidden_dim", 128)),
        attn_dropout=float(mil_ckpt.get("attn_dropout", 0.0)),
        attn_temperature=float(mil_ckpt.get("attn_temperature", 1.0)),
        self_attn_hidden_dim=int(mil_ckpt.get("self_attn_dim", 128)),
    ).to(device)

    model.load_state_dict(mil_ckpt["state_dict"], strict=True)
    model.eval()
    return model


def unique_preserve_order(items: Sequence[str]) -> List[str]:
    seen = set()
    out: List[str] = []
    for item in items:
        if item in seen:
            continue
        seen.add(item)
        out.append(item)
    return out


def infer_run_dir_name(encoder_checkpoint: str) -> str:
    ckpt_path = Path(encoder_checkpoint).expanduser().resolve()
    parent_name = ckpt_path.parent.name

    fold_match = re.match(r"^(.*)_fold\d+$", parent_name)
    setting_name = fold_match.group(1) if fold_match else parent_name

    epoch_match = re.match(r"^epoch(\d+)$", ckpt_path.stem.lower())
    if epoch_match:
        epoch_num = int(epoch_match.group(1))
        return f"{setting_name}_epoch{epoch_num}"

    return f"{setting_name}_{ckpt_path.stem}"


def main() -> None:
    if h5py is None:
        raise ImportError("h5py is required. Please install it (e.g., pip install h5py).")

    args = parse_args()
    set_seed(args.seed)
    device = resolve_device(args.device)

    folds = parse_folds(args.folds)
    if not folds:
        raise ValueError("No folds selected.")

    # Use first fold checkpoint to resolve auto settings.
    first_mil_path = resolve_mil_checkpoint_path(args, folds[0])
    first_mil_ckpt = load_mil_checkpoint(first_mil_path)
    active_models_arg = parse_active_models_for_encoder(args.active_models, first_mil_ckpt)
    fusion = parse_fusion_for_encoding(args.fusion, first_mil_ckpt)

    output_root = Path(args.output_root)
    run_dir_name = infer_run_dir_name(args.encoder_checkpoint) if args.run_dir_name == "auto" else args.run_dir_name
    out_dirs = make_dirs(output_root / run_dir_name)
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    log_path = out_dirs["logs"] / f"external_validation_{timestamp}.log"
    logger = get_logger(log_path)

    logger.info("Starting external validation")
    logger.info("device=%s", device)
    logger.info("encoder_checkpoint=%s", args.encoder_checkpoint)
    logger.info("output_run_dir=%s", out_dirs["root"])
    logger.info("active_models_arg=%s | fusion=%s", active_models_arg, fusion)
    if args.selected_patch_ids_csv and args.selected_patch_coords_csv:
        raise ValueError("Use only one of --selected_patch_ids_csv or --selected_patch_coords_csv.")
    selected_patch_index_map, selected_patch_id_map = load_selected_patch_filters(args.selected_patch_ids_csv)
    selected_patch_coord_map = load_selected_coord_filters(args.selected_patch_coords_csv)
    if args.selected_patch_ids_csv:
        logger.info(
            "Selected-patch filter enabled: %s | slides(index)=%d | slides(id)=%d | patch_ids_key=%s",
            str(Path(args.selected_patch_ids_csv).expanduser().resolve()),
            len(selected_patch_index_map),
            len(selected_patch_id_map),
            args.patch_ids_key,
        )
    if args.selected_patch_coords_csv:
        logger.info(
            "Selected-coord filter enabled: %s | slides(coords)=%d | coords_key=%s",
            str(Path(args.selected_patch_coords_csv).expanduser().resolve()),
            len(selected_patch_coord_map),
            args.coords_key,
        )

    roots = {
        "virchow2": Path(args.virchow2_root),
        "lunit_vits8": Path(args.lunit_vits8_root),
        "hoptimus1": Path(args.hoptimus1_root),
    }

    encoder, active_models, _, encoder_out_dim, _ = load_frozen_encoder(
        ckpt_path=args.encoder_checkpoint,
        active_models_arg=active_models_arg,
        device=device,
    )
    logger.info("Resolved encoder active_models=%s", ",".join(active_models))

    split_dir = Path(args.split_dir)
    fold_rows: Dict[int, List[Dict[str, object]]] = {}
    union_slide_ids: List[str] = []
    for fold in folds:
        csv_path = split_dir / args.fold_filename_pattern.format(fold=fold)
        rows = read_fold_split(csv_path)
        test_rows = rows["test"]
        if not test_rows:
            raise RuntimeError(f"Fold {fold}: no test rows in {csv_path}")
        fold_rows[fold] = test_rows
        union_slide_ids.extend([str(r["slide_id"]) for r in test_rows])

    union_slide_ids = unique_preserve_order(union_slide_ids)
    logger.info("Requested folds=%s | unique external slides=%d", folds, len(union_slide_ids))

    encoded_bags: Dict[str, torch.Tensor] = {}
    iterator = union_slide_ids
    if args.progress and tqdm is not None:
        iterator = tqdm(union_slide_ids, desc="Encoding external slides", dynamic_ncols=True)
    for idx, slide_id in enumerate(iterator, start=1):
        raw = load_raw_slide_features(
            slide_id=slide_id,
            roots=roots,
            active_models=active_models,
            feature_key=args.feature_key,
            patch_ids_key=args.patch_ids_key,
            coords_key=args.coords_key,
            selected_patch_index_map=selected_patch_index_map or None,
            selected_patch_id_map=selected_patch_id_map or None,
            selected_patch_coord_map=selected_patch_coord_map or None,
        )
        fused = encode_fused_slide(
            raw_arrays=raw,
            encoder=encoder,
            active_models=active_models,
            fusion=fusion,
            device=device,
            encode_batch_size=args.encode_batch_size,
            use_amp=args.encoder_amp,
        )
        encoded_bags[slide_id] = fused
        if tqdm is None and (idx % 25 == 0 or idx == len(union_slide_ids)):
            logger.info("Encoded %d/%d slides", idx, len(union_slide_ids))

    expected_dim = encoder_out_dim if fusion == "mean" else encoder_out_dim * len(active_models)
    logger.info("Resolved encoded MIL input_dim=%d", expected_dim)

    pin_memory = device.type == "cuda"
    fold_metrics_rows: List[Dict[str, object]] = []
    run_name = (
        f"external_from_{Path(args.encoder_checkpoint).stem}"
        f"_models{'-'.join(active_models)}_fuse{fusion}_{timestamp}"
    )

    for fold in folds:
        mil_ckpt_path = resolve_mil_checkpoint_path(args, fold)
        mil_ckpt = load_mil_checkpoint(mil_ckpt_path)
        model = build_mil_model_from_ckpt(mil_ckpt, device=device)

        mil_input_dim = int(mil_ckpt.get("mil_input_dim", 0))
        if mil_input_dim != expected_dim:
            raise ValueError(
                f"Fold {fold}: dimension mismatch between encoder output and MIL checkpoint. "
                f"encoder_dim={expected_dim}, mil_input_dim={mil_input_dim}, ckpt={mil_ckpt_path}"
            )

        loader = build_dataloader(
            rows=fold_rows[fold],
            encoded_bags=encoded_bags,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            shuffle=False,
            pin_memory=pin_memory,
        )
        unit_pos_weight = torch.tensor([1.0], dtype=torch.float32, device=device)
        metrics, preds = evaluate(
            model=model,
            loader=loader,
            device=device,
            pos_weight=unit_pos_weight,
            amp=(args.amp and device.type == "cuda"),
        )

        pred_path = out_dirs["predictions"] / f"{run_name}_fold{fold}_external_predictions.csv"
        save_csv(pred_path, preds, fieldnames=["slide_id", "label", "prob", "pred"])

        logger.info(
            "Fold %d external metrics: loss=%.4f acc=%.4f auroc=%.4f auprc=%.4f f1=%.4f | mil_ckpt=%s",
            fold,
            metrics["loss"],
            metrics["accuracy"],
            metrics["auroc"],
            metrics["auprc"],
            metrics["f1"],
            mil_ckpt_path,
        )

        fold_metrics_rows.append(
            {
                "fold": fold,
                "loss": metrics["loss"],
                "accuracy": metrics["accuracy"],
                "precision": metrics["precision"],
                "recall": metrics["recall"],
                "f1": metrics["f1"],
                "auroc": metrics["auroc"],
                "auprc": metrics["auprc"],
                "encoder_checkpoint": str(Path(args.encoder_checkpoint).resolve()),
                "mil_checkpoint": str(mil_ckpt_path),
                "active_models": ",".join(active_models),
                "fusion": fusion,
                "pred_path": str(pred_path),
                "timestamp": timestamp,
            }
        )

    fold_csv = out_dirs["summary"] / f"{run_name}_fold_external_metrics.csv"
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
            "encoder_checkpoint",
            "mil_checkpoint",
            "active_models",
            "fusion",
            "pred_path",
            "timestamp",
        ],
    )

    # Append mean/std summary.
    def metric_stats(key: str) -> Tuple[Optional[float], Optional[float]]:
        vals = [float(r[key]) for r in fold_metrics_rows if str(r[key]) != "nan"]
        if not vals:
            return None, None
        t = torch.tensor(vals, dtype=torch.float32)
        return float(t.mean().item()), float(t.std(unbiased=False).item())

    loss_mean, loss_std = metric_stats("loss")
    acc_mean, acc_std = metric_stats("accuracy")
    prec_mean, prec_std = metric_stats("precision")
    rec_mean, rec_std = metric_stats("recall")
    f1_mean, f1_std = metric_stats("f1")
    auroc_mean, auroc_std = metric_stats("auroc")
    auprc_mean, auprc_std = metric_stats("auprc")

    agg_row = {
        "run_name": run_name,
        "encoder_checkpoint": str(Path(args.encoder_checkpoint).resolve()),
        "active_models": ",".join(active_models),
        "fusion": fusion,
        "folds": ",".join(map(str, folds)),
        "mil_checkpoint": str(first_mil_path if args.mil_checkpoint else args.mil_checkpoint_pattern),
        "loss_mean": loss_mean,
        "loss_std": loss_std,
        "accuracy_mean": acc_mean,
        "accuracy_std": acc_std,
        "precision_mean": prec_mean,
        "precision_std": prec_std,
        "recall_mean": rec_mean,
        "recall_std": rec_std,
        "f1_mean": f1_mean,
        "f1_std": f1_std,
        "auroc_mean": auroc_mean,
        "auroc_std": auroc_std,
        "auprc_mean": auprc_mean,
        "auprc_std": auprc_std,
        "timestamp": timestamp,
        "fold_csv": str(fold_csv),
    }
    agg_csv = out_dirs["summary"] / "external_validation_summary.csv"
    write_header = not agg_csv.exists()
    with agg_csv.open("a", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(agg_row.keys()))
        if write_header:
            writer.writeheader()
        writer.writerow(agg_row)

    logger.info("Saved fold metrics CSV: %s", fold_csv)
    logger.info("Saved aggregate summary CSV: %s", agg_csv)
    logger.info("Done.")


if __name__ == "__main__":
    main()
