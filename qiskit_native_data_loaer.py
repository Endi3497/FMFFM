import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_LOCAL_FEATURE_ROOT = str(
    PROJECT_ROOT / "UNI_Feature" / "Lung_16" / "internal" / "features_UNI"
)
DEFAULT_GLOBAL_FEATURE_ROOT = str(
    PROJECT_ROOT / "UNI_Feature" / "Lung_16" / "internal" / "features_UNI_global"
)
DEFAULT_LABEL_ROOT = str(PROJECT_ROOT / "labels" / "lung" / "internal")


def _extract_feature_array(npz_obj):
    """
    Helper to pull the feature array from a loaded npz object.
    Supports several common keys used in the project exports.
    """
    for key in ("features", "features.npy", "arr_0", "pair_feats"):
        if key in npz_obj:
            return npz_obj[key]
    # Fall back to the first key if no known key was found
    first_key = list(npz_obj.keys())[0]
    return npz_obj[first_key]


class QuantumPathologyDatasetETE(Dataset):
    """
    End-to-end Quantum Pathology MIL Dataset.

    Loads paired local/global UNI features, concatenates them along the
    feature dimension (e.g., [P, 1012] + [P, 1012] -> [P, 2048]), and
    leaves dimensionality reduction to the model.
    """

    def __init__(
        self,
        label_name,
        fold,
        split="train",
        task="taskA",
        local_feature_root=DEFAULT_LOCAL_FEATURE_ROOT,
        global_feature_root=DEFAULT_GLOBAL_FEATURE_ROOT,
        label_root=DEFAULT_LABEL_ROOT,
        target_patches=16,
    ):
        self.label_name = label_name
        self.fold = fold
        self.split = split
        self.task = task
        self.local_feature_root = local_feature_root
        self.global_feature_root = global_feature_root
        self.label_root = label_root
        self.target_patches = target_patches

        self.label_file = os.path.join(
            label_root, task, label_name, f"{label_name}_split_5fold_fold{fold}.csv"
        )

        if not os.path.exists(self.label_file):
            raise FileNotFoundError(f"Label file not found: {self.label_file}")

        self.label_df = pd.read_csv(self.label_file)
        self.label_df = self.label_df[self.label_df["split"] == split].reset_index(drop=True)
        print(f"✅ Loaded {len(self.label_df)} samples for {split} split (Label: {label_name}, Fold: {fold})")

        self._cached_shape = None
        self._verify_data_files()

    def _verify_data_files(self):
        """
        Verify that paired local/global npz files exist and have the expected
        patch count; drop missing or mismatched entries.
        """
        missing = []
        bad_patch = []
        for _, row in self.label_df.iterrows():
            slide_id = row["slide_id"]
            local_path = os.path.join(self.local_feature_root, f"{slide_id}.npz")
            global_path = os.path.join(self.global_feature_root, f"{slide_id}.npz")
            if not (os.path.exists(local_path) and os.path.exists(global_path)):
                missing.append(slide_id)
                continue
            try:
                with np.load(local_path, allow_pickle=False) as local_npz, np.load(
                    global_path, allow_pickle=False
                ) as global_npz:
                    local_feats = _extract_feature_array(local_npz)
                    global_feats = _extract_feature_array(global_npz)
                if (
                    local_feats.shape[0] != global_feats.shape[0]
                    or local_feats.shape[0] != self.target_patches
                ):
                    bad_patch.append(slide_id)
            except Exception:
                missing.append(slide_id)

        if missing:
            print(f"⚠️  Warning: {len(missing)} missing feature pairs for split={self.split}")
            self.label_df = self.label_df[~self.label_df["slide_id"].isin(missing)].reset_index(drop=True)
            print(f"   Remaining samples after filtering: {len(self.label_df)}")
        if bad_patch:
            print(
                f"⚠️  Warning: {len(bad_patch)} samples have patch count != {self.target_patches}; they will be dropped."
            )
            self.label_df = self.label_df[~self.label_df["slide_id"].isin(bad_patch)].reset_index(drop=True)
            print(f"   Remaining samples after filtering: {len(self.label_df)}")

    def _load_feature_pair(self, slide_id):
        """Load and concatenate local/global features for a single slide."""
        local_path = os.path.join(self.local_feature_root, f"{slide_id}.npz")
        global_path = os.path.join(self.global_feature_root, f"{slide_id}.npz")

        if not os.path.exists(local_path):
            raise FileNotFoundError(f"Local feature file missing: {local_path}")
        if not os.path.exists(global_path):
            raise FileNotFoundError(f"Global feature file missing: {global_path}")

        with np.load(local_path, allow_pickle=False) as local_npz, np.load(global_path, allow_pickle=False) as global_npz:
            local_feats = _extract_feature_array(local_npz)
            global_feats = _extract_feature_array(global_npz)

        if local_feats.shape[0] != global_feats.shape[0]:
            raise ValueError(
                f"Patch count mismatch for {slide_id}: "
                f"local {local_feats.shape[0]} vs global {global_feats.shape[0]}"
            )

        combined = np.concatenate([local_feats, global_feats], axis=-1)
        if self._cached_shape is None:
            self._cached_shape = combined.shape
        return combined

    def __len__(self):
        return len(self.label_df)

    def __getitem__(self, idx):
        row = self.label_df.iloc[idx]
        slide_id = row["slide_id"]
        label = int(row["label"])

        combined = self._load_feature_pair(slide_id)
        features = torch.from_numpy(combined).float()
        return features, label, slide_id

    def peek_shape(self):
        """
        Return cached feature shape as (num_patches, feature_dim), loading one
        sample if needed.
        """
        if self._cached_shape is None and len(self.label_df) > 0:
            _ = self[0]
        return self._cached_shape


def get_dataloaders_ete(
    label_name,
    fold,
    batch_size=1,
    num_workers=0,
    task="taskA",
    local_feature_root=DEFAULT_LOCAL_FEATURE_ROOT,
    global_feature_root=DEFAULT_GLOBAL_FEATURE_ROOT,
    label_root=DEFAULT_LABEL_ROOT,
    target_patches=16,
):
    """Create train/val/test dataloaders that yield raw concatenated features."""
    train_dataset = QuantumPathologyDatasetETE(
        label_name=label_name,
        fold=fold,
        split="train",
        task=task,
        local_feature_root=local_feature_root,
        global_feature_root=global_feature_root,
        label_root=label_root,
        target_patches=target_patches,
    )

    val_dataset = QuantumPathologyDatasetETE(
        label_name=label_name,
        fold=fold,
        split="val",
        task=task,
        local_feature_root=local_feature_root,
        global_feature_root=global_feature_root,
        label_root=label_root,
        target_patches=target_patches,
    )

    test_dataset = QuantumPathologyDatasetETE(
        label_name=label_name,
        fold=fold,
        split="test",
        task=task,
        local_feature_root=local_feature_root,
        global_feature_root=global_feature_root,
        label_root=label_root,
        target_patches=target_patches,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )

    return train_loader, val_loader, test_loader
