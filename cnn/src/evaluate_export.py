"""Evaluation, Grad-CAM, ONNX export, parity check, and frontend bundle helpers."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
import pandas as pd
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
    roc_curve,
)
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

SRC_DIR = Path(__file__).resolve().parent
CNN_DIR = SRC_DIR.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
if str(CNN_DIR) not in sys.path:
    sys.path.insert(0, str(CNN_DIR))

from data import (  # noqa: E402
    HiRISEDataset,
    IMAGE_SIZE,
    NORM_MEAN,
    NORM_STD,
    build_transforms,
    find_image_dir,
    load_class_weights,
    load_manifest,
    resolve_repo_root,
)
from model import MarsLensNet  # noqa: E402

DATASET_VERSION = "HiRISE v3.2"
DATASET_DOI = "10.5281/zenodo.4002935"

CLASS_DESCRIPTIONS: dict[str, str] = {
    "other": "General Martian regolith, plains, bedrock, or mixed terrain without a dominant named landmark.",
    "crater": "Circular impact depression with a raised rim and shadowed interior bowl.",
    "dark dune": "Low-albedo basaltic sand dune fields with sharp slip faces and wind-sculpted crests.",
    "slope streak": "Narrow, dark avalanche-like streaks formed by dry dust sliding down steep slopes.",
    "bright dune": "High-albedo transverse aeolian ridges and dust-mantled dune crests.",
    "impact ejecta": "Radial blanket of excavated debris and secondary rays surrounding a fresh impact crater.",
    "swiss cheese": "Flat-floored, steep-walled pits eroded into the south polar residual CO2 ice cap.",
    "spider": "Radial branching troughs (araneiform terrain) carved by seasonal CO2 gas jets.",
}


class MarsLensExportWrapper(nn.Module):
    """ONNX export wrapper returning both raw logits and probabilities."""

    def __init__(self, core: MarsLensNet) -> None:
        super().__init__()
        self.core = core
        self.mode = core.mode

    def forward(self, image: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        logits = self.core(image)
        if self.mode == "binary_crater":
            probs = torch.sigmoid(logits)
        else:
            probs = torch.softmax(logits, dim=1)
        return logits, probs


def load_trained_model(
    checkpoint_path: Path,
    device: torch.device,
) -> tuple[MarsLensNet, dict[str, Any]]:
    """Load MarsLensNet weights and metadata from cnn/artifacts/marslens.pt."""
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    mode = ckpt.get("mode", "multiclass")
    num_classes = int(ckpt.get("num_classes", 8))

    model = MarsLensNet(mode=mode, num_classes=num_classes, pretrained=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.float().to(device).eval()
    return model, ckpt


def get_test_context(
    repo_root: Path | None = None,
    dev_subset: bool = False,
    batch_size: int = 128,
    num_workers: int = 2,
) -> dict[str, Any]:
    """Load test DataFrame, Dataset, DataLoader, and ordered class metadata."""
    root = resolve_repo_root(repo_root)
    artifacts_dir = root / "cnn" / "artifacts"
    image_dir = find_image_dir(root / "data")

    history_path = artifacts_dir / "history.json"
    mode = "multiclass"
    if history_path.is_file():
        history_meta = json.loads(history_path.read_text(encoding="utf-8"))
        mode = history_meta.get("mode", "multiclass")

    df = load_manifest(artifacts_dir, dev_subset=dev_subset)
    test_df = df[df["split"] == "test"].reset_index(drop=True)

    _, _, id_to_name = load_class_weights(artifacts_dir, mode=mode)
    if mode == "binary_crater":
        class_names = ["other", "crater"]
        class_ids = [0, 1]
    else:
        class_ids = sorted(id_to_name.keys())
        class_names = [id_to_name[cid] for cid in class_ids]

    test_ds = HiRISEDataset(
        df=test_df,
        image_dir=image_dir,
        transform=build_transforms("test"),
        mode=mode,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )

    return {
        "repo_root": root,
        "artifacts_dir": artifacts_dir,
        "image_dir": image_dir,
        "mode": mode,
        "test_df": test_df,
        "test_ds": test_ds,
        "test_loader": test_loader,
        "class_ids": class_ids,
        "class_names": class_names,
    }


@torch.no_grad()
def run_test_inference(
    model: MarsLensNet,
    test_loader: DataLoader,
    device: torch.device,
) -> dict[str, np.ndarray]:
    """Run FP32 eval() inference over the entire held-out test split."""
    model.float().eval()
    all_logits: list[np.ndarray] = []
    all_probs: list[np.ndarray] = []
    all_targets: list[np.ndarray] = []

    for images, targets in test_loader:
        images = images.to(device, non_blocking=True)
        logits = model(images)
        if model.mode == "binary_crater":
            probs = torch.sigmoid(logits)
        else:
            probs = torch.softmax(logits, dim=1)

        all_logits.append(logits.cpu().numpy())
        all_probs.append(probs.cpu().numpy())
        all_targets.append(targets.numpy())

    logits_np = np.concatenate(all_logits, axis=0)
    probs_np = np.concatenate(all_probs, axis=0)
    targets_np = np.concatenate(all_targets, axis=0)

    if model.mode == "binary_crater":
        preds_np = (probs_np.squeeze(1) >= 0.5).astype(np.int64)
        targets_int = targets_np.astype(np.int64)
    else:
        preds_np = probs_np.argmax(axis=1).astype(np.int64)
        targets_int = targets_np.astype(np.int64)

    return {
        "logits": logits_np,
        "probs": probs_np,
        "targets": targets_int,
        "preds": preds_np,
    }


def compute_metrics_bundle(
    targets: np.ndarray,
    preds: np.ndarray,
    probs: np.ndarray,
    class_names: list[str],
    mode: str,
    trained_on: str,
) -> dict[str, Any]:
    """Compute accuracy, macro-F1, per-class metrics, confusion matrix, and ROC-AUC."""
    acc = float(accuracy_score(targets, preds))
    macro_f1 = float(f1_score(targets, preds, average="macro", zero_division=0))
    label_indices = list(range(len(class_names)))
    report_dict = classification_report(
        targets,
        preds,
        labels=label_indices,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    report_text = classification_report(
        targets,
        preds,
        labels=label_indices,
        target_names=class_names,
        digits=4,
        zero_division=0,
    )
    cm = confusion_matrix(targets, preds, labels=label_indices)

    per_class: dict[str, dict[str, Any]] = {}
    for name in class_names:
        entry = report_dict[name]
        per_class[name] = {
            "precision": round(float(entry["precision"]), 4),
            "recall": round(float(entry["recall"]), 4),
            "f1": round(float(entry["f1-score"]), 4),
            "support": int(entry["support"]),
        }

    roc_auc_per_class: dict[str, float] = {}
    if mode == "binary_crater":
        pos_probs = probs.squeeze(1)
        auc_val = float(roc_auc_score(targets, pos_probs))
        roc_auc_per_class["crater"] = round(auc_val, 4)
        fpr, tpr, _ = roc_curve(targets, pos_probs)
        roc_curve_data = {"fpr": fpr, "tpr": tpr, "auc": auc_val}
    else:
        for idx, name in enumerate(class_names):
            y_bin = (targets == idx).astype(np.int64)
            if y_bin.sum() > 0 and y_bin.sum() < len(y_bin):
                roc_auc_per_class[name] = round(float(roc_auc_score(y_bin, probs[:, idx])), 4)
        roc_curve_data = None

    metrics_json = {
        "accuracy": round(acc, 4),
        "macro_f1": round(macro_f1, 4),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
        "n_test": int(len(targets)),
        "dataset_version": DATASET_VERSION,
        "doi": DATASET_DOI,
        "trained_on": trained_on,
    }

    return {
        "metrics_json": metrics_json,
        "report_text": report_text,
        "cm": cm,
        "roc_auc_per_class": roc_auc_per_class,
        "roc_curve_data": roc_curve_data,
    }


def select_inspection_indices(
    targets: np.ndarray,
    preds: np.ndarray,
    probs: np.ndarray,
    mode: str,
    n_total: int = 12,
    seed: int = 42,
) -> list[int]:
    """Select 12 test indices: 6 correct, 4 misclassified, 2 low-confidence."""
    rng = np.random.default_rng(seed)
    confidences = probs.squeeze(1) if mode == "binary_crater" else probs.max(axis=1)
    if mode == "binary_crater":
        confidences = np.where(preds == 1, confidences, 1.0 - confidences)

    correct_idx = np.where(preds == targets)[0]
    wrong_idx = np.where(preds != targets)[0]

    # High-confidence correct (diverse classes when possible)
    picked: list[int] = []
    if len(correct_idx) > 0:
        high_conf_correct = correct_idx[confidences[correct_idx] >= 0.75]
        pool = high_conf_correct if len(high_conf_correct) >= 6 else correct_idx
        chosen = rng.choice(pool, size=min(6, len(pool)), replace=False)
        picked.extend(int(i) for i in chosen)

    # Misclassified cases
    if len(wrong_idx) > 0:
        # Sort wrong predictions by confidence descending so we inspect confident mistakes too
        wrong_sorted = wrong_idx[np.argsort(-confidences[wrong_idx])]
        top_wrong = wrong_sorted[: min(2, len(wrong_sorted))]
        picked.extend(int(i) for i in top_wrong)
        remaining_wrong = np.setdiff1d(wrong_idx, picked)
        if len(remaining_wrong) > 0:
            extra_wrong = rng.choice(
                remaining_wrong, size=min(2, len(remaining_wrong)), replace=False
            )
            picked.extend(int(i) for i in extra_wrong)

    # Low-confidence cases (closest to uncertainty)
    remaining = np.setdiff1d(np.arange(len(targets)), picked)
    if len(remaining) > 0 and len(picked) < n_total:
        low_order = remaining[np.argsort(confidences[remaining])]
        need = n_total - len(picked)
        picked.extend(int(i) for i in low_order[:need])

    return picked[:n_total]


class GradCAM:
    """Grad-CAM hook on the last convolutional block (model.features[-1])."""

    def __init__(self, model: MarsLensNet) -> None:
        self.model = model
        self.activations: torch.Tensor | None = None
        self.gradients: torch.Tensor | None = None

        target_layer = model.features[-1]
        self._fwd_handle = target_layer.register_forward_hook(self._save_activation)
        self._bwd_handle = target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, _module: nn.Module, _inp: Any, output: torch.Tensor) -> None:
        self.activations = output.detach()

    def _save_gradient(
        self, _module: nn.Module, _grad_inp: Any, grad_out: tuple[torch.Tensor, ...]
    ) -> None:
        self.gradients = grad_out[0].detach()

    def compute(
        self,
        image_tensor: torch.Tensor,
        target_class_idx: int | None = None,
    ) -> tuple[np.ndarray, int]:
        """Compute normalized [224, 224] Grad-CAM heatmap for a single [1, 3, 224, 224] tensor."""
        self.model.zero_grad(set_to_none=True)
        logits = self.model(image_tensor)

        if self.model.mode == "binary_crater":
            pred_cls = int((torch.sigmoid(logits[0, 0]) >= 0.5).item())
            score = logits[0, 0]
        else:
            pred_cls = int(logits.argmax(dim=1)[0].item())
            cls_idx = pred_cls if target_class_idx is None else target_class_idx
            score = logits[0, cls_idx]

        score.backward()

        assert self.activations is not None and self.gradients is not None
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)  # [1, C, 1, 1]
        cam = (weights * self.activations).sum(dim=1, keepdim=True)  # [1, 1, H, W]
        cam = torch.relu(cam)
        cam = torch.nn.functional.interpolate(
            cam, size=(IMAGE_SIZE, IMAGE_SIZE), mode="bilinear", align_corners=False
        )
        cam_np = cam.squeeze().cpu().numpy().astype(np.float32)
        max_val = float(cam_np.max())
        if max_val > 1e-8:
            cam_np = cam_np / max_val
        return cam_np, pred_cls

    def close(self) -> None:
        self._fwd_handle.remove()
        self._bwd_handle.remove()


def export_to_onnx(
    model: MarsLensNet,
    onnx_path: Path,
    opset_version: int = 17,
) -> float:
    """Export MarsLensNet (FP32) with logits & probs outputs to a single ONNX file."""
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    # Remove stale sidecar .data file if present from earlier exports
    sidecar = Path(str(onnx_path) + ".data")
    if sidecar.exists():
        sidecar.unlink()

    cpu_model = MarsLensNet(
        mode=model.mode,
        num_classes=model.out_dim if model.mode != "binary_crater" else 8,
        pretrained=False,
    )
    cpu_model.load_state_dict(model.state_dict())
    cpu_model.float().eval()

    wrapper = MarsLensExportWrapper(cpu_model).float().eval()
    dummy = torch.randn(1, 3, IMAGE_SIZE, IMAGE_SIZE, dtype=torch.float32)

    torch.onnx.export(
        wrapper,
        dummy,
        str(onnx_path),
        export_params=True,
        opset_version=opset_version,
        do_constant_folding=True,
        input_names=["image"],
        output_names=["logits", "probs"],
        dynamic_axes={
            "image": {0: "batch"},
            "logits": {0: "batch"},
            "probs": {0: "batch"},
        },
        dynamo=False,
    )

    onnx_model = onnx.load(str(onnx_path))
    onnx.checker.check_model(onnx_model)
    size_mb = onnx_path.stat().st_size / (1024 * 1024)
    return round(size_mb, 3)


@torch.no_grad()
def verify_onnx_parity(
    model: MarsLensNet,
    onnx_path: Path,
    test_ds: HiRISEDataset,
    n_samples: int = 200,
    tol: float = 1e-3,
) -> dict[str, float]:
    """Compare PyTorch FP32 probs vs ONNX Runtime CPU probs on n_samples test images."""
    n = min(n_samples, len(test_ds))
    tensors = torch.stack([test_ds[i][0] for i in range(n)], dim=0).float()

    cpu_model = MarsLensNet(
        mode=model.mode,
        num_classes=model.out_dim if model.mode != "binary_crater" else 8,
        pretrained=False,
    )
    cpu_model.load_state_dict(model.state_dict())
    cpu_model.float().eval()

    pt_logits = cpu_model(tensors)
    pt_probs = (
        torch.sigmoid(pt_logits)
        if model.mode == "binary_crater"
        else torch.softmax(pt_logits, dim=1)
    ).numpy()

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    ort_logits, ort_probs = sess.run(["logits", "probs"], {"image": tensors.numpy()})

    max_prob_diff = float(np.max(np.abs(pt_probs - ort_probs)))
    mean_prob_diff = float(np.mean(np.abs(pt_probs - ort_probs)))
    max_logit_diff = float(np.max(np.abs(pt_logits.numpy() - ort_logits)))

    if max_prob_diff >= tol:
        raise AssertionError(
            f"ONNX parity check FAILED: max_prob_diff={max_prob_diff:.6e} >= {tol}"
        )

    return {
        "n_samples": n,
        "max_prob_diff": max_prob_diff,
        "mean_prob_diff": mean_prob_diff,
        "max_logit_diff": max_logit_diff,
    }


def export_frontend_bundle(
    repo_root: Path,
    metrics_json: dict[str, Any],
    class_names: list[str],
    class_ids: list[int],
    mode: str,
    test_df: pd.DataFrame,
    image_dir: Path,
    probs: np.ndarray,
    preds: np.ndarray,
    targets: np.ndarray,
    per_class_count: int = 3,
    seed: int = 42,
) -> dict[str, Any]:
    """Write labels.json, metrics.json, and >=24 real 224x224 sample JPEGs + samples.json."""
    model_dir = repo_root / "frontend" / "public" / "model"
    samples_dir = repo_root / "frontend" / "public" / "samples"
    model_dir.mkdir(parents=True, exist_ok=True)
    samples_dir.mkdir(parents=True, exist_ok=True)

    labels_payload = {
        "classes": [
            {
                "id": cid,
                "name": cname,
                "description": CLASS_DESCRIPTIONS.get(
                    cname, f"HiRISE orbital landmark class: {cname}."
                ),
            }
            for cid, cname in zip(class_ids, class_names)
        ],
        "input_size": IMAGE_SIZE,
        "mean": NORM_MEAN,
        "std": NORM_STD,
        "mode": mode,
    }
    (model_dir / "labels.json").write_text(
        json.dumps(labels_payload, indent=2), encoding="utf-8"
    )
    (model_dir / "metrics.json").write_text(
        json.dumps(metrics_json, indent=2), encoding="utf-8"
    )

    # Remove old sample_*.jpg before writing fresh real test samples
    for old_jpg in samples_dir.glob("*.jpg"):
        old_jpg.unlink()

    rng = np.random.default_rng(seed)
    selected_indices: list[int] = []
    for cid in class_ids:
        cls_indices = np.where(targets == cid)[0]
        # Prefer 2 confident correct + 1 challenging/random sample per class when available
        cls_correct = cls_indices[preds[cls_indices] == targets[cls_indices]]
        cls_wrong = cls_indices[preds[cls_indices] != targets[cls_indices]]

        picked_for_cls: list[int] = []
        if len(cls_correct) > 0:
            take_c = min(max(1, per_class_count - (1 if len(cls_wrong) > 0 else 0)), len(cls_correct))
            chosen_c = rng.choice(cls_correct, size=take_c, replace=False)
            picked_for_cls.extend(int(i) for i in chosen_c)
        if len(cls_wrong) > 0 and len(picked_for_cls) < per_class_count:
            chosen_w = rng.choice(
                cls_wrong, size=min(per_class_count - len(picked_for_cls), len(cls_wrong)), replace=False
            )
            picked_for_cls.extend(int(i) for i in chosen_w)
        if len(picked_for_cls) < per_class_count:
            rem = np.setdiff1d(cls_indices, picked_for_cls)
            if len(rem) > 0:
                extra = rng.choice(rem, size=min(per_class_count - len(picked_for_cls), len(rem)), replace=False)
                picked_for_cls.extend(int(i) for i in extra)

        selected_indices.extend(picked_for_cls)

    samples_list: list[dict[str, Any]] = []
    for out_idx, test_idx in enumerate(selected_indices):
        row = test_df.iloc[test_idx]
        src_img_path = image_dir / str(row["filename"])
        out_name = f"sample_{out_idx:02d}.jpg"
        out_path = samples_dir / out_name

        with Image.open(src_img_path) as im:
            resized = im.convert("RGB").resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR)
            resized.save(out_path, format="JPEG", quality=92)

        row_probs = [round(float(p), 6) for p in probs[test_idx].tolist()]
        true_id = int(targets[test_idx])
        samples_list.append(
            {
                "id": f"hirise_test_{out_idx:02d}",
                "filename": out_name,
                "source_filename": str(row["filename"]),
                "path": f"/samples/{out_name}",
                "true_label": class_names[true_id],
                "true_id": true_id,
                "probs": row_probs,
            }
        )

    (samples_dir / "samples.json").write_text(
        json.dumps({"samples": samples_list}, indent=2), encoding="utf-8"
    )

    return {
        "n_samples": len(samples_list),
        "model_dir": str(model_dir),
        "samples_dir": str(samples_dir),
    }


def current_utc_iso() -> str:
    return datetime.now(timezone.utc).isoformat()
