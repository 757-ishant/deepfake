import argparse
import csv
import os
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from train_omni_pro import GatedResidualFusionHead, set_seed


def build_sample_weights(manifest_path: str, n_samples: int, reels_dir: str, custom_weight: float) -> np.ndarray:
    weights = np.ones(n_samples, dtype=np.float32)
    p = Path(manifest_path)
    if not p.exists():
        return weights

    reels_norm = str(Path(reels_dir)).replace("/", "\\").lower().rstrip("\\")
    with open(p, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    limit = min(len(rows), n_samples)
    for idx in range(limit):
        fp = str(rows[idx].get("filepath", "")).replace("/", "\\").lower()
        if reels_norm and reels_norm in fp:
            weights[idx] = float(custom_weight)
    return weights


def fit_weighted_head(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    w_tr: np.ndarray,
    epochs: int,
    batch_size: int,
    lr: float,
    dev: torch.device,
    use_cuda: bool,
) -> GatedResidualFusionHead:
    head = GatedResidualFusionHead(x_tr.shape[1]).to(dev)
    loader = DataLoader(
        TensorDataset(
            torch.from_numpy(x_tr.astype(np.float32)),
            torch.from_numpy(y_tr.astype(np.float32)),
            torch.from_numpy(w_tr.astype(np.float32)),
        ),
        batch_size=max(1, min(batch_size, len(y_tr))),
        shuffle=True,
    )
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=2.5e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))
    crit = nn.BCEWithLogitsLoss(reduction="none")

    for _ in range(epochs):
        head.train()
        for xb, yb, wb in loader:
            xb = xb.to(dev, non_blocking=True)
            yb = yb.to(dev, non_blocking=True)
            wb = wb.to(dev, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda" if use_cuda else "cpu", enabled=use_cuda):
                per_item = crit(head(xb), yb)
                loss = (per_item * wb).mean()
            loss.backward()
            opt.step()
        sched.step()

    return head


def main():
    parser = argparse.ArgumentParser(description="Fast head-only weighted training from cached embeddings.")
    parser.add_argument("--cache-path", type=str, default="data/embeddings_reels_boost_cache.npz")
    parser.add_argument("--manifest-path", type=str, default="data/reels_boost_manifest.csv")
    parser.add_argument("--reels-dir", type=str, default="data/reels_ai_set")
    parser.add_argument("--custom-weight", type=float, default=25.0)
    parser.add_argument("--threshold", type=float, default=0.45)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--lr", type=float, default=4e-4)
    parser.add_argument("--out-ckpt", type=str, default="models/omni_reels_weighted.pt")
    args = parser.parse_args()

    if not os.path.exists(args.cache_path):
        raise FileNotFoundError(f"Cache not found: {args.cache_path}")

    set_seed(42)
    use_cuda = torch.cuda.is_available()
    dev = torch.device("cuda" if use_cuda else "cpu")

    data = np.load(args.cache_path)
    x_all = data["x_all"].astype(np.float32)
    y_all = data["y_all"].astype(np.float32)
    w_all = build_sample_weights(args.manifest_path, len(y_all), args.reels_dir, args.custom_weight)

    boosted_count = int((w_all > 1.0).sum())
    print(f"Loaded cache: {x_all.shape} | Weighted custom rows: {boosted_count} (weight={args.custom_weight})", flush=True)

    classes, counts = np.unique(y_all.astype(int), return_counts=True)
    n_splits = min(5, int(min(counts)))
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    oof_probs = np.zeros(len(y_all), dtype=np.float32)

    for fold, (tr_idx, va_idx) in enumerate(skf.split(x_all, y_all.astype(int)), start=1):
        head = fit_weighted_head(
            x_all[tr_idx], y_all[tr_idx], w_all[tr_idx], args.epochs, args.batch_size, args.lr, dev, use_cuda
        )
        head.eval()
        with torch.no_grad(), torch.amp.autocast("cuda" if use_cuda else "cpu", enabled=use_cuda):
            oof_probs[va_idx] = torch.sigmoid(head(torch.from_numpy(x_all[va_idx]).to(dev))).float().cpu().numpy()
        f_acc = accuracy_score(y_all[va_idx].astype(int), oof_probs[va_idx] >= args.threshold) * 100.0
        print(f"Fold {fold}/{n_splits} Acc (@{args.threshold:.2f}): {f_acc:.2f}%", flush=True)

    cv_acc = float(accuracy_score(y_all.astype(int), oof_probs >= args.threshold))
    cv_f1 = float(f1_score(y_all.astype(int), oof_probs >= args.threshold, zero_division=0))
    cv_auc = float(roc_auc_score(y_all.astype(int), oof_probs))
    print(f"Weighted OOF Acc (@{args.threshold:.2f}): {cv_acc * 100:.2f}% | F1: {cv_f1:.4f} | AUC: {cv_auc:.4f}", flush=True)

    final_head = fit_weighted_head(x_all, y_all, w_all, args.epochs, args.batch_size, args.lr, dev, use_cuda)

    out_dir = os.path.dirname(args.out_ckpt)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    torch.save(
        {
            "head_state_dict": {k: v.cpu() for k, v in final_head.state_dict().items()},
            "in_dim": int(x_all.shape[1]),
            "vision_models": ["vit_base_patch14_dinov2.lvd142m", "swin_base_patch4_window7_224.ms_in22k_ft_in1k"],
            "audio_models": ["facebook/wav2vec2-base", "facebook/hubert-base-ls960"],
            "img_size": 224,
            "max_frames": 16,
            "best_threshold": float(args.threshold),
            "cv_acc": cv_acc,
            "cv_auc": cv_auc,
        },
        args.out_ckpt,
    )
    print(f"Saved weighted checkpoint -> '{args.out_ckpt}' (threshold={args.threshold:.2f})", flush=True)


if __name__ == "__main__":
    main()