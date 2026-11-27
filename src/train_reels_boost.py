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

from train_omni_pro import (
    GatedResidualFusionHead,
    collect_extra_folders,
    extract_features_sequentially,
    load_manifest_rows,
    set_seed,
)


def compute_pos_weight(y: np.ndarray, max_weight: float = 4.0) -> float:
    pos = float((y == 1).sum())
    neg = float((y == 0).sum())
    if pos <= 0.0 or neg <= 0.0:
        return 1.0
    raw = neg / pos
    return float(max(0.5, min(max_weight, raw)))


def tune_threshold_fake_aware(y_true: np.ndarray, probs: np.ndarray) -> float:
    best_t = 0.50
    best_score = -1.0
    for t in np.linspace(0.20, 0.75, 56):
        preds = (probs >= t).astype(int)
        acc = accuracy_score(y_true, preds)
        f1 = f1_score(y_true, preds, zero_division=0)
        score = 0.45 * acc + 0.55 * f1
        if score > best_score:
            best_score = score
            best_t = float(t)
    return best_t


def train_head(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    epochs: int,
    batch_size: int,
    lr: float,
    pos_weight_val: float,
    dev: torch.device,
    use_cuda: bool,
) -> GatedResidualFusionHead:
    head = GatedResidualFusionHead(x_tr.shape[1]).to(dev)
    loader = DataLoader(
        TensorDataset(torch.from_numpy(x_tr), torch.from_numpy(y_tr)),
        batch_size=max(1, min(batch_size, len(y_tr))),
        shuffle=True,
    )
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=2.5e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))
    pw = torch.tensor([pos_weight_val], dtype=torch.float32, device=dev)
    crit = nn.BCEWithLogitsLoss(pos_weight=pw)

    for _ in range(epochs):
        head.train()
        for xb, yb in loader:
            xb = xb.to(dev, non_blocking=True)
            yb = yb.to(dev, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda" if use_cuda else "cpu", enabled=use_cuda):
                loss = crit(head(xb), yb)
            loss.backward()
            opt.step()
        sched.step()

    return head


def main():
    parser = argparse.ArgumentParser(description="Train multimodal detector including saved fake clips in data/reels_ai_set.")
    parser.add_argument("--base-manifest", type=str, default="data/combined_img_manifest.csv")
    parser.add_argument("--fallback-manifest", type=str, default="data/omni_manifest.csv")
    parser.add_argument("--reels-dir", type=str, default="data/reels_ai_set")
    parser.add_argument("--manifest-out", type=str, default="data/reels_boost_manifest.csv")
    parser.add_argument("--cache-path", type=str, default="data/embeddings_reels_boost_cache.npz")
    parser.add_argument(
        "--vision-models",
        nargs="+",
        default=["vit_base_patch14_dinov2.lvd142m", "swin_base_patch4_window7_224.ms_in22k_ft_in1k"],
    )
    parser.add_argument(
        "--audio-models",
        nargs="+",
        default=["facebook/wav2vec2-base", "facebook/hubert-base-ls960"],
    )
    parser.add_argument("--img-size", type=int, default=224)
    parser.add_argument("--max-frames", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=45)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--lr", type=float, default=4e-4)
    parser.add_argument("--max-pos-weight", type=float, default=3.5)
    parser.add_argument("--out-ckpt", type=str, default="models/omni_reels_all_in.pt")
    args = parser.parse_args()

    set_seed(42)
    use_cuda = torch.cuda.is_available()
    dev = torch.device("cuda" if use_cuda else "cpu")
    print(f"Device: {dev} | AMP: {use_cuda}", flush=True)

    base_path = args.base_manifest if os.path.exists(args.base_manifest) else args.fallback_manifest
    items = load_manifest_rows(base_path)
    seen = {p for p, _, _ in items}

    extra_items = collect_extra_folders([args.reels_dir])
    added_fake = 0
    added_real = 0
    for p, m, lbl in extra_items:
        if p not in seen:
            seen.add(p)
            items.append((p, m, lbl))
            if lbl == 1:
                added_fake += 1
            else:
                added_real += 1

    print(f"Base manifest: {base_path} | Added from {args.reels_dir}: fake={added_fake}, real={added_real}", flush=True)
    if len(items) < 10:
        print(f"Not enough samples ({len(items)}).", flush=True)
        return

    os.makedirs(os.path.dirname(args.manifest_out), exist_ok=True)
    with open(args.manifest_out, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["filepath", "modality", "label"])
        w.writerows(items)
    print(f"Saved manifest ({len(items)} rows) -> {args.manifest_out}", flush=True)

    x_all, y_all = extract_features_sequentially(
        items, args.vision_models, args.audio_models, args.img_size, args.max_frames, dev, use_cuda
    )
    os.makedirs(os.path.dirname(args.cache_path), exist_ok=True)
    np.savez_compressed(args.cache_path, x_all=x_all, y_all=y_all)

    classes, counts = np.unique(y_all.astype(int), return_counts=True)
    if len(classes) < 2 or min(counts) < 2:
        print("Need at least 2 real and 2 fake samples.", flush=True)
        return

    pw_val = compute_pos_weight(y_all.astype(int), max_weight=args.max_pos_weight)
    print(f"Class counts: {dict(zip(classes.tolist(), counts.tolist()))} | pos_weight={pw_val:.2f}", flush=True)

    n_splits = min(5, int(min(counts)))
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    oof_probs = np.zeros(len(y_all), dtype=np.float32)

    for fold, (tr_idx, va_idx) in enumerate(skf.split(x_all, y_all.astype(int)), start=1):
        head = train_head(
            x_all[tr_idx], y_all[tr_idx], args.epochs, args.batch_size, args.lr, pw_val, dev, use_cuda
        )
        head.eval()
        with torch.no_grad(), torch.amp.autocast("cuda" if use_cuda else "cpu", enabled=use_cuda):
            oof_probs[va_idx] = torch.sigmoid(head(torch.from_numpy(x_all[va_idx]).to(dev))).float().cpu().numpy()
        print(f"Fold {fold}/{n_splits} Acc (@0.50): {accuracy_score(y_all[va_idx].astype(int), oof_probs[va_idx] >= 0.5) * 100:.2f}%", flush=True)

    best_thresh = tune_threshold_fake_aware(y_all.astype(int), oof_probs)
    cv_acc = float(accuracy_score(y_all.astype(int), oof_probs >= best_thresh))
    cv_auc = float(roc_auc_score(y_all.astype(int), oof_probs))
    print(f"OOF Acc (@{best_thresh:.2f}): {cv_acc * 100:.2f}% | OOF AUC: {cv_auc:.4f}", flush=True)

    final_head = train_head(
        x_all, y_all, args.epochs, args.batch_size, args.lr, pw_val, dev, use_cuda
    )

    out_dir = os.path.dirname(args.out_ckpt)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    torch.save(
        {
            "head_state_dict": {k: v.cpu() for k, v in final_head.state_dict().items()},
            "in_dim": int(x_all.shape[1]),
            "vision_models": args.vision_models,
            "audio_models": args.audio_models,
            "img_size": args.img_size,
            "max_frames": args.max_frames,
            "best_threshold": best_thresh,
            "cv_acc": cv_acc,
            "cv_auc": cv_auc,
        },
        args.out_ckpt,
    )
    print(f"Saved checkpoint -> '{args.out_ckpt}' (threshold={best_thresh:.2f})", flush=True)


if __name__ == "__main__":
    main()