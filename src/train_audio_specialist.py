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
    AUDIO_EXTS,
    AudioBackbone,
    GatedResidualFusionHead,
    collect_extra_folders,
    read_audio_16k,
    set_seed,
)


def encode_audio_files(
    file_rows: list[tuple[str, int]],
    audio_models: list[str],
    dev: torch.device,
    use_cuda: bool,
) -> tuple[np.ndarray, np.ndarray]:
    wavs: list[np.ndarray | None] = []
    valid_labels: list[int] = []
    for fp, lbl in file_rows:
        w = read_audio_16k(fp)
        if w is not None and len(w) > 1600:
            wavs.append(w)
            valid_labels.append(int(lbl))

    if not wavs:
        return np.zeros((0, 0), dtype=np.float32), np.zeros((0,), dtype=np.float32)

    blocks: list[np.ndarray] = []
    for an in audio_models:
        enc = AudioBackbone(an, dev=dev)
        feats = np.stack([enc.encode_temporal(w, use_cuda=use_cuda) for w in wavs], axis=0)
        blocks.append(feats)
        del enc
        if use_cuda:
            torch.cuda.empty_cache()

    x = np.concatenate(blocks, axis=1).astype(np.float32)
    y = np.array(valid_labels, dtype=np.float32)
    return x, y


def main():
    parser = argparse.ArgumentParser(description="Train dedicated audio-only deepfake head.")
    parser.add_argument("--cache-path", type=str, default="data/embeddings_reels_boost_cache.npz")
    parser.add_argument("--manifest-path", type=str, default="data/reels_boost_manifest.csv")
    parser.add_argument("--reels-dir", type=str, default="data/reels_ai_set")
    parser.add_argument("--audio-models", nargs="+", default=["facebook/wav2vec2-base", "facebook/hubert-base-ls960"])
    parser.add_argument("--vis-dim", type=int, default=5376)
    parser.add_argument("--aud-dim", type=int, default=4608)
    parser.add_argument("--custom-weight", type=float, default=20.0)
    parser.add_argument("--threshold", type=float, default=0.45)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--lr", type=float, default=4e-4)
    parser.add_argument("--out-ckpt", type=str, default="models/omni_audio_specialist.pt")
    args = parser.parse_args()

    set_seed(42)
    use_cuda = torch.cuda.is_available()
    dev = torch.device("cuda" if use_cuda else "cpu")

    x_list: list[np.ndarray] = []
    y_list: list[np.ndarray] = []
    w_list: list[np.ndarray] = []

    # 1. Reuse cached audio features from rows that actually had an audio track (has_aud flag at index -1 == 1.0)
    if os.path.exists(args.cache_path):
        cached = np.load(args.cache_path)
        x_cached = cached["x_all"].astype(np.float32)
        y_cached = cached["y_all"].astype(np.float32)
        has_aud_mask = x_cached[:, -1] > 0.5
        if has_aud_mask.any():
            x_aud_cached = x_cached[has_aud_mask, args.vis_dim : args.vis_dim + args.aud_dim]
            y_aud_cached = y_cached[has_aud_mask]
            x_list.append(x_aud_cached)
            y_list.append(y_aud_cached)
            w_list.append(np.ones(len(y_aud_cached), dtype=np.float32))
            print(f"Loaded {len(y_aud_cached)} audio-bearing rows from cache.", flush=True)

    # 2. Encode any new audio/video files in data/reels_ai_set (real & fake)
    extra_items = collect_extra_folders([args.reels_dir])
    extra_pairs = [(p, lbl) for p, _, lbl in extra_items]
    if extra_pairs:
        x_ext, y_ext = encode_audio_files(extra_pairs, args.audio_models, dev, use_cuda)
        if len(y_ext) > 0:
            x_list.append(x_ext)
            y_list.append(y_ext)
            w_list.append(np.full(len(y_ext), float(args.custom_weight), dtype=np.float32))
            print(f"Encoded {len(y_ext)} custom audio tracks from {args.reels_dir} (weight={args.custom_weight}).", flush=True)

    if not x_list:
        print("No audio samples found.", flush=True)
        return

    x_all = np.concatenate(x_list, axis=0)
    y_all = np.concatenate(y_list, axis=0)
    w_all = np.concatenate(w_list, axis=0)

    classes, counts = np.unique(y_all.astype(int), return_counts=True)
    if len(classes) < 2 or min(counts) < 2:
        print("Need at least 2 real and 2 fake audio tracks.", flush=True)
        return

    n_splits = min(5, int(min(counts)))
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    oof_probs = np.zeros(len(y_all), dtype=np.float32)

    for fold, (tr_idx, va_idx) in enumerate(skf.split(x_all, y_all.astype(int)), start=1):
        head = GatedResidualFusionHead(x_all.shape[1]).to(dev)
        loader = DataLoader(
            TensorDataset(
                torch.from_numpy(x_all[tr_idx]),
                torch.from_numpy(y_all[tr_idx]),
                torch.from_numpy(w_all[tr_idx]),
            ),
            batch_size=max(1, min(args.batch_size, len(tr_idx))),
            shuffle=True,
        )
        opt = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=2.5e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(args.epochs, 1))
        crit = nn.BCEWithLogitsLoss(reduction="none")

        for _ in range(args.epochs):
            head.train()
            for xb, yb, wb in loader:
                xb, yb, wb = xb.to(dev), yb.to(dev), wb.to(dev)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda" if use_cuda else "cpu", enabled=use_cuda):
                    loss = (crit(head(xb), yb) * wb).mean()
                loss.backward()
                opt.step()
            sched.step()

        head.eval()
        with torch.no_grad(), torch.amp.autocast("cuda" if use_cuda else "cpu", enabled=use_cuda):
            oof_probs[va_idx] = torch.sigmoid(head(torch.from_numpy(x_all[va_idx]).to(dev))).float().cpu().numpy()

    cv_acc = float(accuracy_score(y_all.astype(int), oof_probs >= args.threshold))
    cv_auc = float(roc_auc_score(y_all.astype(int), oof_probs))
    print(f"Audio Specialist OOF Acc (@{args.threshold:.2f}): {cv_acc * 100:.2f}% | AUC: {cv_auc:.4f}", flush=True)

    final_head = GatedResidualFusionHead(x_all.shape[1]).to(dev)
    full_loader = DataLoader(
        TensorDataset(torch.from_numpy(x_all), torch.from_numpy(y_all), torch.from_numpy(w_all)),
        batch_size=max(1, min(args.batch_size, len(y_all))),
        shuffle=True,
    )
    opt = torch.optim.AdamW(final_head.parameters(), lr=args.lr, weight_decay=2.5e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(args.epochs, 1))
    crit = nn.BCEWithLogitsLoss(reduction="none")
    for _ in range(args.epochs):
        final_head.train()
        for xb, yb, wb in full_loader:
            xb, yb, wb = xb.to(dev), yb.to(dev), wb.to(dev)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda" if use_cuda else "cpu", enabled=use_cuda):
                loss = (crit(final_head(xb), yb) * wb).mean()
            loss.backward()
            opt.step()
        sched.step()

    os.makedirs(os.path.dirname(args.out_ckpt), exist_ok=True)
    torch.save(
        {
            "head_state_dict": {k: v.cpu() for k, v in final_head.state_dict().items()},
            "in_dim": int(x_all.shape[1]),
            "audio_models": args.audio_models,
            "best_threshold": float(args.threshold),
            "cv_acc": cv_acc,
            "cv_auc": cv_auc,
        },
        args.out_ckpt,
    )
    print(f"Saved audio specialist checkpoint -> '{args.out_ckpt}'", flush=True)


if __name__ == "__main__":
    main()