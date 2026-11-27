import argparse
import os
from pathlib import Path
import random
import time

import cv2
import numpy as np
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from rtx4050_detector import CompactForensicNet, VIDEO_EXTS


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def collect_videos(data_dir: Path, skip_mp3_named: bool = True) -> list[tuple[str, int]]:
    items: list[tuple[str, int]] = []
    skipped = 0
    for label, sub in [(0, "real"), (1, "fake")]:
        folder = data_dir / sub
        if not folder.exists():
            continue
        for p in sorted(folder.rglob("*")):
            if not (p.is_file() and p.suffix.lower() in VIDEO_EXTS):
                continue
            if skip_mp3_named and ".mp3" in p.name.lower():
                skipped += 1
                continue
            items.append((str(p), label))
    if skipped > 0:
        print(f"Skipped {skipped} audio-named file(s) for video training.", flush=True)
    return items


def _sample_video_frames(file_path: str, max_frames: int = 16, max_reads: int = 80) -> np.ndarray:
    cap = cv2.VideoCapture(file_path)
    if not cap.isOpened():
        cap.release()
        return np.zeros((max_frames, 224, 224, 3), dtype=np.float32)

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frames = []

    if 0 < total < 30000:
        idxs = np.linspace(0, max(total - 1, 0), min(total, max_frames), dtype=int)
        for idx in idxs:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ok, bgr = cap.read()
            if ok and bgr is not None:
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                resized = cv2.resize(rgb, (224, 224), interpolation=cv2.INTER_AREA)
                frames.append(resized.astype(np.float32) / 255.0)

    if len(frames) < 2:
        cap.release()
        cap = cv2.VideoCapture(file_path)
        reads = 0
        while len(frames) < max_frames and reads < max_reads:
            ok, bgr = cap.read()
            reads += 1
            if not ok or bgr is None:
                break
            if reads % 2 == 1:
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                resized = cv2.resize(rgb, (224, 224), interpolation=cv2.INTER_AREA)
                frames.append(resized.astype(np.float32) / 255.0)

    cap.release()

    if not frames:
        return np.zeros((max_frames, 224, 224, 3), dtype=np.float32)

    arr = np.stack(frames, axis=0)
    n = arr.shape[0]
    if n == max_frames:
        return arr
    if n > max_frames:
        idxs = np.linspace(0, n - 1, max_frames, dtype=int)
        return arr[idxs]
    repeats = (max_frames + n - 1) // n
    return np.tile(arr, (repeats, 1, 1, 1))[:max_frames]


def extract_all_features(
    samples: list[tuple[str, int]],
    encoder: CompactForensicNet,
    dev: torch.device,
    use_cuda: bool,
    max_frames: int = 16,
) -> tuple[np.ndarray, np.ndarray]:
    x_list, y_list = [], []
    total = len(samples)
    for idx, (path, label) in enumerate(samples, start=1):
        t_item = time.time()
        print(f"[encode] {idx}/{total}: {Path(path).name} ...", flush=True)
        frames = _sample_video_frames(path, max_frames=max_frames)
        t_frames = torch.from_numpy(np.transpose(frames, (0, 3, 1, 2)).astype(np.float32)).to(dev)
        with torch.no_grad(), torch.amp.autocast("cuda" if use_cuda else "cpu", enabled=use_cuda):
            vis_vec = encoder.encode_frames(t_frames).float().cpu().numpy().astype(np.float32)
        x_list.append(vis_vec)
        y_list.append(float(label))
        print(f"    done in {time.time() - t_item:.1f}s", flush=True)
    return np.stack(x_list, axis=0), np.asarray(y_list, dtype=np.float32)


def _train_head_fold(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_va: np.ndarray,
    dev: torch.device,
    use_cuda: bool,
    epochs: int,
    batch_size: int,
    lr: float,
) -> tuple[nn.Module, np.ndarray]:
    head = nn.Sequential(
        nn.LayerNorm(x_tr.shape[1]),
        nn.Dropout(0.4),
        nn.Linear(x_tr.shape[1], 64),
        nn.GELU(),
        nn.Dropout(0.25),
        nn.Linear(64, 1),
    ).to(dev)

    loader = DataLoader(
        TensorDataset(torch.from_numpy(x_tr), torch.from_numpy(y_tr)),
        batch_size=max(1, min(batch_size, len(y_tr))),
        shuffle=True,
    )
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=4e-2)
    crit = nn.BCEWithLogitsLoss()

    for _ in range(epochs):
        head.train()
        for xb, yb in loader:
            xb = xb.to(dev, non_blocking=True)
            yb = yb.to(dev, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda" if use_cuda else "cpu", enabled=use_cuda):
                loss = crit(head(xb).squeeze(-1), yb)
            loss.backward()
            opt.step()

    head.eval()
    with torch.no_grad(), torch.amp.autocast("cuda" if use_cuda else "cpu", enabled=use_cuda):
        va_probs = torch.sigmoid(head(torch.from_numpy(x_va).to(dev)).squeeze(-1)).float().cpu().numpy()
    return head, va_probs


def main():
    parser = argparse.ArgumentParser(description="Train high-level CompactForensicNet head on RTX 4050 (6GB VRAM).")
    parser.add_argument("--data-dir", type=str, default="data/realworld_cal")
    parser.add_argument("--out-ckpt", type=str, default="models/compact_forensic_rtx4050.pt")
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-frames", type=int, default=16)
    parser.add_argument("--lr", type=float, default=8e-4)
    parser.add_argument("--include-mp3-named", action="store_true")
    args = parser.parse_args()

    set_seed(42)
    use_cuda = torch.cuda.is_available()
    dev = torch.device("cuda" if use_cuda else "cpu")
    print(f"Using device: {dev} | AMP enabled: {use_cuda}", flush=True)

    samples = collect_videos(Path(args.data_dir), skip_mp3_named=not args.include_mp3_named)
    if len(samples) < 6:
        print(f"Need at least 6 videos in '{args.data_dir}/real' and '{args.data_dir}/fake'. Found {len(samples)}.", flush=True)
        return

    y_all = np.asarray([y for _, y in samples], dtype=np.float32)
    unique_cls, counts = np.unique(y_all.astype(int), return_counts=True)
    if len(unique_cls) < 2 or min(counts) < 2:
        print("Need at least 2 real and 2 fake videos.", flush=True)
        return

    encoder = CompactForensicNet(pretrained=True).to(dev)
    t0 = time.time()
    x_all, y_all = extract_all_features(samples, encoder, dev, use_cuda, max_frames=args.max_frames)

    n_splits = min(5, int(min(counts)))
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    oof_probs = np.zeros(len(y_all), dtype=np.float32)

    for fold, (tr_idx, va_idx) in enumerate(skf.split(x_all, y_all.astype(int)), start=1):
        _, va_p = _train_head_fold(
            x_all[tr_idx], y_all[tr_idx], x_all[va_idx], dev, use_cuda, args.epochs, args.batch_size, args.lr
        )
        oof_probs[va_idx] = va_p
        fold_acc = accuracy_score(y_all[va_idx].astype(int), va_p >= 0.5)
        print(f"Fold {fold}/{n_splits} Acc: {fold_acc * 100:.2f}%", flush=True)

    oof_acc = float(accuracy_score(y_all.astype(int), oof_probs >= 0.5))
    oof_auc = float(roc_auc_score(y_all.astype(int), oof_probs))
    print(f"Out-Of-Fold CV Acc: {oof_acc * 100:.2f}% | CV ROC-AUC: {oof_auc:.4f} | Elapsed: {(time.time() - t0)/60:.1f}m", flush=True)

    final_head, _ = _train_head_fold(
        x_all, y_all, x_all, dev, use_cuda, args.epochs, args.batch_size, args.lr
    )
    head_state = {k: v.cpu() for k, v in final_head.state_dict().items()}

    out_dir = os.path.dirname(args.out_ckpt)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    torch.save(
        {
            "head_state_dict": head_state,
            "model_state_dict": {f"head.{k}": v for k, v in head_state.items()},
            "best_threshold": 0.50,
            "cv_acc": oof_acc,
            "cv_auc": oof_auc,
        },
        args.out_ckpt,
    )
    print(f"Saved checkpoint to '{args.out_ckpt}'.", flush=True)


if __name__ == "__main__":
    main()