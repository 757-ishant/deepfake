import os
from pathlib import Path
import random
import subprocess
import tempfile

import cv2
from datasets import load_dataset
import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

SPLITS_CSV = "data/splits.csv"
SAVE_PATH = Path("models/temporal_flicker_net.pt")

SEQ_LEN = 8        # 8 consecutive frames at ~8 FPS (7 inter-frame residual steps)
IMG_SIZE = 192     # Fast, sharp native patch crop on RTX 4050
BATCH_SIZE = 16
EPOCHS = 10


def extract_high_fps_burst(video_path: str, num_frames: int = SEQ_LEN, fps: int = 8) -> np.ndarray | None:
    """
    Extracts `num_frames` consecutive frames at `fps` (default 8 FPS) from the middle of a video
    using an aspect-preserving center crop so 9:16 vertical videos are never squashed.
    Returns shape (T, H, W, 3) uint8 RGB or None on failure.
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        out_pat = os.path.join(tmpdir, "f_%03d.jpg")
        # Probe duration to sample from an active segment
        cmd = [
            "ffmpeg", "-y", "-i", video_path,
            "-vf", f"fps={fps}",
            "-frames:v", str(num_frames + 4),
            "-q:v", "2", "-loglevel", "error", out_pat,
        ]
        subprocess.run(cmd, capture_output=True, timeout=20)
        jpgs = sorted(Path(tmpdir).glob("f_*.jpg"))
        if len(jpgs) < 3:
            return None

        # Skip the very first frame (often keyframe compression artifact) if enough frames exist
        if len(jpgs) > num_frames:
            jpgs = jpgs[1 : 1 + num_frames]
        while len(jpgs) < num_frames:
            jpgs.append(jpgs[-1])

        frames = []
        for p in jpgs[:num_frames]:
            img = cv2.imread(str(p))
            if img is None:
                return None
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            h, w, _ = img.shape
            scale = IMG_SIZE / max(min(h, w), 1)
            nh, nw = max(IMG_SIZE, int(round(h * scale))), max(IMG_SIZE, int(round(w * scale)))
            img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_CUBIC)
            top, left = (nh - IMG_SIZE) // 2, (nw - IMG_SIZE) // 2
            frames.append(img[top : top + IMG_SIZE, left : left + IMG_SIZE])

        return np.stack(frames, axis=0)  # (T, H, W, 3)


def compute_interframe_residuals(frames: np.ndarray) -> np.ndarray:
    """
    Computes multi-channel temporal residual tensor (C=6, T-1, H, W):
      - Channels 0..2: Signed consecutive RGB difference (I_{t+1} - I_t)
      - Channels 3..5: High-frequency spatial gradient difference (Laplacian(I_{t+1}) - Laplacian(I_t))
    Real handheld camera shake shifts edges coherently; AI diffusion generators morph fine textures
    nonlinearly between frames, creating distinct high-frequency residual patterns.
    """
    f_float = frames.astype(np.float32) / 255.0
    rgb_diff = f_float[1:] - f_float[:-1]  # (T-1, H, W, 3)

    # Spatial high-pass filter per frame before temporal differencing
    hp_frames = []
    kernel = np.array([[-1.0, -1.0, -1.0], [-1.0, 8.0, -1.0], [-1.0, -1.0, -1.0]], dtype=np.float32) / 8.0
    for t in range(len(f_float)):
        hp = cv2.filter2D(f_float[t], -1, kernel)
        hp_frames.append(hp)
    hp_arr = np.stack(hp_frames, axis=0)
    hp_diff = hp_arr[1:] - hp_arr[:-1]  # (T-1, H, W, 3)

    combined = np.concatenate([rgb_diff, hp_diff], axis=-1)  # (T-1, H, W, 6)
    return np.transpose(combined, (3, 0, 1, 2)).astype(np.float32)  # (6, T-1, H, W)


class TemporalFlicker3DNet(nn.Module):
    """Lightweight 3D Spatio-Temporal Residual CNN for Inter-Frame Diffusion Morphing Detection."""
    def __init__(self, in_channels: int = 6):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv3d(in_channels, 32, kernel_size=(3, 3, 3), stride=(1, 2, 2), padding=(1, 1, 1), bias=False),
            nn.BatchNorm3d(32),
            nn.GELU(),

            nn.Conv3d(32, 64, kernel_size=(3, 3, 3), stride=(1, 2, 2), padding=(1, 1, 1), bias=False),
            nn.BatchNorm3d(64),
            nn.GELU(),

            nn.Conv3d(64, 128, kernel_size=(3, 3, 3), stride=(2, 2, 2), padding=(1, 1, 1), bias=False),
            nn.BatchNorm3d(128),
            nn.GELU(),

            nn.Conv3d(128, 256, kernel_size=(3, 3, 3), stride=(2, 2, 2), padding=(1, 1, 1), bias=False),
            nn.BatchNorm3d(256),
            nn.GELU(),

            nn.AdaptiveAvgPool3d(1),
            nn.Flatten(),
        )
        self.head = nn.Sequential(
            nn.LayerNorm(256),
            nn.Dropout(0.35),
            nn.Linear(256, 64),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x)).squeeze(-1)


class TemporalBurstDataset(Dataset):
    def __init__(self, bursts: list[tuple[np.ndarray, int]], augment: bool = True):
        self.bursts = bursts
        self.augment = augment

    def __len__(self):
        return len(self.bursts)

    def __getitem__(self, idx):
        frames, label = self.bursts[idx]
        frames = frames.copy()

        if self.augment:
            # Random horizontal flip across entire sequence
            if random.random() < 0.5:
                frames = frames[:, :, ::-1, :].copy()
            # Random temporal reversal
            if random.random() < 0.5:
                frames = frames[::-1].copy()
            # Random simulated handheld camera pan/jitter (teaches model that global pan != deepfake)
            if random.random() < 0.6:
                dx = random.choice([-2, -1, 1, 2])
                dy = random.choice([-2, -1, 1, 2])
                for t in range(1, len(frames)):
                    frames[t] = np.roll(frames[t], shift=(dy * t, dx * t), axis=(0, 1))
            # Random brightness/contrast shift
            if random.random() < 0.5:
                alpha = random.uniform(0.8, 1.2)
                beta = random.uniform(-12, 12)
                frames = np.clip(frames.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)

        res_tensor = compute_interframe_residuals(frames)
        return torch.tensor(res_tensor, dtype=torch.float32), torch.tensor(label, dtype=torch.float32)


def gather_video_bursts() -> tuple[list, list]:
    train_bursts, val_bursts = [], []

    # 1. Local OmniFake-SET training/val split videos
    if os.path.exists(SPLITS_CSV):
        df = pd.read_csv(SPLITS_CSV)
        tr_df = df[df["split"] == "train"].sample(frac=1.0, random_state=42).head(700)
        va_df = df[df["split"] == "val"].sample(frac=1.0, random_state=42).head(180)

        print(f"1/2 Extracting 8-FPS temporal bursts from OmniFake-SET ({len(tr_df)} train, {len(va_df)} val)...")
        for split_df, target_list in [(tr_df, train_bursts), (va_df, val_bursts)]:
            for _, row in tqdm(split_df.iterrows(), total=len(split_df)):
                vp = str(row.get("video_path", ""))
                if not os.path.exists(vp):
                    continue
                burst = extract_high_fps_burst(vp, num_frames=SEQ_LEN, fps=8)
                if burst is None:
                    continue
                lbl = 0 if str(row["label"]).strip().upper() in {"0", "REAL", "AUTHENTIC"} else 1
                target_list.append((burst, lbl))

    # 2. Stream additional modern AI vs Real video clips if available on HF
    print("2/2 Streaming supplementary modern AI-vs-Real video clips...")
    try:
        ds = load_dataset("Rapidata/AI_Generated_Videos_vs_Real_Videos", split="train", streaming=True)
        extra = []
        for row in ds:
            vid_obj = row.get("video")
            lbl_raw = row.get("label") or row.get("ground_truth")
            if vid_obj is None or lbl_raw is None:
                continue
            vpath = vid_obj.get("path") if isinstance(vid_obj, dict) else getattr(vid_obj, "path", None)
            if not vpath or not os.path.exists(vpath):
                continue
            burst = extract_high_fps_burst(vpath, num_frames=SEQ_LEN, fps=8)
            if burst is None:
                continue
            lbl = 1 if str(lbl_raw).lower() in {"1", "fake", "ai", "generated", "synthetic"} else 0
            extra.append((burst, lbl))
            if len(extra) >= 240:
                break
        if extra:
            random.Random(42).shuffle(extra)
            cut = int(0.85 * len(extra))
            train_bursts.extend(extra[:cut])
            val_bursts.extend(extra[cut:])
            print(f"  -> Added {len(extra)} modern video bursts.")
    except Exception as e:
        print(f"  -> Supplementary video stream skipped ({e}); proceeding with {len(train_bursts) + len(val_bursts)} OmniFake-SET bursts.")

    random.Random(42).shuffle(train_bursts)
    random.Random(42).shuffle(val_bursts)
    return train_bursts, val_bursts


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_bursts, val_bursts = gather_video_bursts()
    print(f"Total Temporal Bursts -> Train: {len(train_bursts)} | Val: {len(val_bursts)}")

    train_loader = DataLoader(TemporalBurstDataset(train_bursts, augment=True), batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(TemporalBurstDataset(val_bursts, augment=False), batch_size=BATCH_SIZE, shuffle=False)

    model = TemporalFlicker3DNet(in_channels=6).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=4e-4, weight_decay=2e-2)
    criterion = nn.BCEWithLogitsLoss()

    best_auc = 0.0
    SAVE_PATH.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0.0
        for x, y in tqdm(train_loader, desc=f"Epoch {epoch}/{EPOCHS}"):
            x, y = x.to(device), y.to(device)
            with torch.amp.autocast("cuda"):
                logits = model(x)
                loss = criterion(logits, y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(y)

        model.eval()
        val_probs, val_targets = [], []
        with torch.no_grad():
            for x, y in val_loader:
                x = x.to(device)
                with torch.amp.autocast("cuda"):
                    probs = torch.sigmoid(model(x)).float().cpu().numpy()
                val_probs.extend(probs)
                val_targets.extend(y.numpy())

        auc = roc_auc_score(val_targets, val_probs)
        bal_acc = balanced_accuracy_score(val_targets, (np.array(val_probs) >= 0.5).astype(int))
        print(f"Epoch {epoch:02d} | Loss: {total_loss/len(train_bursts):.4f} | Val AUC: {auc:.4f} | Val BalAcc: {bal_acc*100:.2f}%")

        if auc > best_auc:
            best_auc = auc
            torch.save(
                {
                    "arch": "temporal_flicker_3d_cnn",
                    "seq_len": SEQ_LEN,
                    "img_size": IMG_SIZE,
                    "model_state_dict": model.state_dict(),
                    "val_auc": float(auc),
                    "val_bal_acc": float(bal_acc),
                },
                SAVE_PATH,
            )
            print(f"  -> Saved new best Temporal Flicker 3D-CNN ({auc:.4f} AUC)")


if __name__ == "__main__":
    main()