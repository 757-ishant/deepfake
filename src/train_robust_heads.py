from io import BytesIO
import os
import random
import shutil

import cv2
from datasets import Audio, load_dataset
import librosa
import numpy as np
import pandas as pd
from PIL import Image, ImageEnhance, ImageFilter
from sklearn.metrics import roc_auc_score
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import AutoImageProcessor

from inference import (
    DINOv2SRMForensicNet,
    FACE_FORENSIC_CKPT,
    UNIVERSAL_XLSR_CKPT,
    UniversalXLSRAudioNet,
    ZEROSHOT_DINOV2_CKPT,
)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def degrade_social_media_image(pil_img: Image.Image) -> Image.Image:
    """Simulates WhatsApp/Instagram mobile compression, motion blur, and low-light shifts."""
    img = pil_img.convert("RGB")
    w, h = img.size

    if random.random() < 0.70:
        scale = random.uniform(0.35, 0.75)
        nw, nh = max(64, int(w * scale)), max(64, int(h * scale))
        img = img.resize((nw, nh), Image.BILINEAR).resize((w, h), Image.BILINEAR)

    if random.random() < 0.45:
        img = img.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.5, 1.8)))

    if random.random() < 0.50:
        img = ImageEnhance.Brightness(img).enhance(random.uniform(0.65, 1.30))
        img = ImageEnhance.Contrast(img).enhance(random.uniform(0.75, 1.25))

    buf = BytesIO()
    img.save(buf, format="JPEG", quality=random.randint(35, 75))
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def degrade_real_world_audio(wav: np.ndarray, sr: int = 16000) -> np.ndarray:
    """Simulates indoor room echo, ambient noise floor, and narrowband phone codecs."""
    out = wav.astype(np.float32).copy()

    if random.random() < 0.50:
        delay = int(sr * random.uniform(0.025, 0.060))
        decay = random.uniform(0.15, 0.35)
        if len(out) > delay:
            echo = np.zeros_like(out)
            echo[delay:] = out[:-delay] * decay
            out = out + echo

    if random.random() < 0.60:
        noise_amp = random.uniform(0.002, 0.015)
        out = out + np.random.randn(len(out)).astype(np.float32) * noise_amp

    if random.random() < 0.40:
        down = librosa.resample(out, orig_sr=sr, target_sr=8000)
        out = librosa.resample(down, orig_sr=8000, target_sr=sr)

    return out


class RobustImagePairDataset(Dataset):
    def __init__(self, items: list[tuple[Image.Image, int]], processor, augment: bool = True):
        self.items = items
        self.processor = processor
        self.augment = augment

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        img, label = self.items[idx]
        if self.augment:
            img = degrade_social_media_image(img)
            if random.random() < 0.5:
                img = img.transpose(Image.FLIP_LEFT_RIGHT)
        px = self.processor(images=img, return_tensors="pt")["pixel_values"].squeeze(0)
        return px, torch.tensor(float(label), dtype=torch.float32)


class RobustAudioDataset(Dataset):
    def __init__(self, items: list[tuple[np.ndarray, int]], augment: bool = True, max_len: int = 16000 * 6):
        self.items = items
        self.augment = augment
        self.max_len = max_len

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        wav, label = self.items[idx]
        w = wav.copy()
        if self.augment and label == 0:
            w = degrade_real_world_audio(w, 16000)
        if len(w) > self.max_len:
            start = random.randint(0, len(w) - self.max_len)
            w = w[start : start + self.max_len]
        elif len(w) < 16000:
            w = np.pad(w, (0, 16000 - len(w)))
        w = (w - w.mean()) / (w.std() + 1e-6)
        return torch.tensor(w, dtype=torch.float32), torch.tensor(float(label), dtype=torch.float32)


def collect_wilddeepfake_samples(max_per_class: int = 1200) -> list[tuple[Image.Image, int]]:
    print("[1/3] Streaming shuffled in-the-wild samples from xingjunm/WildDeepfake...")
    ds = load_dataset("xingjunm/WildDeepfake", split="train", streaming=True).shuffle(seed=42, buffer_size=3000)
    real_items, fake_items = [], []
    for row in ds:
        key = str(row.get("__key__", "")).lower()
        img = row.get("jpg") or row.get("png") or row.get("image")
        if img is None:
            continue
        pil_img = img.convert("RGB").resize((256, 256), Image.BICUBIC)
        if "/real/" in key and len(real_items) < max_per_class:
            real_items.append((pil_img, 0))
        elif "/fake/" in key and len(fake_items) < max_per_class:
            fake_items.append((pil_img, 1))
        if len(real_items) >= max_per_class and len(fake_items) >= max_per_class:
            break
    combined = real_items + fake_items
    random.shuffle(combined)
    print(f"      Collected {len(real_items)} real + {len(fake_items)} fake WildDeepfake samples.")
    return combined


def collect_local_split_frames(splits_csv: str = "data/splits.csv", max_per_class: int = 800) -> list[tuple[Image.Image, int]]:
    if not os.path.exists(splits_csv):
        return []
    df = pd.read_csv(splits_csv)
    train_df = df[df["split"] == "train"].sample(frac=1.0, random_state=42)
    path_col = "video_path" if "video_path" in train_df.columns else "file_path"
    real_items, fake_items = [], []

    for _, row in train_df.iterrows():
        lbl = int(row["label"])
        if lbl == 0 and len(real_items) >= max_per_class:
            continue
        if lbl == 1 and len(fake_items) >= max_per_class:
            continue
        p = str(row[path_col])
        if not os.path.exists(p):
            continue
        cap = cv2.VideoCapture(p)
        total_f = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total_f > 2:
            cap.set(cv2.CAP_PROP_POS_FRAMES, total_f // 2)
            ok, frame = cap.read()
            if ok and frame is not None:
                pil_img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)).resize((256, 256), Image.BICUBIC)
                if lbl == 0:
                    real_items.append((pil_img, 0))
                else:
                    fake_items.append((pil_img, 1))
        cap.release()
        if len(real_items) >= max_per_class and len(fake_items) >= max_per_class:
            break

    combined = real_items + fake_items
    random.shuffle(combined)
    print(f"      Collected {len(real_items)} real + {len(fake_items)} fake train-split frames.")
    return combined


def finetune_dinov2_head(ckpt_path: str, samples: list[tuple[Image.Image, int]], epochs: int = 3, batch_size: int = 24):
    if not os.path.exists(ckpt_path) or len(samples) < 40:
        print(f"[SKIP] {ckpt_path} unavailable or insufficient samples.")
        return

    shutil.copy2(ckpt_path, ckpt_path.replace(".pt", "_backup.pt"))
    ckpt = torch.load(ckpt_path, map_location=DEVICE)
    dinov2_id = ckpt.get("dinov2_id", "facebook/dinov2-large")
    processor = AutoImageProcessor.from_pretrained(dinov2_id)

    model = DINOv2SRMForensicNet(dinov2_id=dinov2_id).to(DEVICE)
    model.load_state_dict(ckpt["model_state_dict"])

    for p in model.backbone.parameters():
        p.requires_grad = False
    trainable = [p for p in model.parameters() if p.requires_grad]

    split_idx = int(0.85 * len(samples))
    train_ds = RobustImagePairDataset(samples[:split_idx], processor, augment=True)
    val_ds = RobustImagePairDataset(samples[split_idx:], processor, augment=False)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    optimizer = torch.optim.AdamW(trainable, lr=1e-4, weight_decay=1e-2)
    criterion = nn.BCEWithLogitsLoss()
    scaler = torch.amp.GradScaler("cuda" if DEVICE.type == "cuda" else "cpu")

    best_auc = 0.0
    for ep in range(1, epochs + 1):
        model.train()
        for px, y in tqdm(train_loader, desc=f"{os.path.basename(ckpt_path)} Epoch {ep}/{epochs}"):
            px, y = px.to(DEVICE), y.to(DEVICE)
            optimizer.zero_grad()
            with torch.amp.autocast("cuda" if DEVICE.type == "cuda" else "cpu"):
                logits = model(px)
                loss = criterion(logits, y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

        model.eval()
        all_p, all_y = [], []
        with torch.no_grad():
            for px, y in val_loader:
                px = px.to(DEVICE)
                with torch.amp.autocast("cuda" if DEVICE.type == "cuda" else "cpu"):
                    probs = torch.sigmoid(model(px)).float().cpu().numpy()
                all_p.extend(probs.tolist())
                all_y.extend(y.numpy().tolist())

        auc = roc_auc_score(all_y, all_p)
        print(f"      -> Epoch {ep} Val AUC: {auc:.4f}")
        if auc >= best_auc:
            best_auc = auc
            ckpt["model_state_dict"] = model.state_dict()
            torch.save(ckpt, ckpt_path)
    print(f"[SAVED] {ckpt_path} upgraded (Best Val AUC: {best_auc:.4f})\n")


def collect_audio_robust_samples(splits_csv: str = "data/splits.csv", max_per_class: int = 800) -> list[tuple[np.ndarray, int]]:
    print("[3/3] Collecting real environmental sounds (ashraq/esc50) + speech train split...")
    real_wavs, fake_wavs = [], []

    try:
        esc = load_dataset("ashraq/esc50", split="train", streaming=True).shuffle(seed=42, buffer_size=500)
        esc = esc.cast_column("audio", Audio(sampling_rate=16000))
        for row in esc:
            aud = row.get("audio")
            if aud is None:
                continue
            arr = np.array(aud["array"], dtype=np.float32)
            real_wavs.append((arr, 0))
            if len(real_wavs) >= max_per_class // 2:
                break
    except Exception as exc:
        print(f"      [WARN] ESC-50 stream skipped: {exc}")

    if os.path.exists(splits_csv):
        df = pd.read_csv(splits_csv)
        train_df = df[df["split"] == "train"].sample(frac=1.0, random_state=42)
        path_col = "audio_path" if "audio_path" in train_df.columns else ("video_path" if "video_path" in train_df.columns else "file_path")
        for _, row in train_df.iterrows():
            lbl = int(row["label"])
            if lbl == 0 and len(real_wavs) >= max_per_class:
                continue
            if lbl == 1 and len(fake_wavs) >= max_per_class:
                continue
            p = str(row[path_col])
            if not os.path.exists(p):
                continue
            try:
                wav, _ = librosa.load(p, sr=16000, mono=True, duration=6.0)
                if len(wav) >= 16000:
                    if lbl == 0:
                        real_wavs.append((wav.astype(np.float32), 0))
                    else:
                        fake_wavs.append((wav.astype(np.float32), 1))
            except Exception:
                continue
            if len(real_wavs) >= max_per_class and len(fake_wavs) >= max_per_class:
                break

    combined = real_wavs + fake_wavs
    random.shuffle(combined)
    print(f"      Collected {len(real_wavs)} real (incl. ESC-50 noise) + {len(fake_wavs)} fake audio clips.")
    return combined


def finetune_xlsr_head(ckpt_path: str, samples: list[tuple[np.ndarray, int]], epochs: int = 3, batch_size: int = 8):
    if not os.path.exists(ckpt_path) or len(samples) < 40:
        print(f"[SKIP] {ckpt_path} unavailable or insufficient samples.")
        return

    shutil.copy2(ckpt_path, ckpt_path.replace(".pt", "_backup.pt"))
    ckpt = torch.load(ckpt_path, map_location=DEVICE)
    model_id = ckpt.get("model_id", "facebook/wav2vec2-xls-r-300m")

    model = UniversalXLSRAudioNet(model_id=model_id).to(DEVICE)
    model.load_state_dict(ckpt["model_state_dict"])

    for p in model.encoder.parameters():
        p.requires_grad = False
    trainable = [p for p in model.parameters() if p.requires_grad]

    split_idx = int(0.85 * len(samples))
    train_ds = RobustAudioDataset(samples[:split_idx], augment=True)
    val_ds = RobustAudioDataset(samples[split_idx:], augment=False)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    optimizer = torch.optim.AdamW(trainable, lr=1e-4, weight_decay=1e-2)
    criterion = nn.BCEWithLogitsLoss()
    scaler = torch.amp.GradScaler("cuda" if DEVICE.type == "cuda" else "cpu")

    best_auc = 0.0
    for ep in range(1, epochs + 1):
        model.train()
        for wav, y in tqdm(train_loader, desc=f"Universal-XLS-R Epoch {ep}/{epochs}"):
            wav, y = wav.to(DEVICE), y.to(DEVICE)
            optimizer.zero_grad()
            with torch.amp.autocast("cuda" if DEVICE.type == "cuda" else "cpu"):
                logits, _ = model(wav, capture_grad=False)
                loss = criterion(logits, y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

        model.eval()
        all_p, all_y = [], []
        with torch.no_grad():
            for wav, y in val_loader:
                wav = wav.to(DEVICE)
                with torch.amp.autocast("cuda" if DEVICE.type == "cuda" else "cpu"):
                    logits, _ = model(wav, capture_grad=False)
                    probs = torch.sigmoid(logits).float().cpu().numpy()
                all_p.extend(probs.tolist())
                all_y.extend(y.numpy().tolist())

        auc = roc_auc_score(all_y, all_p)
        print(f"      -> Epoch {ep} Val AUC: {auc:.4f}")
        if auc >= best_auc:
            best_auc = auc
            ckpt["model_state_dict"] = model.state_dict()
            torch.save(ckpt, ckpt_path)
    print(f"[SAVED] {ckpt_path} upgraded (Best Val AUC: {best_auc:.4f})\n")


if __name__ == "__main__":
    print(f"Running In-the-Wild Robustness Head Training on {DEVICE}...")
    wild_face_samples = collect_wilddeepfake_samples(max_per_class=1200)
    finetune_dinov2_head(FACE_FORENSIC_CKPT, wild_face_samples, epochs=3, batch_size=24)

    print("[2/3] Combining WildDeepfake + Scene Frames for Scene-DINOv2 Robustness...")
    scene_samples = wild_face_samples[:1200] + collect_local_split_frames("data/splits.csv", max_per_class=800)
    random.shuffle(scene_samples)
    finetune_dinov2_head(ZEROSHOT_DINOV2_CKPT, scene_samples, epochs=3, batch_size=24)

    audio_samples = collect_audio_robust_samples("data/splits.csv", max_per_class=800)
    finetune_xlsr_head(UNIVERSAL_XLSR_CKPT, audio_samples, epochs=3, batch_size=8)
    print("[COMPLETE] All specialist heads upgraded with social-media & environmental noise robustness!")