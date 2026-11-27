from io import BytesIO
import os
from pathlib import Path
import random

import cv2
from datasets import load_dataset
import numpy as np
import pandas as pd
from PIL import Image, ImageEnhance, ImageOps
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import AutoImageProcessor, AutoModel

MODEL_ID = "facebook/dinov2-large"
SAVE_PATH = Path("models/face_forensic_dinov2.pt")
SPLITS_CSV = "data/splits.csv"

BATCH_SIZE = 32
EPOCHS = 10


def _get_face_cascade():
    if hasattr(cv2, "CascadeClassifier") and hasattr(cv2, "data"):
        xml_path = os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml")
        if os.path.exists(xml_path):
            return cv2.CascadeClassifier(xml_path)
    return None


FACE_CASCADE = _get_face_cascade()


def detect_and_crop_face(rgb_img: np.ndarray, margin: float = 0.35) -> Image.Image:
    """Detects the largest face and returns a tight, margin-padded RGB crop (or upper-center fallback)."""
    h, w, _ = rgb_img.shape
    if FACE_CASCADE is not None:
        gray = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2GRAY)
        faces = FACE_CASCADE.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4, minSize=(36, 36))
        if len(faces) > 0:
            x, y, fw, fh = max(faces, key=lambda b: b[2] * b[3])
            pad_w = int(fw * margin)
            pad_h = int(fh * margin)
            x1 = max(0, x - pad_w)
            y1 = max(0, y - pad_h)
            x2 = min(w, x + fw + pad_w)
            y2 = min(h, y + fh + pad_h)
            crop = rgb_img[y1:y2, x1:x2]
            if crop.size > 0:
                return Image.fromarray(crop).resize((224, 224), Image.BICUBIC)

    # Fallback: upper-center portrait crop (where faces sit in 9:16 vertical videos)
    side = min(w, h)
    cx = (w - side) // 2
    cy = max(0, int((h - side) * 0.25))
    return Image.fromarray(rgb_img[cy : cy + side, cx : cx + side]).resize((224, 224), Image.BICUBIC)


def face_social_media_augment(img: Image.Image) -> Image.Image:
    """Simulates Instagram/WhatsApp recompression, filters, and lighting variations."""
    img = img.convert("RGB")
    if random.random() < 0.5:
        img = ImageOps.mirror(img)
    if random.random() < 0.65:
        img = ImageEnhance.Brightness(img).enhance(random.uniform(0.65, 1.35))
        img = ImageEnhance.Contrast(img).enhance(random.uniform(0.75, 1.35))
        img = ImageEnhance.Color(img).enhance(random.uniform(0.75, 1.30))
    # Social-media downscale + upscale blur (matches 9:16 Reel face resolution)
    if random.random() < 0.70:
        down = random.randint(64, 160)
        img = img.resize((down, down), Image.BILINEAR).resize((224, 224), Image.BICUBIC)
    # JPEG recompression
    if random.random() < 0.85:
        buf = BytesIO()
        img.save(buf, format="JPEG", quality=random.randint(45, 92))
        buf.seek(0)
        img = Image.open(buf).convert("RGB")
    return img


class DINOv2SRMForensicNet(nn.Module):
    def __init__(self, dinov2_id: str = MODEL_ID):
        super().__init__()
        self.backbone = AutoModel.from_pretrained(dinov2_id)
        for p in self.backbone.parameters():
            p.requires_grad = False

        self.srm = nn.Conv2d(3, 9, kernel_size=3, padding=1, bias=False)
        with torch.no_grad():
            k1 = torch.tensor([[-1.0, 2.0, -1.0], [2.0, -4.0, 2.0], [-1.0, 2.0, -1.0]]) / 4.0
            k2 = torch.tensor([[-1.0, -1.0, -1.0], [-1.0, 8.0, -1.0], [-1.0, -1.0, -1.0]]) / 8.0
            k3 = torch.tensor([[0.0, -1.0, 0.0], [-1.0, 4.0, -1.0], [0.0, -1.0, 0.0]]) / 4.0
            for c in range(3):
                self.srm.weight[c * 3 + 0, c] = k1
                self.srm.weight[c * 3 + 1, c] = k2
                self.srm.weight[c * 3 + 2, c] = k3

        self.noise_branch = nn.Sequential(
            nn.BatchNorm2d(9),
            nn.GELU(),
            nn.Conv2d(9, 32, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.GELU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.GELU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
        )

        self.head = nn.Sequential(
            nn.LayerNorm(2112),
            nn.Dropout(0.35),
            nn.Linear(2112, 256),
            nn.GELU(),
            nn.Dropout(0.25),
            nn.Linear(256, 1),
        )

    def forward(self, px: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            out = self.backbone(pixel_values=px).last_hidden_state
            cls_tok = out[:, 0]
            patch_mean = out[:, 1:].mean(dim=1)
        noise_feat = self.noise_branch(self.srm(px))
        fused = torch.cat([cls_tok.float(), patch_mean.float(), noise_feat.float()], dim=-1)
        return self.head(fused).squeeze(-1)


class FaceForensicDataset(Dataset):
    def __init__(self, samples: list[tuple[Image.Image, int]], processor: AutoImageProcessor, augment: bool = True):
        self.samples = samples
        self.processor = processor
        self.augment = augment

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img, label = self.samples[idx]
        if self.augment:
            img = face_social_media_augment(img)
        px = self.processor(images=img, return_tensors="pt")["pixel_values"].squeeze(0)
        return px, torch.tensor(label, dtype=torch.float32)


def gather_face_forensic_data() -> tuple[list, list]:
    train_samples, val_samples = [], []

    # 1. Extract tight face crops from OmniFake-SET train/val splits
    if os.path.exists(SPLITS_CSV):
        df = pd.read_csv(SPLITS_CSV)
        for split_name, target_list, limit in [("train", train_samples, 900), ("val", val_samples, 220)]:
            sub = df[df["split"] == split_name].sample(frac=1.0, random_state=42).head(limit)
            print(f"1/2 Extracting tight face crops from OmniFake-SET {split_name} ({len(sub)} videos)...")
            for _, row in tqdm(sub.iterrows(), total=len(sub)):
                vp = str(row.get("video_path", ""))
                if not os.path.exists(vp):
                    continue
                cap = cv2.VideoCapture(vp)
                total_f = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                if total_f <= 0:
                    cap.release()
                    continue
                lbl = 0 if str(row["label"]).strip().upper() in {"0", "REAL", "AUTHENTIC"} else 1
                for frac in [0.20, 0.40, 0.60]:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, int(total_f * frac))
                    ok, frame = cap.read()
                    if ok and frame is not None:
                        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                        face_pil = detect_and_crop_face(rgb)
                        target_list.append((face_pil, lbl))
                cap.release()

    # 2. Stream modern AI-generated faces & deepfake portraits vs real human faces
    print("2/2 Streaming modern AI-generated vs real face portraits...")
    try:
        ds = load_dataset("Hemg/deepfake-and-real-images", split="train", streaming=True)
        extra_real, extra_fake = [], []
        for row in ds:
            img = row.get("image")
            lbl = row.get("label")
            if img is None or lbl is None:
                continue
            # In Hemg/deepfake-and-real-images: 0 = Fake, 1 = Real
            is_fake = 1 if int(lbl) == 0 else 0
            rgb = np.array(img.convert("RGB"))
            face_pil = detect_and_crop_face(rgb)
            if is_fake == 0 and len(extra_real) < 1200:
                extra_real.append((face_pil, 0))
            elif is_fake == 1 and len(extra_fake) < 1200:
                extra_fake.append((face_pil, 1))
            if len(extra_real) >= 1200 and len(extra_fake) >= 1200:
                break
        extra = extra_real + extra_fake
        random.Random(42).shuffle(extra)
        cut = int(0.85 * len(extra))
        train_samples.extend(extra[:cut])
        val_samples.extend(extra[cut:])
        print(f"  -> Added {len(extra)} face-swap & AI portrait crops.")
    except Exception as e:
        print(f"  -> HF face stream skipped ({e}); using {len(train_samples) + len(val_samples)} OmniFake-SET face crops.")

    random.Random(42).shuffle(train_samples)
    random.Random(42).shuffle(val_samples)
    return train_samples, val_samples


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading frozen {MODEL_ID} for Dedicated Face-Forensic Training on {device}...")
    processor = AutoImageProcessor.from_pretrained(MODEL_ID)
    model = DINOv2SRMForensicNet(MODEL_ID).to(device)

    train_samples, val_samples = gather_face_forensic_data()
    print(f"Total Face-Forensic Dataset -> Train: {len(train_samples)} | Val: {len(val_samples)}")

    train_loader = DataLoader(FaceForensicDataset(train_samples, processor, augment=True), batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(FaceForensicDataset(val_samples, processor, augment=False), batch_size=BATCH_SIZE, shuffle=False)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=3e-4, weight_decay=2e-2)
    criterion = nn.BCEWithLogitsLoss()

    best_auc = 0.0
    SAVE_PATH.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0.0
        for px, y in tqdm(train_loader, desc=f"Epoch {epoch}/{EPOCHS}"):
            px, y = px.to(device), y.to(device)
            with torch.amp.autocast("cuda"):
                logits = model(px)
                loss = criterion(logits, y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(y)

        model.eval()
        val_probs, val_targets = [], []
        with torch.no_grad():
            for px, y in val_loader:
                px = px.to(device)
                with torch.amp.autocast("cuda"):
                    probs = torch.sigmoid(model(px)).float().cpu().numpy()
                val_probs.extend(probs)
                val_targets.extend(y.numpy())

        auc = roc_auc_score(val_targets, val_probs)
        bal_acc = balanced_accuracy_score(val_targets, (np.array(val_probs) >= 0.5).astype(int))
        print(f"Epoch {epoch:02d} | Loss: {total_loss/len(train_samples):.4f} | Val AUC: {auc:.4f} | Val BalAcc: {bal_acc*100:.2f}%")

        if auc > best_auc:
            best_auc = auc
            torch.save(
                {
                    "arch": "face_forensic_dinov2_large_srm",
                    "dinov2_id": MODEL_ID,
                    "model_state_dict": model.state_dict(),
                    "val_auc": float(auc),
                    "val_bal_acc": float(bal_acc),
                },
                SAVE_PATH,
            )
            print(f"  -> Saved new best Face-Forensic DINOv2+SRM model ({auc:.4f} AUC)")


if __name__ == "__main__":
    main()