from io import BytesIO
from pathlib import Path
import random
from datasets import load_dataset
import numpy as np
from PIL import Image, ImageFilter
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import CLIPModel, CLIPProcessor

MODEL_ID = "openai/clip-vit-large-patch14"
SAVE_PATH = Path("models/universal_clip_forensic.pt")
MAX_SAMPLES_PER_CLASS = 3000  # 6,000 photorealistic real + modern AI images
BATCH_SIZE = 32
EPOCHS = 12


def whatsapp_social_augment(img: Image.Image) -> Image.Image:
    """Simulates real-world WhatsApp/Instagram compression, resizing, and sharpening."""
    img = img.convert("RGB")
    if random.random() < 0.5:
        img = img.transpose(Image.FLIP_LEFT_RIGHT)
    if random.random() < 0.65:
        w, h = img.size
        scale = random.uniform(0.45, 0.90)
        nw, nh = max(64, int(w * scale)), max(64, int(h * scale))
        img = img.resize((nw, nh), Image.BILINEAR).resize((w, h), Image.BICUBIC)
    if random.random() < 0.80:
        buf = BytesIO()
        img.save(buf, format="JPEG", quality=random.randint(45, 92))
        buf.seek(0)
        img = Image.open(buf).convert("RGB")
    if random.random() < 0.20:
        img = img.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.3, 1.0)))
    return img


class UniversalImageStreamDataset(Dataset):
    def __init__(self, samples: list[tuple[Image.Image, int]], processor: CLIPProcessor, augment: bool = True):
        self.samples = samples
        self.processor = processor
        self.augment = augment

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img, label = self.samples[idx]
        if self.augment:
            img = whatsapp_social_augment(img)
        inputs = self.processor(images=img, return_tensors="pt")
        return inputs["pixel_values"].squeeze(0), torch.tensor(label, dtype=torch.float32)


class UniversalCLIPProbe(nn.Module):
    """Ojha et al. (CVPR) Universal Forensic Probe over Frozen CLIP ViT-L/14 (768-d)."""
    def __init__(self, in_dim: int = 768):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Dropout(0.3),
            nn.Linear(in_dim, 256),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(256, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def extract_clip_embeds(clip: CLIPModel, px: torch.Tensor) -> torch.Tensor:
    out = clip.get_image_features(pixel_values=px)
    if isinstance(out, torch.Tensor):
        feats = out
    elif hasattr(out, "image_embeds"):
        feats = out.image_embeds
    else:
        feats = out.pooler_output
    return feats / feats.norm(dim=-1, keepdim=True)


def gather_universal_dataset() -> tuple[list, list]:
    """Streams modern photorealistic diffusion generators (Midjourney v6, SD3, SDXL, DALL-E 3) + real photos."""
    real_imgs, fake_imgs = [], []
    target_1 = int(MAX_SAMPLES_PER_CLASS * 0.70)

    # Source 1: Defactify_Image_Dataset (MS COCO Real vs SD3, SDXL, SD2.1, DALL-E 3, Midjourney v6)
    print("1/2 Streaming Defactify photorealistic multi-generator dataset (Midjourney v6, SD3, SDXL, DALL-E 3)...")
    ds1 = load_dataset("Rajarshi-Roy-research/Defactify_Image_Dataset", split="train", streaming=True)
    for row in ds1:
        img = row.get("Image") or row.get("image")
        lbl = row.get("Label_A") if "Label_A" in row else row.get("label")
        if img is None or lbl is None:
            continue
        # Label_A: 0 = Real, 1 = AI-Generated
        is_fake = int(lbl)
        if is_fake == 0 and len(real_imgs) < target_1:
            real_imgs.append((img.convert("RGB"), 0))
        elif is_fake == 1 and len(fake_imgs) < target_1:
            fake_imgs.append((img.convert("RGB"), 1))
        if len(real_imgs) >= target_1 and len(fake_imgs) >= target_1:
            break

    # Source 2: Parveshiiii/AI-vs-Real (0 = AI-generated, 1 = Real human-captured)
    print("2/2 Streaming Parveshiiii/AI-vs-Real photorealistic dataset...")
    ds2 = load_dataset("Parveshiiii/AI-vs-Real", split="train", streaming=True)
    for row in ds2:
        img = row.get("image")
        lbl = row.get("label")
        if img is None or lbl is None:
            continue
        # 0 -> AI-generated (fake=1), 1 -> Real (fake=0)
        is_fake = 1 if int(lbl) == 0 else 0
        if is_fake == 0 and len(real_imgs) < MAX_SAMPLES_PER_CLASS:
            real_imgs.append((img.convert("RGB"), 0))
        elif is_fake == 1 and len(fake_imgs) < MAX_SAMPLES_PER_CLASS:
            fake_imgs.append((img.convert("RGB"), 1))
        if len(real_imgs) >= MAX_SAMPLES_PER_CLASS and len(fake_imgs) >= MAX_SAMPLES_PER_CLASS:
            break

    print(f"Loaded {len(real_imgs)} Real Photos + {len(fake_imgs)} Photorealistic AI images.")
    all_samples = real_imgs + fake_imgs
    random.Random(42).shuffle(all_samples)
    split_idx = int(0.85 * len(all_samples))
    return all_samples[:split_idx], all_samples[split_idx:]


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading frozen {MODEL_ID} on {device}...")
    processor = CLIPProcessor.from_pretrained(MODEL_ID)
    clip = CLIPModel.from_pretrained(MODEL_ID).to(device).eval()
    for p in clip.parameters():
        p.requires_grad = False

    train_samples, val_samples = gather_universal_dataset()
    train_loader = DataLoader(
        UniversalImageStreamDataset(train_samples, processor, augment=True),
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
    )
    val_loader = DataLoader(
        UniversalImageStreamDataset(val_samples, processor, augment=True),
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
    )

    probe = UniversalCLIPProbe(in_dim=768).to(device)
    optimizer = torch.optim.AdamW(probe.parameters(), lr=3e-4, weight_decay=1e-2)
    criterion = nn.BCEWithLogitsLoss()

    best_auc = 0.0
    SAVE_PATH.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, EPOCHS + 1):
        probe.train()
        train_loss = 0.0
        for px, y in tqdm(train_loader, desc=f"Epoch {epoch}/{EPOCHS}"):
            px, y = px.to(device), y.to(device)
            with torch.no_grad(), torch.amp.autocast("cuda"):
                feats = extract_clip_embeds(clip, px)
            logits = probe(feats.float())
            loss = criterion(logits, y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * len(y)

        probe.eval()
        val_probs, val_targets = [], []
        with torch.no_grad():
            for px, y in val_loader:
                px = px.to(device)
                with torch.amp.autocast("cuda"):
                    feats = extract_clip_embeds(clip, px)
                probs = torch.sigmoid(probe(feats.float())).cpu().numpy()
                val_probs.extend(probs)
                val_targets.extend(y.numpy())

        auc = roc_auc_score(val_targets, val_probs)
        bal_acc = balanced_accuracy_score(val_targets, (np.array(val_probs) >= 0.5).astype(int))
        print(f"Epoch {epoch:02d} | Loss: {train_loss/len(train_samples):.4f} | Val AUC: {auc:.4f} | Val BalAcc: {bal_acc*100:.2f}%")

        if auc > best_auc:
            best_auc = auc
            torch.save(
                {
                    "arch": "universal_clip_vit_l14",
                    "clip_model_id": MODEL_ID,
                    "probe_state_dict": probe.state_dict(),
                    "val_auc": float(auc),
                    "val_bal_acc": float(bal_acc),
                },
                SAVE_PATH,
            )
            print(f"  -> Saved new best Universal CLIP Forensic model ({auc:.4f} AUC)")


if __name__ == "__main__":
    main()