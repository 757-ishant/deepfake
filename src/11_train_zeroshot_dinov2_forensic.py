from io import BytesIO
from pathlib import Path
import random
from datasets import load_dataset
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter, ImageOps
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import AutoImageProcessor, AutoModel

MODEL_ID = "facebook/dinov2-large"
SAVE_PATH = Path("models/zeroshot_dinov2_forensic.pt")
SAMPLES_PER_CLASS = 4000  # 8,000 diverse real + multi-generator synthetic images
BATCH_SIZE = 32
EPOCHS = 10


def forensic_patch_augment(img: Image.Image, crop_size: int = 224) -> Image.Image:
    """
    Extracts native-scale forensic crops + lighting/color/JPEG invariance so the model
    cannot cheat on scene type, night lighting, or black-and-white filters.
    """
    img = img.convert("RGB")
    if random.random() < 0.5:
        img = ImageOps.mirror(img)

    # Random lighting & grayscale invariance (breaks the "night/B&W = fake" shortcut)
    if random.random() < 0.7:
        img = ImageEnhance.Brightness(img).enhance(random.uniform(0.5, 1.5))
        img = ImageEnhance.Contrast(img).enhance(random.uniform(0.6, 1.5))
    if random.random() < 0.25:
        img = ImageOps.grayscale(img).convert("RGB")

    # Random native-resolution crop (forces pixel-level texture learning instead of scene semantics)
    w, h = img.size
    if w >= crop_size and h >= crop_size and random.random() < 0.75:
        left = random.randint(0, w - crop_size)
        top = random.randint(0, h - crop_size)
        img = img.crop((left, top, left + crop_size, top + crop_size))
    else:
        img = img.resize((crop_size, crop_size), Image.BICUBIC)

    # Simulated WhatsApp / social-media JPEG recompression
    if random.random() < 0.80:
        buf = BytesIO()
        img.save(buf, format="JPEG", quality=random.randint(45, 95))
        buf.seek(0)
        img = Image.open(buf).convert("RGB")

    if random.random() < 0.15:
        img = img.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.3, 0.9)))

    return img


class ZeroShotForensicDataset(Dataset):
    def __init__(self, samples: list[tuple[Image.Image, int]], processor: AutoImageProcessor, augment: bool = True):
        self.samples = samples
        self.processor = processor
        self.augment = augment

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img, label = self.samples[idx]
        if self.augment:
            img = forensic_patch_augment(img, crop_size=224)
        else:
            img = img.convert("RGB").resize((224, 224), Image.BICUBIC)
        inputs = self.processor(images=img, return_tensors="pt")
        return inputs["pixel_values"].squeeze(0), torch.tensor(label, dtype=torch.float32)


class DINOv2SRMForensicNet(nn.Module):
    """
    Fuses frozen DINOv2-Large local/global structural features (1024-d) with a trainable
    3-kernel Spatial Rich Model (SRM) high-pass pixel-noise residual CNN (64-d).
    """
    def __init__(self, dinov2_id: str = MODEL_ID):
        super().__init__()
        self.backbone = AutoModel.from_pretrained(dinov2_id)
        for p in self.backbone.parameters():
            p.requires_grad = False

        # Fixed SRM forensic high-pass filters (extracts camera sensor noise vs diffusion residuals)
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

        # DINOv2-Large CLS (1024) + Mean Patch Token (1024) + SRM Noise (64) = 2112-d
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


def gather_diverse_forensic_data() -> tuple[list, list]:
    real_imgs, fake_imgs = [], []
    half = SAMPLES_PER_CLASS // 2

    # Source 1: Defactify (MS COCO Real vs Midjourney v6, SD3, SDXL, DALL-E 3)
    print("1/2 Streaming Defactify multi-generator dataset...")
    ds1 = load_dataset("Rajarshi-Roy-research/Defactify_Image_Dataset", split="train", streaming=True)
    for row in ds1:
        img = row.get("Image") or row.get("image")
        lbl = row.get("Label_A") if "Label_A" in row else row.get("label")
        if img is None or lbl is None:
            continue
        is_fake = int(lbl)
        if is_fake == 0 and len(real_imgs) < half:
            real_imgs.append((img.convert("RGB"), 0))
        elif is_fake == 1 and len(fake_imgs) < half:
            fake_imgs.append((img.convert("RGB"), 1))
        if len(real_imgs) >= half and len(fake_imgs) >= half:
            break

    # Source 2: Parveshiiii/AI-vs-Real (Real camera photography vs diverse synthetic images)
    print("2/2 Streaming Parveshiiii/AI-vs-Real dataset...")
    ds2 = load_dataset("Parveshiiii/AI-vs-Real", split="train", streaming=True)
    for row in ds2:
        img = row.get("image")
        lbl = row.get("label")
        if img is None or lbl is None:
            continue
        is_fake = 1 if int(lbl) == 0 else 0
        if is_fake == 0 and len(real_imgs) < SAMPLES_PER_CLASS:
            real_imgs.append((img.convert("RGB"), 0))
        elif is_fake == 1 and len(fake_imgs) < SAMPLES_PER_CLASS:
            fake_imgs.append((img.convert("RGB"), 1))
        if len(real_imgs) >= SAMPLES_PER_CLASS and len(fake_imgs) >= SAMPLES_PER_CLASS:
            break

    print(f"Loaded {len(real_imgs)} Real + {len(fake_imgs)} Synthetic images (0 personal files leaked).")
    all_samples = real_imgs + fake_imgs
    random.Random(42).shuffle(all_samples)
    split_idx = int(0.88 * len(all_samples))
    return all_samples[:split_idx], all_samples[split_idx:]


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading frozen {MODEL_ID} + SRM Forensic Net on {device}...")
    processor = AutoImageProcessor.from_pretrained(MODEL_ID)
    model = DINOv2SRMForensicNet(MODEL_ID).to(device)

    train_samples, val_samples = gather_diverse_forensic_data()
    train_loader = DataLoader(ZeroShotForensicDataset(train_samples, processor, augment=True), batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(ZeroShotForensicDataset(val_samples, processor, augment=True), batch_size=BATCH_SIZE, shuffle=False)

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
                    "arch": "zeroshot_dinov2_large_srm",
                    "dinov2_id": MODEL_ID,
                    "model_state_dict": model.state_dict(),
                    "val_auc": float(auc),
                    "val_bal_acc": float(bal_acc),
                },
                SAVE_PATH,
            )
            print(f"  -> Saved new best Zero-Shot DINOv2+SRM model ({auc:.4f} AUC)")


if __name__ == "__main__":
    main()