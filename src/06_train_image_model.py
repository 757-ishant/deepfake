from io import BytesIO
import random
from pathlib import Path
import numpy as np
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset, Image as HFImage
from PIL import Image
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from tqdm import tqdm

MODEL_SAVE_PATH = Path("models/image_efficientnet_b0.pt")  # Keep same filename so inference.py loads it seamlessly
SAMPLES_PER_CLASS = 3000  # 3000 REAL + 3000 FULL_SYNTHETIC = 6000 images
IMG_SIZE = 320
BATCH_SIZE = 16
GRAD_ACCUM = 2  # Effective batch size = 32 (fits easily in 6GB VRAM)
EPOCHS = 8
LR = 1e-4
SEED = 42


def seed_everything(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class MildJPEGCompression:
    """Realistic social-media JPEG compression without destroying high-frequency forensic cues."""
    def __init__(self, p: float = 0.50, min_q: int = 65, max_q: int = 98):
        self.p = p
        self.min_q = min_q
        self.max_q = max_q

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() < self.p:
            buf = BytesIO()
            img.save(buf, format="JPEG", quality=random.randint(self.min_q, self.max_q))
            buf.seek(0)
            return Image.open(buf).convert("RGB")
        return img


class PILImageDataset(Dataset):
    def __init__(self, images, labels, transform):
        self.images = images
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        x = self.transform(self.images[idx])
        y = torch.tensor(self.labels[idx], dtype=torch.float32)
        return x, y


class DualStreamForensicImageNet(nn.Module):
    """
    Combines ConvNeXt-Tiny semantic RGB features with a learnable 3x3 SRM/High-Pass
    noise residual branch to capture AI diffusion & upsampling artifacts.
    """
    def __init__(self, pretrained: bool = True, dropout: float = 0.35):
        super().__init__()
        self.rgb_backbone = timm.create_model("convnext_tiny", pretrained=pretrained, num_classes=0)
        # High-pass forensic residual extractor
        self.hpf = nn.Conv2d(3, 16, kernel_size=3, padding=1, bias=False)
        with torch.no_grad():
            kernel = torch.tensor([[-1.0, -1.0, -1.0], [-1.0, 8.0, -1.0], [-1.0, -1.0, -1.0]]) / 8.0
            for i in range(16):
                self.hpf.weight[i, i % 3] = kernel

        self.noise_net = nn.Sequential(
            nn.BatchNorm2d(16),
            nn.GELU(),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.GELU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.GELU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
        )
        in_dim = self.rgb_backbone.num_features + 64  # 768 + 64 = 832
        self.head = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Dropout(dropout),
            nn.Linear(in_dim, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rgb_feat = self.rgb_backbone(x)
        noise_feat = self.noise_net(self.hpf(x))
        return self.head(torch.cat([rgb_feat, noise_feat], dim=-1)).squeeze(-1)


def find_best_threshold(y_true, probs):
    best_t, best_bal = 0.5, 0.0
    for t in np.linspace(0.25, 0.75, 51):
        preds = [1 if p >= t else 0 for p in probs]
        bal = balanced_accuracy_score(y_true, preds)
        if bal > best_bal:
            best_bal = bal
            best_t = float(t)
    return best_t, best_bal


def main():
    seed_everything(SEED)
    MODEL_SAVE_PATH.parent.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"Streaming {SAMPLES_PER_CLASS * 2} clean REAL vs FULL_SYNTHETIC images (512px)...")
    stream = load_dataset("Zlatan-Ye/OmniFake-SET", name="image", split="train", streaming=True)
    stream = stream.cast_column("image", HFImage(decode=True))

    images, labels = [], []
    counts = {0: 0, 1: 0}
    pbar = tqdm(total=SAMPLES_PER_CLASS * 2)

    for row in stream:
        lbl_str = str(row["label"]).strip().upper()
        if lbl_str == "REAL":
            y = 0
        elif lbl_str == "FULL_SYNTHETIC":
            y = 1
        else:
            continue  # Exclude tiny local TAMPERED edits so global image features stay sharp

        if counts[y] >= SAMPLES_PER_CLASS:
            if counts[0] >= SAMPLES_PER_CLASS and counts[1] >= SAMPLES_PER_CLASS:
                break
            continue

        # Preserve native texture detail at 448px instead of crushing to 224px
        pil_im = row["image"].convert("RGB").resize((448, 448), Image.BICUBIC)
        images.append(pil_im)
        labels.append(y)
        counts[y] += 1
        pbar.update(1)
    pbar.close()

    X_tr, X_val, y_tr, y_val = train_test_split(
        images, labels, test_size=0.15, random_state=SEED, stratify=labels
    )

    train_tf = transforms.Compose([
        MildJPEGCompression(p=0.50, min_q=65, max_q=98),
        transforms.RandomCrop(IMG_SIZE),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    val_tf = transforms.Compose([
        MildJPEGCompression(p=0.40, min_q=70, max_q=98),
        transforms.CenterCrop(IMG_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    tr_loader = DataLoader(PILImageDataset(X_tr, y_tr, train_tf), batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(PILImageDataset(X_val, y_val, val_tf), batch_size=BATCH_SIZE, shuffle=False)

    model = DualStreamForensicImageNet(pretrained=True).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    criterion = nn.BCEWithLogitsLoss()
    scaler = torch.amp.GradScaler("cuda")

    best_auc = 0.0
    for epoch in range(1, EPOCHS + 1):
        model.train()
        optimizer.zero_grad()
        for step, (xb, yb) in enumerate(tqdm(tr_loader, desc=f"Epoch {epoch}/{EPOCHS}"), start=1):
            xb, yb = xb.to(device), yb.to(device)
            yb_smooth = yb * 0.94 + 0.03
            with torch.amp.autocast("cuda"):
                loss = criterion(model(xb), yb_smooth) / GRAD_ACCUM
            scaler.scale(loss).backward()
            if step % GRAD_ACCUM == 0 or step == len(tr_loader):
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
        scheduler.step()

        model.eval()
        probs, trues = [], []
        with torch.no_grad():
            for xb, yb in val_loader:
                xb = xb.to(device)
                with torch.amp.autocast("cuda"):
                    p = torch.sigmoid(model(xb)).cpu().numpy().tolist()
                probs.extend(p)
                trues.extend(yb.numpy().tolist())

        auc = roc_auc_score(trues, probs)
        best_t, bal_acc = find_best_threshold(trues, probs)
        print(f"Epoch {epoch}/{EPOCHS} | Val AUC: {auc:.4f} | Balanced Acc: {bal_acc*100:.2f}% (Optimal Thresh: {best_t:.2f})")

        if auc >= best_auc:
            best_auc = auc
            torch.save(
                {
                    "arch": "dual_convnext_tiny_320",
                    "img_size": IMG_SIZE,
                    "model_state_dict": model.state_dict(),
                    "val_auc": best_auc,
                    "optimal_threshold": best_t,
                },
                MODEL_SAVE_PATH,
            )

    print(f"Saved Dual-Stream ConvNeXt Image Model to {MODEL_SAVE_PATH} (Best Val AUC: {best_auc:.4f})")


if __name__ == "__main__":
    main()