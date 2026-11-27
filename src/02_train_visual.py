import os
import random
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import timm
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from tqdm import tqdm

# Configuration
SPLITS_PATH = Path("data/splits.csv")
MODEL_SAVE_PATH = Path("models/visual_efficientnet_b0.pt")
EMBED_SAVE_PATH = Path("data/embeddings/visual_features.pt")

NUM_FRAMES = 4
IMG_SIZE = 224
BATCH_SIZE = 16          # Fits comfortably in 6GB VRAM with 4 frames/video
ACCUM_STEPS = 2          # Effective batch size = 32
EPOCHS = 8
LR = 3e-4
WEIGHT_DECAY = 1e-4
NUM_WORKERS = 4          # Safe for Windows multiprocessing
SEED = 42


def seed_everything(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def sample_four_frames(video_path: str, img_size: int = 224) -> list[np.ndarray]:
    """Extracts 4 evenly spaced RGB frames from a video file."""
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    frames = []
    if total_frames > 0:
        # Sample at 15%, 38%, 62%, 85% to avoid black fade-in/fade-out edges
        indices = np.linspace(
            max(0, int(total_frames * 0.10)),
            max(0, total_frames - 1),
            NUM_FRAMES,
            dtype=int,
        )
        for idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ret, frame = cap.read()
            if ret and frame is not None:
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frame = cv2.resize(frame, (img_size, img_size), interpolation=cv2.INTER_AREA)
                frames.append(frame)

    cap.release()

    # Fallback padding if video had fewer readable frames
    if len(frames) == 0:
        frames = [np.zeros((img_size, img_size, 3), dtype=np.uint8) for _ in range(NUM_FRAMES)]
    while len(frames) < NUM_FRAMES:
        frames.append(frames[-1].copy())

    return frames[:NUM_FRAMES]


class DeepfakeVideoDataset(Dataset):
    def __init__(self, df: pd.DataFrame, is_train: bool = False):
        self.df = df.reset_index(drop=True)
        self.is_train = is_train

        if is_train:
            self.transform = transforms.Compose([
                transforms.ToPILImage(),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.1),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ])
        else:
            self.transform = transforms.Compose([
                transforms.ToPILImage(),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ])

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        frames = sample_four_frames(row["video_path"], IMG_SIZE)

        # Apply consistent horizontal flip across all 4 frames of the same video
        do_flip = self.is_train and (random.random() < 0.5)
        tensors = []
        for f in frames:
            if do_flip:
                f = np.fliplr(f).copy()
            # Use deterministic transform without double-flipping
            t = self.transform(f) if not self.is_train else transforms.Compose([
                transforms.ToPILImage(),
                transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.1),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ])(f)
            tensors.append(t)

        video_tensor = torch.stack(tensors, dim=0)  # [4, 3, 224, 224]
        label = torch.tensor(row["label"], dtype=torch.float32)
        return video_tensor, label, str(row["sample_id"]), str(row["split"])


class VisualDeepfakeNet(nn.Module):
    def __init__(self, pretrained: bool = True, dropout: float = 0.3):
        super().__init__()
        self.backbone = timm.create_model("efficientnet_b0", pretrained=pretrained, num_classes=0)
        self.embed_dim = self.backbone.num_features  # 1280
        self.head = nn.Sequential(
            nn.LayerNorm(self.embed_dim),
            nn.Dropout(dropout),
            nn.Linear(self.embed_dim, 1),
        )

    def forward(self, x):
        # x shape: [B, T, C, H, W] where T=4
        b, t, c, h, w = x.shape
        x = x.view(b * t, c, h, w)
        frame_embeds = self.backbone(x)                  # [B*T, 1280]
        frame_embeds = frame_embeds.view(b, t, -1)       # [B, 4, 1280]
        video_embed = frame_embeds.mean(dim=1)           # [B, 1280] temporal mean pooling
        logit = self.head(video_embed).squeeze(-1)       # [B]
        return logit, video_embed


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    all_probs, all_labels = [], []

    for videos, labels, _, _ in loader:
        videos = videos.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        with torch.amp.autocast("cuda"):
            logits, _ = model(videos)
            loss = criterion(logits, labels)

        total_loss += loss.item() * videos.size(0)
        probs = torch.sigmoid(logits).cpu().numpy()
        all_probs.extend(probs.tolist())
        all_labels.extend(labels.cpu().numpy().tolist())

    avg_loss = total_loss / len(loader.dataset)
    preds = [1 if p >= 0.5 else 0 for p in all_probs]

    metrics = {
        "loss": avg_loss,
        "acc": accuracy_score(all_labels, preds),
        "precision": precision_score(all_labels, preds, zero_division=0),
        "recall": recall_score(all_labels, preds, zero_division=0),
        "f1": f1_score(all_labels, preds, zero_division=0),
        "auc": roc_auc_score(all_labels, all_probs),
    }
    return metrics


@torch.no_grad()
def export_all_features(model, df: pd.DataFrame, device):
    model.eval()
    EMBED_SAVE_PATH.parent.mkdir(parents=True, exist_ok=True)
    full_ds = DeepfakeVideoDataset(df, is_train=False)
    full_loader = DataLoader(
        full_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True
    )

    features_dict = {}
    print("\nExtracting [1280] visual embeddings for ALL train/val/test samples...")
    for videos, labels, sample_ids, splits in tqdm(full_loader):
        videos = videos.to(device, non_blocking=True)
        with torch.amp.autocast("cuda"):
            logits, embeds = model(videos)

        probs = torch.sigmoid(logits)
        embeds_cpu = embeds.float().cpu()
        logits_cpu = logits.float().cpu().tolist()
        probs_cpu = probs.float().cpu().tolist()
        labels_cpu = labels.int().cpu().tolist()

        for sid, emb, lg, pr, lbl, sp in zip(
            sample_ids, embeds_cpu, logits_cpu, probs_cpu, labels_cpu, splits
        ):
            features_dict[sid] = {
                "embedding": emb,        # [1280] float32 CPU tensor
                "logit": float(lg),
                "prob": float(pr),
                "label": int(lbl),
                "split": str(sp),
            }

    torch.save(features_dict, EMBED_SAVE_PATH)
    print(f"Saved {len(features_dict)} visual feature entries to {EMBED_SAVE_PATH}")


def main():
    seed_everything(SEED)
    MODEL_SAVE_PATH.parent.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training Visual Branch (EfficientNet-B0, 4 frames) on: {device}")

    df = pd.read_csv(SPLITS_PATH)
    train_df = df[df["split"] == "train"]
    val_df = df[df["split"] == "val"]
    test_df = df[df["split"] == "test"]

    train_loader = DataLoader(
        DeepfakeVideoDataset(train_df, is_train=True),
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=True,
        drop_last=True,
    )
    val_loader = DataLoader(
        DeepfakeVideoDataset(val_df, is_train=False),
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=True,
    )
    test_loader = DataLoader(
        DeepfakeVideoDataset(test_df, is_train=False),
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=True,
    )

    model = VisualDeepfakeNet(pretrained=True, dropout=0.3).to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda")

    best_val_auc = 0.0

    for epoch in range(1, EPOCHS + 1):
        model.train()
        running_loss = 0.0
        optimizer.zero_grad()

        pbar = tqdm(enumerate(train_loader), total=len(train_loader), desc=f"Epoch {epoch}/{EPOCHS}")
        for step, (videos, labels, _, _) in pbar:
            videos = videos.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            with torch.amp.autocast("cuda"):
                logits, _ = model(videos)
                loss = criterion(logits, labels) / ACCUM_STEPS

            scaler.scale(loss).backward()

            if (step + 1) % ACCUM_STEPS == 0 or (step + 1) == len(train_loader):
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()

            running_loss += loss.item() * ACCUM_STEPS * videos.size(0)
            pbar.set_postfix({"train_loss": f"{loss.item() * ACCUM_STEPS:.4f}"})

        scheduler.step()
        train_loss = running_loss / len(train_loader.dataset)
        val_metrics = evaluate(model, val_loader, criterion, device)

        print(
            f"Epoch {epoch}/{EPOCHS} | Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_metrics['loss']:.4f} | Val Acc: {val_metrics['acc']*100:.2f}% | "
            f"Val F1: {val_metrics['f1']:.4f} | Val AUC: {val_metrics['auc']:.4f}"
        )

        if val_metrics["auc"] > best_val_auc:
            best_val_auc = val_metrics["auc"]
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "best_val_auc": best_val_auc,
                    "epoch": epoch,
                    "num_frames": NUM_FRAMES,
                    "img_size": IMG_SIZE,
                },
                MODEL_SAVE_PATH,
            )
            print(f"  --> Saved new best model (Val AUC: {best_val_auc:.4f})")

    # Load best checkpoint for final Test Evaluation & Embedding Export
    print("\nLoading best visual checkpoint for final test evaluation...")
    ckpt = torch.load(MODEL_SAVE_PATH, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])

    test_metrics = evaluate(model, test_loader, criterion, device)
    print("\n================ VISUAL BRANCH TEST RESULTS ================")
    print(f"Accuracy  : {test_metrics['acc']*100:.2f}%")
    print(f"Precision : {test_metrics['precision']:.4f}")
    print(f"Recall    : {test_metrics['recall']:.4f}")
    print(f"F1-Score  : {test_metrics['f1']:.4f}")
    print(f"ROC-AUC   : {test_metrics['auc']:.4f}")
    print("============================================================")

    export_all_features(model, df, device)


if __name__ == "__main__":
    main()