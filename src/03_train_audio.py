import random
from pathlib import Path
import numpy as np
import pandas as pd
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from transformers import Wav2Vec2Model
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from tqdm import tqdm

SPLITS_PATH = Path("data/splits.csv")
MODEL_SAVE_PATH = Path("models/audio_wav2vec2.pt")
EMBED_SAVE_PATH = Path("data/embeddings/audio_features.pt")

MODEL_NAME = "facebook/wav2vec2-base"
SAMPLE_RATE = 16000
MAX_SECONDS = 8.0                     # Doubled context window (128,000 samples)
MAX_LEN = int(SAMPLE_RATE * MAX_SECONDS)
BATCH_SIZE = 8                        # Safe for 8s audio inside 6GB VRAM
ACCUM_STEPS = 4                       # Effective batch size = 32
EPOCHS = 10
BACKBONE_LR = 3e-5                    # Gentle LR prevents pretrained feature forgetting
HEAD_LR = 3e-4
NUM_WORKERS = 4
SEED = 42


def seed_everything(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_audio_fixed(wav_path: str, is_train: bool = False) -> np.ndarray:
    try:
        wav, sr = sf.read(wav_path, dtype="float32")
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
    except Exception:
        return np.zeros(MAX_LEN, dtype=np.float32)

    if len(wav) == 0:
        return np.zeros(MAX_LEN, dtype=np.float32)

    peak = np.max(np.abs(wav))
    if peak > 1e-6:
        wav = wav / peak

    if len(wav) > MAX_LEN:
        if is_train:
            start = random.randint(0, len(wav) - MAX_LEN)
        else:
            start = (len(wav) - MAX_LEN) // 2
        wav = wav[start : start + MAX_LEN]
    elif len(wav) < MAX_LEN:
        wav = np.pad(wav, (0, MAX_LEN - len(wav)), mode="constant")

    # Light waveform noise/gain augmentation during training
    if is_train:
        gain = random.uniform(0.85, 1.15)
        wav = wav * gain
        if random.random() < 0.3:
            wav = wav + np.random.normal(0.0, 0.003, size=wav.shape).astype(np.float32)

    return wav.astype(np.float32)


class DeepfakeAudioDataset(Dataset):
    def __init__(self, df: pd.DataFrame, is_train: bool = False):
        self.df = df.reset_index(drop=True)
        self.is_train = is_train

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        wav = load_audio_fixed(row["wav_path"], is_train=self.is_train)
        label = torch.tensor(row["label"], dtype=torch.float32)
        return torch.from_numpy(wav), label, str(row["sample_id"]), str(row["split"])


class AttentiveStatsPooling(nn.Module):
    """Computes attention-weighted mean + standard deviation over temporal frames."""
    def __init__(self, in_dim: int):
        super().__init__()
        self.attn = nn.Sequential(
            nn.Linear(in_dim, 128),
            nn.Tanh(),
            nn.Linear(128, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, D]
        weights = F.softmax(self.attn(x), dim=1)               # [B, T, 1]
        mean = torch.sum(x * weights, dim=1)                   # [B, D]
        var = torch.sum(((x - mean.unsqueeze(1)) ** 2) * weights, dim=1)
        std = torch.sqrt(var.clamp(min=1e-6))                  # [B, D]
        return torch.cat([mean, std], dim=-1)                  # [B, 2*D]


class AudioDeepfakeNet(nn.Module):
    def __init__(self, model_name: str = MODEL_NAME, dropout: float = 0.3):
        super().__init__()
        self.backbone = Wav2Vec2Model.from_pretrained(model_name)
        self.backbone.freeze_feature_encoder()
        hidden_dim = self.backbone.config.hidden_size            # 768
        self.pool = AttentiveStatsPooling(hidden_dim)
        self.embed_dim = hidden_dim * 2                        # 1536
        self.proj = nn.Sequential(
            nn.LayerNorm(self.embed_dim),
            nn.Dropout(dropout),
            nn.Linear(self.embed_dim, 768),
            nn.GELU(),
        )
        self.classifier = nn.Sequential(
            nn.LayerNorm(768),
            nn.Dropout(dropout),
            nn.Linear(768, 1),
        )

    def forward(self, input_values):
        outputs = self.backbone(input_values)
        hidden = outputs.last_hidden_state                     # [B, T_frames, 768]
        stats = self.pool(hidden)                              # [B, 1536]
        pooled = self.proj(stats)                              # [B, 768]
        logit = self.classifier(pooled).squeeze(-1)            # [B]
        return logit, pooled


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    all_probs, all_labels = [], []

    for wavs, labels, _, _ in loader:
        wavs = wavs.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        with torch.amp.autocast("cuda"):
            logits, _ = model(wavs)
            loss = criterion(logits, labels)

        total_loss += loss.item() * wavs.size(0)
        probs = torch.sigmoid(logits).cpu().numpy()
        all_probs.extend(probs.tolist())
        all_labels.extend(labels.cpu().numpy().tolist())

    avg_loss = total_loss / len(loader.dataset)
    preds = [1 if p >= 0.5 else 0 for p in all_probs]
    return {
        "loss": avg_loss,
        "acc": accuracy_score(all_labels, preds),
        "precision": precision_score(all_labels, preds, zero_division=0),
        "recall": recall_score(all_labels, preds, zero_division=0),
        "f1": f1_score(all_labels, preds, zero_division=0),
        "auc": roc_auc_score(all_labels, all_probs),
    }


@torch.no_grad()
def export_all_features(model, df: pd.DataFrame, device):
    model.eval()
    EMBED_SAVE_PATH.parent.mkdir(parents=True, exist_ok=True)
    full_loader = DataLoader(
        DeepfakeAudioDataset(df, is_train=False),
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=True,
    )

    features_dict = {}
    print("\nExtracting [768] audio embeddings for ALL train/val/test samples...")
    for wavs, labels, sample_ids, splits in tqdm(full_loader):
        wavs = wavs.to(device, non_blocking=True)
        with torch.amp.autocast("cuda"):
            logits, embeds = model(wavs)

        probs = torch.sigmoid(logits)
        embeds_cpu = embeds.float().cpu()
        logits_cpu = logits.float().cpu().tolist()
        probs_cpu = probs.float().cpu().tolist()
        labels_cpu = labels.int().cpu().tolist()

        for sid, emb, lg, pr, lbl, sp in zip(
            sample_ids, embeds_cpu, logits_cpu, probs_cpu, labels_cpu, splits
        ):
            features_dict[sid] = {
                "embedding": emb,
                "logit": float(lg),
                "prob": float(pr),
                "label": int(lbl),
                "split": str(sp),
            }

    torch.save(features_dict, EMBED_SAVE_PATH)
    print(f"Saved {len(features_dict)} audio feature entries to {EMBED_SAVE_PATH}")


def main():
    seed_everything(SEED)
    MODEL_SAVE_PATH.parent.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training Upgraded Audio Branch (Wav2Vec2 + AttentiveStatsPooling, 8s) on: {device}")

    df = pd.read_csv(SPLITS_PATH)
    train_loader = DataLoader(
        DeepfakeAudioDataset(df[df["split"] == "train"], is_train=True),
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=True,
        drop_last=True,
    )
    val_loader = DataLoader(
        DeepfakeAudioDataset(df[df["split"] == "val"], is_train=False),
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=True,
    )
    test_loader = DataLoader(
        DeepfakeAudioDataset(df[df["split"] == "test"], is_train=False),
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=True,
    )

    model = AudioDeepfakeNet(MODEL_NAME, dropout=0.3).to(device)
    criterion = nn.BCEWithLogitsLoss()

    # Differential learning rates: lower for pretrained Wav2Vec2, higher for pooling/head
    optimizer = torch.optim.AdamW(
        [
            {"params": model.backbone.parameters(), "lr": BACKBONE_LR},
            {"params": model.pool.parameters(), "lr": HEAD_LR},
            {"params": model.proj.parameters(), "lr": HEAD_LR},
            {"params": model.classifier.parameters(), "lr": HEAD_LR},
        ],
        weight_decay=1e-4,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda")

    best_val_auc = 0.0

    for epoch in range(1, EPOCHS + 1):
        model.train()
        running_loss = 0.0
        optimizer.zero_grad()

        pbar = tqdm(enumerate(train_loader), total=len(train_loader), desc=f"Epoch {epoch}/{EPOCHS}")
        for step, (wavs, labels, _, _) in pbar:
            wavs = wavs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            with torch.amp.autocast("cuda"):
                logits, _ = model(wavs)
                loss = criterion(logits, labels) / ACCUM_STEPS

            scaler.scale(loss).backward()
            if (step + 1) % ACCUM_STEPS == 0 or (step + 1) == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()

            running_loss += loss.item() * ACCUM_STEPS * wavs.size(0)
            pbar.set_postfix({"train_loss": f"{loss.item() * ACCUM_STEPS:.4f}"})

        scheduler.step()
        train_loss = running_loss / len(train_loader.dataset)
        val_metrics = evaluate(model, val_loader, criterion, device)

        print(
            f"Epoch {epoch}/{EPOCHS} | Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_metrics['loss']:.4f} | Val Acc: {val_metrics['acc']*100:.2f}% | "
            f"Val F1: {val_metrics['f1']:.4f} | Val AUC: {val_metrics['auc']:.4f}"
        )

        if val_metrics["auc"] >= best_val_auc:
            best_val_auc = val_metrics["auc"]
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "model_name": MODEL_NAME,
                    "best_val_auc": best_val_auc,
                    "epoch": epoch,
                    "max_seconds": MAX_SECONDS,
                    "arch": "attentive_stats_pooling",
                },
                MODEL_SAVE_PATH,
            )
            print(f"  --> Saved new best audio model (Val AUC: {best_val_auc:.4f})")

    ckpt = torch.load(MODEL_SAVE_PATH, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])

    test_metrics = evaluate(model, test_loader, criterion, device)
    print("\n================ UPGRADED AUDIO TEST RESULTS ================")
    print(f"Accuracy  : {test_metrics['acc']*100:.2f}%")
    print(f"Precision : {test_metrics['precision']:.4f}")
    print(f"Recall    : {test_metrics['recall']:.4f}")
    print(f"F1-Score  : {test_metrics['f1']:.4f}")
    print(f"ROC-AUC   : {test_metrics['auc']:.4f}")
    print("=============================================================")

    export_all_features(model, df, device)


if __name__ == "__main__":
    main()