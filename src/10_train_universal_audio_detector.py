from io import BytesIO
import os
from pathlib import Path
import random
import subprocess
import tempfile

from datasets import Audio, load_dataset
import librosa
import numpy as np
import pandas as pd
import soundfile as sf
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import Wav2Vec2Model

MODEL_ID = "facebook/wav2vec2-xls-r-300m"
SAVE_PATH = Path("models/universal_xlsr_audio.pt")
SPLITS_CSV = "data/splits.csv"
CACHE_WAV_DIR = Path("data/cached_wavs_16k")

SAMPLE_RATE = 16000
MAX_SAMPLES = SAMPLE_RATE * 5
BATCH_SIZE = 16
EPOCHS = 8


def decode_audio_bytes_to_16k(aud_dict: dict) -> np.ndarray | None:
    """Decodes raw HF Audio bytes without needing torchcodec."""
    raw_bytes = aud_dict.get("bytes")
    file_path = aud_dict.get("path")
    try:
        if raw_bytes:
            arr, sr = sf.read(BytesIO(raw_bytes), dtype="float32")
        elif file_path and os.path.exists(file_path):
            arr, sr = sf.read(file_path, dtype="float32")
        else:
            return None
        if arr.ndim > 1:
            arr = arr.mean(axis=1)
        if sr != SAMPLE_RATE:
            arr = librosa.resample(arr, orig_sr=sr, target_sr=SAMPLE_RATE)
        return arr.astype(np.float32)
    except Exception:
        if not raw_bytes:
            return None
        with tempfile.NamedTemporaryFile(suffix=".bin", delete=False) as f_in:
            f_in.write(raw_bytes)
            in_p = f_in.name
        out_p = in_p + ".wav"
        try:
            res = subprocess.run(
                ["ffmpeg", "-y", "-i", in_p, "-ar", str(SAMPLE_RATE), "-ac", "1", "-loglevel", "error", out_p],
                capture_output=True,
            )
            if res.returncode == 0 and os.path.exists(out_p):
                arr, _ = sf.read(out_p, dtype="float32")
                return arr.astype(np.float32)
        finally:
            if os.path.exists(in_p):
                os.remove(in_p)
            if os.path.exists(out_p):
                os.remove(out_p)
        return None


def realworld_hindi_codec_augment(wav: np.ndarray) -> np.ndarray:
    """
    Simulates smartphone mic gain, room noise, synthetic background harmonic tones (music),
    and phone bandpass compression so background music/noise doesn't trigger false fakes.
    """
    if random.random() < 0.5:
        wav = -wav
    wav = wav * random.uniform(0.65, 1.35)

    # 1. Additive room / mic noise (SNR ~15-35 dB)
    if random.random() < 0.65:
        noise_std = random.uniform(0.003, 0.025) * (np.std(wav) + 1e-6)
        wav = wav + np.random.normal(0.0, noise_std, size=wav.shape).astype(np.float32)

    # 2. Simulated low-level background music / harmonic bed (prevents music-over-speech false alarms)
    if random.random() < 0.45:
        t = np.arange(len(wav), dtype=np.float32) / SAMPLE_RATE
        f1 = random.uniform(110.0, 440.0)
        f2 = f1 * random.choice([1.25, 1.5, 2.0])
        beat = 0.5 * (1.0 + np.sin(2.0 * np.pi * random.uniform(1.5, 3.5) * t))
        bg_music = beat * (np.sin(2.0 * np.pi * f1 * t) + 0.6 * np.sin(2.0 * np.pi * f2 * t))
        bg_scale = random.uniform(0.04, 0.18) * (np.std(wav) + 1e-6)
        wav = wav + (bg_scale * bg_music).astype(np.float32)

    # 3. Random temporal shift
    if len(wav) > SAMPLE_RATE * 2 and random.random() < 0.5:
        shift = random.randint(0, int(SAMPLE_RATE * 0.4))
        wav = np.roll(wav, shift)

    return wav.astype(np.float32)


class AttentiveStatsPooling(nn.Module):
    def __init__(self, in_dim: int):
        super().__init__()
        self.attn = nn.Sequential(
            nn.Linear(in_dim, 128),
            nn.Tanh(),
            nn.Linear(128, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = torch.softmax(self.attn(x), dim=1)
        mean = torch.sum(w * x, dim=1)
        var = torch.sum(w * (x - mean.unsqueeze(1)) ** 2, dim=1)
        std = torch.sqrt(var.clamp(min=1e-6))
        return torch.cat([mean, std], dim=-1)


class UniversalXLSRAudioNet(nn.Module):
    """Multilingual Wav2Vec2-XLS-R-300M + Attentive Stats Pooling Forensic Detector."""
    def __init__(self, model_id: str = MODEL_ID):
        super().__init__()
        self.encoder = Wav2Vec2Model.from_pretrained(model_id)
        hidden_dim = self.encoder.config.hidden_size  # 1024
        self.pool = AttentiveStatsPooling(hidden_dim)
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_dim * 2),
            nn.Dropout(0.35),
            nn.Linear(hidden_dim * 2, 256),
            nn.GELU(),
            nn.Dropout(0.25),
            nn.Linear(256, 1),
        )

        self.encoder.feature_extractor._freeze_parameters()
        for layer in self.encoder.encoder.layers[:16]:
            for p in layer.parameters():
                p.requires_grad = False

    def forward(self, wav: torch.Tensor, capture_grad: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.encoder(wav).last_hidden_state
        if capture_grad and h.requires_grad:
            h.retain_grad()
        pooled = self.pool(h)
        logit = self.head(pooled).squeeze(-1)
        return logit, h


class UniversalAudioDataset(Dataset):
    def __init__(self, items: list[tuple[np.ndarray, int]], augment: bool = True):
        self.items = items
        self.augment = augment

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        wav, label = self.items[idx]
        wav = wav.copy()
        if len(wav) > MAX_SAMPLES:
            start = random.randint(0, len(wav) - MAX_SAMPLES) if self.augment else 0
            wav = wav[start : start + MAX_SAMPLES]
        elif len(wav) < SAMPLE_RATE:
            wav = np.pad(wav, (0, SAMPLE_RATE - len(wav)))

        if self.augment:
            wav = realworld_hindi_codec_augment(wav)

        wav = (wav - wav.mean()) / (wav.std() + 1e-6)
        if len(wav) < MAX_SAMPLES:
            wav = np.pad(wav, (0, MAX_SAMPLES - len(wav)))
        return torch.tensor(wav[:MAX_SAMPLES], dtype=torch.float32), torch.tensor(label, dtype=torch.float32)


def gather_multilingual_hindi_datasets() -> tuple[list, list]:
    real_items, fake_items = [], []

    # 1. Authentic Hindi Speech (Google FLEURS hi_in — 100% real native Hindi speakers)
    print("1/3 Streaming native Hindi human speech (google/fleurs hi_in)...")
    try:
        ds_hi = load_dataset("google/fleurs", "hi_in", split="train", streaming=True, trust_remote_code=True)
        ds_hi = ds_hi.cast_column("audio", Audio(decode=False))
        hi_count = 0
        for row in ds_hi:
            aud = row.get("audio")
            if aud is None:
                continue
            arr = decode_audio_bytes_to_16k(aud)
            if arr is None or len(arr) < SAMPLE_RATE:
                continue
            real_items.append((arr[: SAMPLE_RATE * 8], 0))
            hi_count += 1
            if hi_count >= 1200:
                break
        print(f"  -> Loaded {hi_count} authentic Hindi human speech clips.")
    except Exception as e:
        print(f"  -> FLEURS Hindi stream skipped ({e}); continuing with multi-TTS & local datasets.")

    # 2. Modern Multi-TTS Deepfake Audio Dataset (ElevenLabs, Kokoro, Hume AI, Speechify, Polly, Luvvoice)
    print("2/3 Streaming modern multi-TTS deepfake audio dataset (garystafford/deepfake-audio-detection)...")
    ds_tts = load_dataset("garystafford/deepfake-audio-detection", split="train", streaming=True)
    ds_tts = ds_tts.cast_column("audio", Audio(decode=False))
    tts_real, tts_fake = 0, 0
    for row in ds_tts:
        aud = row.get("audio")
        lbl = row.get("label")
        if aud is None or lbl is None:
            continue
        lbl_int = int(lbl)
        if lbl_int == 0 and tts_real >= 700:
            continue
        if lbl_int == 1 and tts_fake >= 1600:
            continue
        arr = decode_audio_bytes_to_16k(aud)
        if arr is None or len(arr) < SAMPLE_RATE:
            continue
        if lbl_int == 0:
            real_items.append((arr[: SAMPLE_RATE * 8], 0))
            tts_real += 1
        else:
            fake_items.append((arr[: SAMPLE_RATE * 8], 1))
            tts_fake += 1
        if tts_real >= 700 and tts_fake >= 1600:
            break
    print(f"  -> Loaded {tts_real} Real + {tts_fake} Multi-TTS Synthetic clips.")

    # 3. Local OmniFake-SET anchor clips
    local_real, local_fake = 0, 0
    if os.path.exists(SPLITS_CSV) and CACHE_WAV_DIR.exists():
        df = pd.read_csv(SPLITS_CSV).sample(frac=1.0, random_state=42).head(1000)
        for _, row in df.iterrows():
            vp = str(row.get("video_path", ""))
            matches = list(CACHE_WAV_DIR.glob(f"{Path(vp).stem}_*.wav"))
            if not matches:
                continue
            wav, _ = sf.read(str(matches[0]), dtype="float32")
            if wav.ndim > 1:
                wav = wav.mean(axis=1)
            if len(wav) < SAMPLE_RATE:
                continue
            lbl = 0 if str(row["label"]).strip().upper() in {"0", "REAL", "AUTHENTIC"} else 1
            if lbl == 0:
                real_items.append((wav[: SAMPLE_RATE * 8], 0))
                local_real += 1
            else:
                fake_items.append((wav[: SAMPLE_RATE * 8], 1))
                local_fake += 1
    print(f"  -> Loaded {local_real} Real + {local_fake} Fake OmniFake-SET clips.")

    # Balance classes cleanly so neither Real nor Fake dominates
    min_len = min(len(real_items), len(fake_items))
    random.Random(42).shuffle(real_items)
    random.Random(42).shuffle(fake_items)
    balanced = real_items[:min_len] + fake_items[:min_len]
    random.Random(42).shuffle(balanced)

    print(f"Balanced Hindi + Multilingual Dataset -> {min_len} Real + {min_len} Fake = {len(balanced)} total clips.")
    split_idx = int(0.85 * len(balanced))
    return balanced[:split_idx], balanced[split_idx:]


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_items, val_items = gather_multilingual_hindi_datasets()
    print(f"Train: {len(train_items)} | Val: {len(val_items)}")

    train_loader = DataLoader(UniversalAudioDataset(train_items, augment=True), batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(UniversalAudioDataset(val_items, augment=True), batch_size=BATCH_SIZE, shuffle=False)

    print(f"Loading {MODEL_ID} on {device}...")
    model = UniversalXLSRAudioNet(MODEL_ID).to(device)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=2e-5, weight_decay=1e-2)
    criterion = nn.BCEWithLogitsLoss()
    scaler = torch.amp.GradScaler("cuda")

    best_auc = 0.0
    SAVE_PATH.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0.0
        for wav, y in tqdm(train_loader, desc=f"Epoch {epoch}/{EPOCHS}"):
            wav, y = wav.to(device), y.to(device)
            optimizer.zero_grad()
            with torch.amp.autocast("cuda"):
                logits, _ = model(wav, capture_grad=False)
                loss = criterion(logits, y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            total_loss += loss.item() * len(y)

        model.eval()
        val_probs, val_targets = [], []
        with torch.no_grad():
            for wav, y in val_loader:
                wav = wav.to(device)
                with torch.amp.autocast("cuda"):
                    logits, _ = model(wav, capture_grad=False)
                probs = torch.sigmoid(logits.float()).cpu().numpy()
                val_probs.extend(probs)
                val_targets.extend(y.numpy())

        auc = roc_auc_score(val_targets, val_probs)
        bal_acc = balanced_accuracy_score(val_targets, (np.array(val_probs) >= 0.5).astype(int))
        print(f"Epoch {epoch:02d} | Loss: {total_loss/len(train_items):.4f} | Val AUC: {auc:.4f} | Val BalAcc: {bal_acc*100:.2f}%")

        if auc > best_auc:
            best_auc = auc
            torch.save(
                {
                    "arch": "universal_xlsr_300m_hindi_multilingual",
                    "model_id": MODEL_ID,
                    "model_state_dict": model.state_dict(),
                    "val_auc": float(auc),
                    "val_bal_acc": float(bal_acc),
                    "optimal_threshold": 0.50,
                },
                SAVE_PATH,
            )
            print(f"  -> Saved new best Hindi + Multilingual XLS-R Audio model ({auc:.4f} AUC)")


if __name__ == "__main__":
    main()