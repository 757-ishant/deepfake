import io
import os
import random
import subprocess
import tempfile
from pathlib import Path

from datasets import Audio as HFAudio, load_dataset
import numpy as np
import pandas as pd
import soundfile as sf
import torch
import torch.nn as nn
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import Wav2Vec2Model

SPLITS_CSV = "data/splits.csv"
CACHE_AUDIO_DIR = Path("data/cached_wavs_16k")
CKPT_PATH = Path("models/audio_wav2vec2.pt")
HF_SAMPLES_PER_CLASS = 1500  # Streams 1500 REAL + 1500 FULL_SYNTHETIC from OmniFake-SET 'audio' config
SAMPLE_RATE = 16000
MAX_SEC = 6.0
MAX_LEN = int(SAMPLE_RATE * MAX_SEC)
BATCH_SIZE = 8
GRAD_ACCUM = 2
EPOCHS = 4
LR = 3e-5
SEED = 42


def seed_everything(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def apply_whatsapp_augmentation(wav: np.ndarray, sr: int = 16000) -> np.ndarray:
    """Simulates WhatsApp Opus (.ogg) compression, phone mic gain, and indoor room noise."""
    wav = wav * random.uniform(0.65, 1.30)
    if random.random() < 0.75:
        noise_std = random.uniform(0.001, 0.010)
        wav = wav + np.random.normal(0, noise_std, size=wav.shape).astype(np.float32)

    if random.random() < 0.60:
        bitrate = random.choice(["16k", "20k", "24k"])
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f_in, \
             tempfile.NamedTemporaryFile(suffix=".ogg", delete=False) as f_ogg, \
             tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f_out:
            in_p, ogg_p, out_p = f_in.name, f_ogg.name, f_out.name
        try:
            sf.write(in_p, np.clip(wav, -1.0, 1.0), sr)
            subprocess.run(
                ["ffmpeg", "-y", "-i", in_p, "-c:a", "libopus", "-b:a", bitrate, "-loglevel", "error", ogg_p],
                check=True,
            )
            subprocess.run(
                ["ffmpeg", "-y", "-i", ogg_p, "-ar", str(sr), "-ac", "1", "-loglevel", "error", out_p],
                check=True,
            )
            wav, _ = sf.read(out_p, dtype="float32")
        except Exception:
            pass
        finally:
            for p in (in_p, ogg_p, out_p):
                if os.path.exists(p):
                    os.remove(p)

    return np.clip(wav, -1.0, 1.0).astype(np.float32)


def collect_local_audiovisual_wavs() -> tuple[list[np.ndarray], list[float]]:
    """Loads cached 16kHz WAVs from your local audiovisual splits.csv."""
    if not os.path.exists(SPLITS_CSV):
        return [], []
    df = pd.read_csv(SPLITS_CSV)
    CACHE_AUDIO_DIR.mkdir(parents=True, exist_ok=True)
    wavs, labels = [], []
    for idx, row in df.iterrows():
        vp = str(row.get("video_path", ""))
        if not os.path.exists(vp):
            continue
        out_wav = CACHE_AUDIO_DIR / f"{Path(vp).stem}_{idx}.wav"
        if not out_wav.exists() or out_wav.stat().st_size < 1000:
            res = subprocess.run(
                [
                    "ffmpeg", "-y", "-i", vp, "-vn",
                    "-acodec", "pcm_s16le", "-ar", str(SAMPLE_RATE), "-ac", "1",
                    "-loglevel", "error", str(out_wav),
                ],
                capture_output=True,
            )
            if res.returncode != 0 or not out_wav.exists():
                continue
        arr, _ = sf.read(str(out_wav), dtype="float32")
        if arr.ndim > 1:
            arr = arr.mean(axis=1)
        if len(arr) >= SAMPLE_RATE:
            wavs.append(arr[: SAMPLE_RATE * 10])
            lbl = 0.0 if str(row["label"]).strip().upper() in {"0", "REAL", "AUTHENTIC"} else 1.0
            labels.append(lbl)
    return wavs, labels


def stream_hf_standalone_audio(samples_per_class: int) -> tuple[list[np.ndarray], list[float]]:
    """Streams standalone speech clips (REAL vs FULL_SYNTHETIC) without needing torchcodec."""
    print(f"Streaming {samples_per_class * 2} standalone speech clips from OmniFake-SET (config='audio')...")
    stream = load_dataset("Zlatan-Ye/OmniFake-SET", name="audio", split="train", streaming=True)
    # decode=False avoids torchcodec; we decode raw bytes directly with soundfile
    stream = stream.cast_column("audio", HFAudio(decode=False))

    wavs, labels = [], []
    counts = {0: 0, 1: 0}
    pbar = tqdm(total=samples_per_class * 2)

    for row in stream:
        lbl_str = str(row["label"]).strip().upper()
        if lbl_str == "REAL":
            y = 0
        elif lbl_str == "FULL_SYNTHETIC":
            y = 1
        else:
            continue

        if counts[y] >= samples_per_class:
            if counts[0] >= samples_per_class and counts[1] >= samples_per_class:
                break
            continue

        aud_info = row["audio"]
        raw_bytes = aud_info.get("bytes")
        if raw_bytes is not None:
            arr, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32")
        elif aud_info.get("path") and os.path.exists(aud_info["path"]):
            arr, sr = sf.read(aud_info["path"], dtype="float32")
        else:
            continue

        if arr.ndim > 1:
            arr = arr.mean(axis=1)
        if len(arr) < sr:
            continue

        # Resample to 16kHz via linear interpolation if source sample rate differs
        if sr != SAMPLE_RATE:
            new_len = int(round(len(arr) * SAMPLE_RATE / sr))
            arr = np.interp(
                np.linspace(0, len(arr) - 1, new_len),
                np.arange(len(arr)),
                arr,
            ).astype(np.float32)

        wavs.append(arr[: SAMPLE_RATE * 10])
        labels.append(float(y))
        counts[y] += 1
        pbar.update(1)
    pbar.close()
    return wavs, labels


class CombinedAudioDataset(Dataset):
    def __init__(self, wavs: list[np.ndarray], labels: list[float], is_train: bool = True):
        self.wavs = wavs
        self.labels = labels
        self.is_train = is_train

    def __len__(self):
        return len(self.wavs)

    def __getitem__(self, idx):
        wav = self.wavs[idx].copy()
        if self.is_train:
            wav = apply_whatsapp_augmentation(wav, SAMPLE_RATE)

        if len(wav) < MAX_LEN:
            wav = np.pad(wav, (0, MAX_LEN - len(wav)))
        elif len(wav) > MAX_LEN:
            start = random.randint(0, len(wav) - MAX_LEN) if self.is_train else (len(wav) - MAX_LEN) // 2
            wav = wav[start : start + MAX_LEN]

        wav = (wav - wav.mean()) / (wav.std() + 1e-6)
        return torch.tensor(wav, dtype=torch.float32), torch.tensor(self.labels[idx], dtype=torch.float32)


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


class AudioDeepfakeNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = Wav2Vec2Model.from_pretrained("facebook/wav2vec2-base")
        self.pool = AttentiveStatsPooling(768)
        self.head = nn.Sequential(
            nn.LayerNorm(1536),
            nn.Dropout(0.3),
            nn.Linear(1536, 1),
        )

    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        h = self.encoder(wav).last_hidden_state
        pooled = self.pool(h)
        return self.head(pooled).squeeze(-1)


def main():
    seed_everything(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    av_wavs, av_labels = collect_local_audiovisual_wavs()
    hf_wavs, hf_labels = stream_hf_standalone_audio(HF_SAMPLES_PER_CLASS)

    all_wavs = av_wavs + hf_wavs
    all_labels = av_labels + hf_labels
    print(f"Total combined audio dataset: {len(all_wavs)} clips (Audiovisual={len(av_wavs)}, Standalone={len(hf_wavs)})")

    X_tr, X_val, y_tr, y_val = train_test_split(
        all_wavs, all_labels, test_size=0.15, random_state=SEED, stratify=all_labels
    )

    tr_loader = DataLoader(CombinedAudioDataset(X_tr, y_tr, is_train=True), batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(CombinedAudioDataset(X_val, y_val, is_train=False), batch_size=BATCH_SIZE, shuffle=False)

    model = AudioDeepfakeNet().to(device)
    if CKPT_PATH.exists():
        ckpt = torch.load(CKPT_PATH, map_location=device)
        state = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt
        model.load_state_dict(state, strict=False)
        print(f"Loaded existing checkpoint from {CKPT_PATH} for joint codec-robust training...")

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-3)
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
        best_t, best_bal = 0.5, 0.0
        for t in np.linspace(0.30, 0.85, 56):
            bal = balanced_accuracy_score(trues, [1 if p >= t else 0 for p in probs])
            if bal > best_bal:
                best_bal, best_t = bal, float(t)

        print(f"Epoch {epoch}/{EPOCHS} | Val AUC: {auc:.4f} | Balanced Acc: {best_bal*100:.2f}% (Optimal Thresh: {best_t:.2f})")
        if auc >= best_auc:
            best_auc = auc
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "val_auc": best_auc,
                    "optimal_threshold": best_t,
                },
                CKPT_PATH,
            )

    print(f"Saved joint codec-robust audio model to {CKPT_PATH} (Best Val AUC: {best_auc:.4f})")


if __name__ == "__main__":
    main()