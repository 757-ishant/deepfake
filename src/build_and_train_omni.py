import argparse
import csv
import os
from pathlib import Path
import random
import subprocess
import tempfile
import time

import cv2
from datasets import load_dataset
import librosa
import numpy as np
from PIL import Image
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
import soundfile as sf
from timm import create_model
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoFeatureExtractor, AutoModel

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}
VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".mpeg", ".mpg"}
AUDIO_EXTS = {".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac"}

_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_manifest_csv(manifest_path: str) -> list[tuple[str, str, int]]:
    rows: list[tuple[str, str, int]] = []
    with open(manifest_path, "r", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            p = (r.get("filepath") or "").strip()
            if p and os.path.exists(p):
                mod = (r.get("modality") or "video").strip().lower()
                lbl = int(float(r["label"]))
                rows.append((p, mod, lbl))
    return rows


def _write_raw_media(val, out_base: Path, default_ext: str) -> Path | None:
    if val is None:
        return None
    if isinstance(val, Image.Image):
        p = out_base.with_suffix(".jpg")
        val.convert("RGB").save(p, quality=92)
        return p
    if isinstance(val, (bytes, bytearray)):
        p = out_base.with_suffix(default_ext)
        p.write_bytes(bytes(val))
        return p
    if hasattr(val, "read"):
        p = out_base.with_suffix(default_ext)
        p.write_bytes(val.read())
        return p
    if isinstance(val, dict):
        src_path = val.get("path")
        ext = Path(src_path).suffix.lower() if src_path else default_ext
        if not ext:
            ext = default_ext
        p = out_base.with_suffix(ext)
        if val.get("bytes") is not None:
            p.write_bytes(val["bytes"])
            return p
        if src_path and os.path.exists(src_path):
            p.write_bytes(Path(src_path).read_bytes())
            return p
    return None


def download_omni_starter(out_root: Path, per_modality: int = 120) -> list[tuple[str, str, int]]:
    manifest: list[tuple[str, str, int]] = []
    target_each = max(1, per_modality // 2)

    for mod in ["image", "audio", "video", "audiovisual"]:
        print(f"\n[Download] Streaming OmniFake-SET/{mod} (target {target_each} real + {target_each} fake)...", flush=True)
        try:
            ds = load_dataset("Zlatan-Ye/OmniFake-SET", mod, split="train", streaming=True).decode(False)
        except Exception as e:
            print(f"  [warn] Skipping {mod}: {e}", flush=True)
            continue

        real_n, fake_n = 0, 0
        m_tag = "av" if mod == "audiovisual" else mod
        default_ext = ".jpg" if mod == "image" else (".flac" if mod == "audio" else ".mp4")
        field_key = "image" if mod == "image" else ("audio" if mod == "audio" else "video")

        for idx, row in enumerate(ds):
            if real_n >= target_each and fake_n >= target_each:
                break

            raw_lbl = str(row.get("label", "")).strip().upper()
            if raw_lbl == "REAL":
                is_fake = 0
                if real_n >= target_each:
                    continue
            elif raw_lbl in {"FULL_SYNTHETIC", "TAMPERED", "FAKE"}:
                is_fake = 1
                if fake_n >= target_each:
                    continue
            else:
                continue

            sub = "fake" if is_fake == 1 else "real"
            folder = out_root / mod / sub
            folder.mkdir(parents=True, exist_ok=True)
            saved = _write_raw_media(row.get(field_key), folder / f"{m_tag}_{idx:06d}", default_ext)
            if saved is not None and saved.exists() and saved.stat().st_size > 0:
                manifest.append((str(saved), m_tag, is_fake))
                if is_fake == 1:
                    fake_n += 1
                else:
                    real_n += 1

        print(f"  Saved {mod}: real={real_n}, fake={fake_n}", flush=True)

    return manifest


def read_image_224(path: str) -> np.ndarray:
    bgr = cv2.imread(path)
    if bgr is None:
        return np.zeros((1, 224, 224, 3), dtype=np.float32)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    res = cv2.resize(rgb, (224, 224), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    return res[None, ...]


def read_video_frames_224(path: str, max_frames: int = 12, max_reads: int = 80) -> np.ndarray:
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        cap.release()
        return np.zeros((max_frames, 224, 224, 3), dtype=np.float32)

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frames = []
    if 0 < total < 30000:
        idxs = np.linspace(0, max(total - 1, 0), min(total, max_frames), dtype=int)
        for idx in idxs:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ok, bgr = cap.read()
            if ok and bgr is not None:
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                frames.append(cv2.resize(rgb, (224, 224), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0)

    if len(frames) < 2:
        cap.release()
        cap = cv2.VideoCapture(path)
        reads = 0
        while len(frames) < max_frames and reads < max_reads:
            ok, bgr = cap.read()
            reads += 1
            if not ok or bgr is None:
                break
            if reads % 3 == 1:
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                frames.append(cv2.resize(rgb, (224, 224), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0)
    cap.release()

    if not frames:
        return np.zeros((max_frames, 224, 224, 3), dtype=np.float32)
    arr = np.stack(frames, axis=0)
    if arr.shape[0] == max_frames:
        return arr
    if arr.shape[0] > max_frames:
        return arr[np.linspace(0, arr.shape[0] - 1, max_frames, dtype=int)]
    reps = (max_frames + arr.shape[0] - 1) // arr.shape[0]
    return np.tile(arr, (reps, 1, 1, 1))[:max_frames]


def read_audio_16k(path: str, max_sec: float = 8.0) -> np.ndarray | None:
    ext = Path(path).suffix.lower()
    if ext in {".wav", ".flac", ".ogg"}:
        try:
            wav, sr = sf.read(path, dtype="float32")
            if wav.ndim > 1:
                wav = wav.mean(axis=1)
            if sr != 16000 and len(wav) > 0:
                wav = librosa.resample(wav, orig_sr=sr, target_sr=16000)
            return wav[: int(16000 * max_sec)] if len(wav) >= 1600 else None
        except Exception:
            pass

    with tempfile.TemporaryDirectory() as tmpdir:
        out_wav = os.path.join(tmpdir, "a16k.wav")
        cmd = [
            "ffmpeg", "-y", "-i", path, "-vn", "-t", str(max_sec),
            "-acodec", "pcm_s16le", "-ar", "16000", "-ac", "1", "-loglevel", "error", out_wav,
        ]
        try:
            res = subprocess.run(cmd, capture_output=True, timeout=6)
        except subprocess.TimeoutExpired:
            return None
        if res.returncode != 0 or not os.path.exists(out_wav) or os.path.getsize(out_wav) < 4000:
            return None
        try:
            wav, _ = sf.read(out_wav, dtype="float32")
            if wav.ndim > 1:
                wav = wav.mean(axis=1)
            return wav[: int(16000 * max_sec)] if len(wav) >= 1600 else None
        except Exception:
            return None


class VisionEncoder:
    def __init__(self, model_name: str, dev: torch.device, img_size: int = 224):
        self.dev = dev
        self.img_size = img_size
        try:
            self.model = create_model(model_name, pretrained=True, num_classes=0, img_size=img_size).to(dev).eval()
        except Exception:
            try:
                self.model = create_model(model_name, pretrained=True, num_classes=0).to(dev).eval()
            except Exception:
                self.model = create_model("convnext_tiny", pretrained=True, num_classes=0).to(dev).eval()
        for p in self.model.parameters():
            p.requires_grad = False
        self.dim = int(getattr(self.model, "num_features", 768))

    def encode(self, frames_nhwc: np.ndarray, use_cuda: bool) -> np.ndarray:
        if frames_nhwc.shape[1] != self.img_size or frames_nhwc.shape[2] != self.img_size:
            resized = [
                cv2.resize((f * 255.0).astype(np.uint8), (self.img_size, self.img_size), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
                for f in frames_nhwc
            ]
            frames_nhwc = np.stack(resized, axis=0)
        chw = np.transpose(frames_nhwc, (0, 3, 1, 2)).astype(np.float32)
        t = torch.from_numpy(chw).to(self.dev)
        mean_t = torch.from_numpy(_MEAN).to(self.dev)
        std_t = torch.from_numpy(_STD).to(self.dev)
        with torch.no_grad(), torch.amp.autocast("cuda" if use_cuda else "cpu", enabled=use_cuda):
            emb = nn.functional.normalize(self.model((t - mean_t) / std_t).float(), dim=-1)
            m = emb.mean(dim=0)
            s = emb.std(dim=0, unbiased=False) if emb.size(0) > 1 else torch.zeros_like(m)
            out = nn.functional.normalize(torch.cat([m, s], dim=-1), dim=-1)
        return out.cpu().numpy().astype(np.float32)


class AudioEncoder:
    def __init__(self, model_name: str, dev: torch.device):
        self.dev = dev
        self.extractor = AutoFeatureExtractor.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(dev).eval()
        for p in self.model.parameters():
            p.requires_grad = False
        self.dim = int(getattr(self.model.config, "hidden_size", 768))

    def encode(self, wav_16k: np.ndarray | None, use_cuda: bool) -> np.ndarray:
        if wav_16k is None or len(wav_16k) < 1600:
            return np.zeros(self.dim * 2, dtype=np.float32)
        inputs = self.extractor(wav_16k, sampling_rate=16000, return_tensors="pt", padding=True)
        input_values = inputs["input_values"].to(self.dev)
        with torch.no_grad(), torch.amp.autocast("cuda" if use_cuda else "cpu", enabled=use_cuda):
            hidden = nn.functional.normalize(self.model(input_values).last_hidden_state.squeeze(0).float(), dim=-1)
            m = hidden.mean(dim=0)
            s = hidden.std(dim=0, unbiased=False) if hidden.size(0) > 1 else torch.zeros_like(m)
            out = nn.functional.normalize(torch.cat([m, s], dim=-1), dim=-1)
        return out.cpu().numpy().astype(np.float32)


class MultimodalHead(nn.Module):
    def __init__(self, in_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Dropout(0.35),
            nn.Linear(in_dim, 256),
            nn.GELU(),
            nn.Dropout(0.25),
            nn.Linear(256, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def main():
    parser = argparse.ArgumentParser(description="Download Omni starter set & train multimodal detector on RTX 4050.")
    parser.add_argument("--data-root", type=str, default="data/omni_set")
    parser.add_argument("--manifest-out", type=str, default="data/omni_manifest.csv")
    parser.add_argument("--per-modality", type=int, default=120)
    parser.add_argument("--skip-download", action="store_true")
    parser.add_argument("--vision-model", type=str, default="vit_base_patch14_dinov2.lvd142m")
    parser.add_argument("--img-size", type=int, default=224)
    parser.add_argument("--audio-model", type=str, default="facebook/wav2vec2-base")
    parser.add_argument("--out-ckpt", type=str, default="models/omni_multimodal_v2.pt")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-frames", type=int, default=12)
    parser.add_argument("--lr", type=float, default=5e-4)
    args = parser.parse_args()

    set_seed(42)
    use_cuda = torch.cuda.is_available()
    dev = torch.device("cuda" if use_cuda else "cpu")
    print(f"Device: {dev} | AMP: {use_cuda}", flush=True)

    if args.skip_download and os.path.exists(args.manifest_out):
        items = load_manifest_csv(args.manifest_out)
        print(f"Loaded {len(items)} existing rows from '{args.manifest_out}'.", flush=True)
    else:
        items = download_omni_starter(Path(args.data_root), per_modality=args.per_modality)
        if len(items) < 10:
            print(f"Only collected {len(items)} samples; check internet/Hugging Face access.", flush=True)
            return
        os.makedirs(os.path.dirname(args.manifest_out), exist_ok=True)
        with open(args.manifest_out, "w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(["filepath", "modality", "label"])
            w.writerows(items)
        print(f"Saved manifest ({len(items)} rows) -> {args.manifest_out}", flush=True)

    vis_enc = VisionEncoder(args.vision_model, dev=dev, img_size=args.img_size)
    aud_enc = AudioEncoder(args.audio_model, dev=dev)

    x_rows, y_rows = [], []
    t0 = time.time()
    for idx, (path, mod, lbl) in enumerate(items, start=1):
        print(f"[encode {idx}/{len(items)}] ({mod}) {Path(path).name}", flush=True)
        has_vis = mod in {"image", "video", "av"}
        has_aud = mod in {"audio", "av"}

        if has_vis:
            frames = read_image_224(path) if mod == "image" else read_video_frames_224(path, max_frames=args.max_frames)
            v_vec = vis_enc.encode(frames, use_cuda=use_cuda)
        else:
            v_vec = np.zeros(vis_enc.dim * 2, dtype=np.float32)

        if has_aud:
            wav = read_audio_16k(path)
            a_vec = aud_enc.encode(wav, use_cuda=use_cuda)
            aud_flag = 1.0 if wav is not None else 0.0
        else:
            a_vec = np.zeros(aud_enc.dim * 2, dtype=np.float32)
            aud_flag = 0.0

        flags = np.array([1.0 if has_vis else 0.0, aud_flag], dtype=np.float32)
        x_rows.append(np.concatenate([v_vec, a_vec, flags], axis=-1).astype(np.float32))
        y_rows.append(float(lbl))

    x_all = np.stack(x_rows, axis=0)
    y_all = np.asarray(y_rows, dtype=np.float32)

    classes, counts = np.unique(y_all.astype(int), return_counts=True)
    if len(classes) < 2 or min(counts) < 2:
        print("Need at least 2 real and 2 fake samples to train.", flush=True)
        return

    n_splits = min(5, int(min(counts)))
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    oof_probs = np.zeros(len(y_all), dtype=np.float32)

    for fold, (tr_idx, va_idx) in enumerate(skf.split(x_all, y_all.astype(int)), start=1):
        head = MultimodalHead(x_all.shape[1]).to(dev)
        loader = DataLoader(
            TensorDataset(torch.from_numpy(x_all[tr_idx]), torch.from_numpy(y_all[tr_idx])),
            batch_size=max(1, min(args.batch_size, len(tr_idx))),
            shuffle=True,
        )
        opt = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=2e-2)
        crit = nn.BCEWithLogitsLoss()

        for _ in range(args.epochs):
            head.train()
            for xb, yb in loader:
                xb, yb = xb.to(dev, non_blocking=True), yb.to(dev, non_blocking=True)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda" if use_cuda else "cpu", enabled=use_cuda):
                    loss = crit(head(xb), yb)
                loss.backward()
                opt.step()

        head.eval()
        with torch.no_grad(), torch.amp.autocast("cuda" if use_cuda else "cpu", enabled=use_cuda):
            oof_probs[va_idx] = torch.sigmoid(head(torch.from_numpy(x_all[va_idx]).to(dev))).float().cpu().numpy()
        print(f"Fold {fold}/{n_splits} Acc: {accuracy_score(y_all[va_idx].astype(int), oof_probs[va_idx] >= 0.5) * 100:.2f}%", flush=True)

    cv_acc = float(accuracy_score(y_all.astype(int), oof_probs >= 0.5))
    cv_auc = float(roc_auc_score(y_all.astype(int), oof_probs))
    print(f"Multimodal OOF Acc: {cv_acc * 100:.2f}% | OOF AUC: {cv_auc:.4f} | Time: {(time.time() - t0)/60:.1f}m", flush=True)

    final_head = MultimodalHead(x_all.shape[1]).to(dev)
    full_loader = DataLoader(
        TensorDataset(torch.from_numpy(x_all), torch.from_numpy(y_all)),
        batch_size=max(1, min(args.batch_size, len(y_all))),
        shuffle=True,
    )
    opt = torch.optim.AdamW(final_head.parameters(), lr=args.lr, weight_decay=2e-2)
    crit = nn.BCEWithLogitsLoss()
    for _ in range(args.epochs):
        final_head.train()
        for xb, yb in full_loader:
            xb, yb = xb.to(dev, non_blocking=True), yb.to(dev, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda" if use_cuda else "cpu", enabled=use_cuda):
                loss = crit(final_head(xb), yb)
            loss.backward()
            opt.step()

    out_dir = os.path.dirname(args.out_ckpt)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    torch.save(
        {
            "head_state_dict": {k: v.cpu() for k, v in final_head.state_dict().items()},
            "in_dim": int(x_all.shape[1]),
            "vision_model": args.vision_model,
            "img_size": args.img_size,
            "audio_model": args.audio_model,
            "cv_acc": cv_acc,
            "cv_auc": cv_auc,
        },
        args.out_ckpt,
    )
    print(f"Saved multimodal checkpoint -> '{args.out_ckpt}'", flush=True)


if __name__ == "__main__":
    main()