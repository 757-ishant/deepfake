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
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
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


def load_manifest_rows(manifest_path: str) -> list[tuple[str, str, int]]:
    rows: list[tuple[str, str, int]] = []
    if not manifest_path or not os.path.exists(manifest_path):
        return rows
    with open(manifest_path, "r", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            p = (r.get("filepath") or "").strip()
            if p and os.path.exists(p):
                mod = (r.get("modality") or "video").strip().lower()
                lbl = int(float(r["label"]))
                rows.append((p, mod, lbl))
    return rows


def collect_extra_folders(folders: list[str]) -> list[tuple[str, str, int]]:
    rows: list[tuple[str, str, int]] = []
    for folder in folders:
        root = Path(folder)
        if not root.exists():
            continue
        for lbl, sub in [(0, "real"), (1, "fake")]:
            sub_dir = root / sub
            if not sub_dir.exists():
                continue
            for p in sorted(sub_dir.rglob("*")):
                if not p.is_file():
                    continue
                ext = p.suffix.lower()
                if ".mp3" in p.name.lower() or ext in AUDIO_EXTS:
                    rows.append((str(p), "audio", lbl))
                elif ext in IMAGE_EXTS:
                    rows.append((str(p), "image", lbl))
                elif ext in VIDEO_EXTS:
                    rows.append((str(p), "av", lbl))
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


def stream_additional_omni(out_root: Path, total_per_modality: int, existing_paths: set[str]) -> list[tuple[str, str, int]]:
    added: list[tuple[str, str, int]] = []
    target_each = max(1, total_per_modality // 2)

    for mod in ["image", "audio", "video", "audiovisual"]:
        m_tag = "av" if mod == "audiovisual" else mod
        folder_real = out_root / mod / "real"
        folder_fake = out_root / mod / "fake"
        existing_real = len([p for p in folder_real.glob("*") if p.is_file()]) if folder_real.exists() else 0
        existing_fake = len([p for p in folder_fake.glob("*") if p.is_file()]) if folder_fake.exists() else 0

        if existing_real >= target_each and existing_fake >= target_each:
            print(f"[Stream] {mod}: already has {existing_real} real + {existing_fake} fake.", flush=True)
            continue

        print(f"[Stream] Top-up OmniFake-SET/{mod} to {target_each} real + {target_each} fake...", flush=True)
        try:
            ds = load_dataset("Zlatan-Ye/OmniFake-SET", mod, split="train", streaming=True).decode(False)
        except Exception as e:
            print(f"  [warn] Skipping {mod}: {e}", flush=True)
            continue

        real_n, fake_n = existing_real, existing_fake
        default_ext = ".jpg" if mod == "image" else (".flac" if mod == "audio" else ".mp4")
        field_key = "image" if mod == "image" else ("audio" if mod == "audio" else "video")

        for idx, row in enumerate(ds):
            if real_n >= target_each and fake_n >= target_each:
                break
            raw_lbl = str(row.get("label", "")).strip().upper()
            if raw_lbl == "REAL":
                if real_n >= target_each:
                    continue
                is_fake = 0
            elif raw_lbl in {"FULL_SYNTHETIC", "TAMPERED", "FAKE"}:
                if fake_n >= target_each:
                    continue
                is_fake = 1
            else:
                continue

            sub = "fake" if is_fake == 1 else "real"
            out_dir = out_root / mod / sub
            out_dir.mkdir(parents=True, exist_ok=True)
            saved = _write_raw_media(row.get(field_key), out_dir / f"{m_tag}_top_{idx:06d}", default_ext)
            if saved is not None and saved.exists() and saved.stat().st_size > 0 and str(saved) not in existing_paths:
                existing_paths.add(str(saved))
                added.append((str(saved), m_tag, is_fake))
                if is_fake == 1:
                    fake_n += 1
                else:
                    real_n += 1

        print(f"  Now {mod}: real={real_n}, fake={fake_n}", flush=True)

    return added


def read_image_224(path: str) -> np.ndarray:
    bgr = cv2.imread(path)
    if bgr is None:
        return np.zeros((1, 224, 224, 3), dtype=np.float32)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    res = cv2.resize(rgb, (224, 224), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    return res[None, ...]


def read_video_frames_224(path: str, max_frames: int = 16, max_reads: int = 100) -> np.ndarray:
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        cap.release()
        return np.zeros((max_frames, 224, 224, 3), dtype=np.float32)

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frames = []
    if 0 < total < 40000:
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
            if reads % 2 == 1:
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


def read_audio_16k(path: str, max_sec: float = 10.0) -> np.ndarray | None:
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


class VisionBackbone:
    def __init__(self, model_name: str, dev: torch.device, img_size: int = 224):
        self.dev = dev
        self.img_size = img_size
        self.model_name = model_name
        try:
            self.model = create_model(model_name, pretrained=True, num_classes=0, img_size=img_size).to(dev).eval()
        except Exception:
            try:
                self.model = create_model(model_name, pretrained=True, num_classes=0).to(dev).eval()
            except Exception:
                self.model = create_model("convnext_small", pretrained=True, num_classes=0).to(dev).eval()
        for p in self.model.parameters():
            p.requires_grad = False
        self.dim = int(getattr(self.model, "num_features", 768))

    def encode_temporal(self, frames_nhwc: np.ndarray, use_cuda: bool) -> np.ndarray:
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
            mean_v = emb.mean(dim=0)
            std_v = emb.std(dim=0, unbiased=False) if emb.size(0) > 1 else torch.zeros_like(mean_v)
            max_v = emb.amax(dim=0)
            out = nn.functional.normalize(torch.cat([mean_v, std_v, max_v], dim=-1), dim=-1)
        return out.cpu().numpy().astype(np.float32)


class AudioBackbone:
    def __init__(self, model_name: str, dev: torch.device):
        self.dev = dev
        self.model_name = model_name
        self.extractor = AutoFeatureExtractor.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(dev).eval()
        for p in self.model.parameters():
            p.requires_grad = False
        self.dim = int(getattr(self.model.config, "hidden_size", 768))

    def encode_temporal(self, wav_16k: np.ndarray | None, use_cuda: bool) -> np.ndarray:
        if wav_16k is None or len(wav_16k) < 1600:
            return np.zeros(self.dim * 3, dtype=np.float32)
        inputs = self.extractor(wav_16k, sampling_rate=16000, return_tensors="pt", padding=True)
        input_values = inputs["input_values"].to(self.dev)
        with torch.no_grad(), torch.amp.autocast("cuda" if use_cuda else "cpu", enabled=use_cuda):
            hidden = nn.functional.normalize(self.model(input_values).last_hidden_state.squeeze(0).float(), dim=-1)
            mean_a = hidden.mean(dim=0)
            std_a = hidden.std(dim=0, unbiased=False) if hidden.size(0) > 1 else torch.zeros_like(mean_a)
            max_a = hidden.amax(dim=0)
            out = nn.functional.normalize(torch.cat([mean_a, std_a, max_a], dim=-1), dim=-1)
        return out.cpu().numpy().astype(np.float32)


class GatedResidualFusionHead(nn.Module):
    """Gated residual fusion network with LayerNorm, GELU, and Dropout."""

    def __init__(self, in_dim: int, hidden_dim: int = 384, dropout: float = 0.35):
        super().__init__()
        self.in_norm = nn.LayerNorm(in_dim)
        self.proj_in = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.block = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout * 0.8),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )
        self.gate = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.Sigmoid(),
        )
        self.classifier = nn.Sequential(
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(hidden_dim, 96),
            nn.GELU(),
            nn.Linear(96, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h0 = self.proj_in(self.in_norm(x))
        h1 = self.block(h0)
        g = self.gate(torch.cat([h0, h1], dim=-1))
        fused = h0 + g * h1
        return self.classifier(fused).squeeze(-1)


def find_optimal_threshold(y_true: np.ndarray, probs: np.ndarray) -> float:
    best_t = 0.50
    best_obj = -1.0
    for t in np.linspace(0.20, 0.80, 61):
        preds = (probs >= t).astype(int)
        acc = accuracy_score(y_true, preds)
        f1 = f1_score(y_true, preds, zero_division=0)
        obj = 0.5 * acc + 0.5 * f1
        if obj > best_obj:
            best_obj = obj
            best_t = float(t)
    return best_t


def extract_features_sequentially(
    items: list[tuple[str, str, int]],
    vis_names: list[str],
    aud_names: list[str],
    img_size: int,
    max_frames: int,
    dev: torch.device,
    use_cuda: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Extracts one backbone at a time in fp16 to keep VRAM usage low on RTX 4050 (6GB)."""
    n = len(items)
    loaded_media: list[tuple[str, np.ndarray | None, np.ndarray | None, bool, bool]] = []

    print(f"[Media Load] Preparing {n} multimodal items...", flush=True)
    for idx, (path, mod, _) in enumerate(items, start=1):
        has_vis = mod in {"image", "video", "av"}
        has_aud = mod in {"audio", "av"}
        frames = read_image_224(path) if (has_vis and mod == "image") else (
            read_video_frames_224(path, max_frames=max_frames) if has_vis else None
        )
        wav = read_audio_16k(path) if has_aud else None
        loaded_media.append((mod, frames, wav, has_vis, wav is not None))
        if idx % 100 == 0 or idx == n:
            print(f"  loaded {idx}/{n}", flush=True)

    feat_parts: list[np.ndarray] = []

    for v_name in vis_names:
        t0 = time.time()
        print(f"[Vision Backbone] Encoding {n} items with {v_name}...", flush=True)
        enc = VisionBackbone(v_name, dev=dev, img_size=img_size)
        out_dim = enc.dim * 3
        arr = np.zeros((n, out_dim), dtype=np.float32)
        for i, (_, frames, _, has_vis, _) in enumerate(loaded_media):
            if has_vis and frames is not None:
                arr[i] = enc.encode_temporal(frames, use_cuda=use_cuda)
        feat_parts.append(arr)
        del enc
        if use_cuda:
            torch.cuda.empty_cache()
        print(f"  {v_name} done in {(time.time() - t0):.1f}s (dim={out_dim})", flush=True)

    for a_name in aud_names:
        t0 = time.time()
        print(f"[Audio Backbone] Encoding {n} items with {a_name}...", flush=True)
        enc = AudioBackbone(a_name, dev=dev)
        out_dim = enc.dim * 3
        arr = np.zeros((n, out_dim), dtype=np.float32)
        for i, (_, _, wav, _, has_aud) in enumerate(loaded_media):
            if has_aud and wav is not None:
                arr[i] = enc.encode_temporal(wav, use_cuda=use_cuda)
        feat_parts.append(arr)
        del enc
        if use_cuda:
            torch.cuda.empty_cache()
        print(f"  {a_name} done in {(time.time() - t0):.1f}s (dim={out_dim})", flush=True)

    flags = np.array(
        [[1.0 if m[3] else 0.0, 1.0 if m[4] else 0.0] for m in loaded_media],
        dtype=np.float32,
    )
    feat_parts.append(flags)
    x_all = np.concatenate(feat_parts, axis=-1).astype(np.float32)
    y_all = np.asarray([lbl for _, _, lbl in items], dtype=np.float32)
    return x_all, y_all


def main():
    parser = argparse.ArgumentParser(description="High-level multi-backbone multimodal deepfake trainer.")
    parser.add_argument("--manifest", type=str, default="data/omni_manifest.csv")
    parser.add_argument("--omni-dir", type=str, default="data/omni_set")
    parser.add_argument("--extra-dirs", nargs="*", default=[])
    parser.add_argument("--per-modality-target", type=int, default=240)
    parser.add_argument("--skip-stream", action="store_true")
    parser.add_argument("--cache-path", type=str, default="data/embeddings_pro_cache.npz")
    parser.add_argument("--rebuild-cache", action="store_true")
    parser.add_argument(
        "--vision-models",
        nargs="+",
        default=["vit_base_patch14_dinov2.lvd142m", "swin_base_patch4_window7_224.ms_in22k_ft_in1k"],
    )
    parser.add_argument(
        "--audio-models",
        nargs="+",
        default=["facebook/wav2vec2-base", "facebook/hubert-base-ls960"],
    )
    parser.add_argument("--img-size", type=int, default=224)
    parser.add_argument("--max-frames", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--lr", type=float, default=4e-4)
    parser.add_argument("--out-ckpt", type=str, default="models/omni_pro_multimodal.pt")
    args = parser.parse_args()

    set_seed(42)
    use_cuda = torch.cuda.is_available()
    dev = torch.device("cuda" if use_cuda else "cpu")
    print(f"Device: {dev} | AMP: {use_cuda}", flush=True)

    items = load_manifest_rows(args.manifest)
    existing_paths = {p for p, _, _ in items}

    if not args.skip_stream and args.per_modality_target > 0:
        streamed = stream_additional_omni(Path(args.omni_dir), args.per_modality_target, existing_paths)
        items.extend(streamed)

    if args.extra_dirs:
        for p, m, l in collect_extra_folders(args.extra_dirs):
            if p not in existing_paths:
                existing_paths.add(p)
                items.append((p, m, l))

    if len(items) < 10:
        print(f"Not enough samples ({len(items)}).", flush=True)
        return

    os.makedirs(os.path.dirname(args.manifest), exist_ok=True)
    with open(args.manifest, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["filepath", "modality", "label"])
        w.writerows(items)
    print(f"Manifest ready: {len(items)} total samples -> {args.manifest}", flush=True)

    cache_file = Path(args.cache_path)
    if cache_file.exists() and not args.rebuild_cache:
        data = np.load(str(cache_file))
        if int(data["n_samples"]) == len(items) and list(data["vision_models"]) == args.vision_models and list(data["audio_models"]) == args.audio_models:
            x_all = data["x_all"].astype(np.float32)
            y_all = data["y_all"].astype(np.float32)
            print(f"Loaded cached embeddings ({x_all.shape}) from '{cache_file}'.", flush=True)
        else:
            x_all, y_all = extract_features_sequentially(
                items, args.vision_models, args.audio_models, args.img_size, args.max_frames, dev, use_cuda
            )
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                str(cache_file),
                x_all=x_all,
                y_all=y_all,
                n_samples=np.array([len(items)]),
                vision_models=np.array(args.vision_models),
                audio_models=np.array(args.audio_models),
            )
    else:
        x_all, y_all = extract_features_sequentially(
            items, args.vision_models, args.audio_models, args.img_size, args.max_frames, dev, use_cuda
        )
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            str(cache_file),
            x_all=x_all,
            y_all=y_all,
            n_samples=np.array([len(items)]),
            vision_models=np.array(args.vision_models),
            audio_models=np.array(args.audio_models),
        )

    classes, counts = np.unique(y_all.astype(int), return_counts=True)
    if len(classes) < 2 or min(counts) < 2:
        print("Need at least 2 real and 2 fake samples.", flush=True)
        return

    n_splits = min(5, int(min(counts)))
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    oof_probs = np.zeros(len(y_all), dtype=np.float32)

    for fold, (tr_idx, va_idx) in enumerate(skf.split(x_all, y_all.astype(int)), start=1):
        head = GatedResidualFusionHead(x_all.shape[1]).to(dev)
        loader = DataLoader(
            TensorDataset(torch.from_numpy(x_all[tr_idx]), torch.from_numpy(y_all[tr_idx])),
            batch_size=max(1, min(args.batch_size, len(tr_idx))),
            shuffle=True,
        )
        opt = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=2.5e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(args.epochs, 1))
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
            sched.step()

        head.eval()
        with torch.no_grad(), torch.amp.autocast("cuda" if use_cuda else "cpu", enabled=use_cuda):
            oof_probs[va_idx] = torch.sigmoid(head(torch.from_numpy(x_all[va_idx]).to(dev))).float().cpu().numpy()
        print(f"Fold {fold}/{n_splits} Acc (@0.50): {accuracy_score(y_all[va_idx].astype(int), oof_probs[va_idx] >= 0.5) * 100:.2f}%", flush=True)

    best_thresh = find_optimal_threshold(y_all.astype(int), oof_probs)
    cv_acc_50 = float(accuracy_score(y_all.astype(int), oof_probs >= 0.5))
    cv_acc_opt = float(accuracy_score(y_all.astype(int), oof_probs >= best_thresh))
    cv_auc = float(roc_auc_score(y_all.astype(int), oof_probs))
    print(
        f"OOF Acc (@0.50): {cv_acc_50 * 100:.2f}% | OOF Acc (@{best_thresh:.2f}): {cv_acc_opt * 100:.2f}% | OOF AUC: {cv_auc:.4f}",
        flush=True,
    )

    final_head = GatedResidualFusionHead(x_all.shape[1]).to(dev)
    full_loader = DataLoader(
        TensorDataset(torch.from_numpy(x_all), torch.from_numpy(y_all)),
        batch_size=max(1, min(args.batch_size, len(y_all))),
        shuffle=True,
    )
    opt = torch.optim.AdamW(final_head.parameters(), lr=args.lr, weight_decay=2.5e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(args.epochs, 1))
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
        sched.step()

    out_dir = os.path.dirname(args.out_ckpt)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    torch.save(
        {
            "head_state_dict": {k: v.cpu() for k, v in final_head.state_dict().items()},
            "in_dim": int(x_all.shape[1]),
            "vision_models": args.vision_models,
            "audio_models": args.audio_models,
            "img_size": args.img_size,
            "max_frames": args.max_frames,
            "best_threshold": best_thresh,
            "cv_acc": cv_acc_opt,
            "cv_auc": cv_auc,
        },
        args.out_ckpt,
    )
    print(f"Saved multi-backbone checkpoint -> '{args.out_ckpt}' (threshold={best_thresh:.2f})", flush=True)


if __name__ == "__main__":
    main()