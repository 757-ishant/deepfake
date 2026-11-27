import base64
from io import BytesIO
import os
from pathlib import Path
import subprocess
import tempfile
import time

import cv2
import joblib
import librosa
import numpy as np
from PIL import Image, ImageOps
import soundfile as sf
from timm import create_model
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
from transformers import AutoImageProcessor, AutoModel, Wav2Vec2Model

from visual_explainability import IMG_SIZE, NUM_FRAMES, VisualDeepfakeNet, get_visual_gradcam

try:
    import mediapipe as mp
    _MP_FACE = mp.solutions.face_detection.FaceDetection(model_selection=1, min_detection_confidence=0.35)
except Exception:
    _MP_FACE = None

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
AUDIO_EXTS = {".wav", ".mp3", ".flac", ".ogg", ".m4a"}
VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".mpeg", ".mpg"}

ZEROSHOT_DINOV2_CKPT = "models/zeroshot_dinov2_forensic.pt"
FACE_FORENSIC_CKPT = "models/face_forensic_dinov2.pt"
TEMPORAL_FLICKER_CKPT = "models/temporal_flicker_net.pt"
UNIVERSAL_XLSR_CKPT = "models/universal_xlsr_audio.pt"
META_FUSION_CKPT = "models/calibrated_meta_fusion.joblib"

_DINOV2_CACHE = {}
_FACE_DINOV2_CACHE = {}
_FLICKER_CACHE = {}
_XLSR_CACHE = {}
_BASE_AUDIO_CACHE = {}
_IMAGE_MODEL_CACHE = {}
_META_FUSION_CACHE = None


def _get_face_cascades():
    cascades = []
    if hasattr(cv2, "CascadeClassifier") and hasattr(cv2, "data"):
        for fname in [
            "haarcascade_frontalface_default.xml",
            "haarcascade_frontalface_alt2.xml",
            "haarcascade_profileface.xml",
        ]:
            xml_path = os.path.join(cv2.data.haarcascades, fname)
            if os.path.exists(xml_path):
                cascades.append(cv2.CascadeClassifier(xml_path))
    return cascades


FACE_CASCADES = _get_face_cascades()


class StandaloneImageNet(nn.Module):
    def __init__(self, pretrained: bool = False, dropout: float = 0.3):
        super().__init__()
        self.backbone = create_model("efficientnet_b0", pretrained=pretrained, num_classes=0)
        self.head = nn.Sequential(
            nn.LayerNorm(1280),
            nn.Dropout(dropout),
            nn.Linear(1280, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.backbone(x)).squeeze(-1)


class DualStreamForensicImageNet(nn.Module):
    def __init__(self, pretrained: bool = False, dropout: float = 0.35):
        super().__init__()
        self.rgb_backbone = create_model("convnext_tiny", pretrained=pretrained, num_classes=0)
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
        in_dim = self.rgb_backbone.num_features + 64
        self.head = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Dropout(dropout),
            nn.Linear(in_dim, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rgb_feat = self.rgb_backbone(x)
        noise_feat = self.noise_net(self.hpf(x))
        return self.head(torch.cat([rgb_feat, noise_feat], dim=-1)).squeeze(-1)


class DINOv2SRMForensicNet(nn.Module):
    def __init__(self, dinov2_id: str = "facebook/dinov2-large"):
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


class TemporalFlicker3DNet(nn.Module):
    def __init__(self, in_channels: int = 6):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv3d(in_channels, 32, kernel_size=(3, 3, 3), stride=(1, 2, 2), padding=(1, 1, 1), bias=False),
            nn.BatchNorm3d(32),
            nn.GELU(),
            nn.Conv3d(32, 64, kernel_size=(3, 3, 3), stride=(1, 2, 2), padding=(1, 1, 1), bias=False),
            nn.BatchNorm3d(64),
            nn.GELU(),
            nn.Conv3d(64, 128, kernel_size=(3, 3, 3), stride=(2, 2, 2), padding=(1, 1, 1), bias=False),
            nn.BatchNorm3d(128),
            nn.GELU(),
            nn.Conv3d(128, 256, kernel_size=(3, 3, 3), stride=(2, 2, 2), padding=(1, 1, 1), bias=False),
            nn.BatchNorm3d(256),
            nn.GELU(),
            nn.AdaptiveAvgPool3d(1),
            nn.Flatten(),
        )
        self.head = nn.Sequential(
            nn.LayerNorm(256),
            nn.Dropout(0.35),
            nn.Linear(256, 64),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x)).squeeze(-1)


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


class CodecRobustAudioNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = Wav2Vec2Model.from_pretrained("facebook/wav2vec2-base")
        self.pool = AttentiveStatsPooling(768)
        self.head = nn.Sequential(
            nn.LayerNorm(1536),
            nn.Dropout(0.3),
            nn.Linear(1536, 1),
        )

    def forward(self, wav: torch.Tensor, capture_grad: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.encoder(wav).last_hidden_state
        if capture_grad and h.requires_grad:
            h.retain_grad()
        pooled = self.pool(h)
        logit = self.head(pooled).squeeze(-1)
        return logit, h


class UniversalXLSRAudioNet(nn.Module):
    def __init__(self, model_id: str = "facebook/wav2vec2-xls-r-300m"):
        super().__init__()
        self.encoder = Wav2Vec2Model.from_pretrained(model_id)
        hidden_dim = self.encoder.config.hidden_size
        self.pool = AttentiveStatsPooling(hidden_dim)
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_dim * 2),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim * 2, 256),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(256, 1),
        )

    def forward(self, wav: torch.Tensor, capture_grad: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.encoder(wav).last_hidden_state
        if capture_grad and h.requires_grad:
            h.retain_grad()
        pooled = self.pool(h)
        logit = self.head(pooled).squeeze(-1)
        return logit, h


def _get_zeroshot_dinov2(dev: torch.device):
    if not os.path.exists(ZEROSHOT_DINOV2_CKPT):
        return None
    key = str(dev)
    if key not in _DINOV2_CACHE:
        ckpt = torch.load(ZEROSHOT_DINOV2_CKPT, map_location=dev)
        dinov2_id = ckpt.get("dinov2_id", "facebook/dinov2-large")
        processor = AutoImageProcessor.from_pretrained(dinov2_id)
        model = DINOv2SRMForensicNet(dinov2_id=dinov2_id).to(dev)
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()
        _DINOV2_CACHE[key] = (processor, model)
    return _DINOV2_CACHE[key]


def _get_face_forensic_dinov2(dev: torch.device):
    if not os.path.exists(FACE_FORENSIC_CKPT):
        return None
    key = str(dev)
    if key not in _FACE_DINOV2_CACHE:
        ckpt = torch.load(FACE_FORENSIC_CKPT, map_location=dev)
        dinov2_id = ckpt.get("dinov2_id", "facebook/dinov2-large")
        processor = AutoImageProcessor.from_pretrained(dinov2_id)
        model = DINOv2SRMForensicNet(dinov2_id=dinov2_id).to(dev)
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()
        _FACE_DINOV2_CACHE[key] = (processor, model)
    return _FACE_DINOV2_CACHE[key]


def _get_temporal_flicker(dev: torch.device):
    if not os.path.exists(TEMPORAL_FLICKER_CKPT):
        return None
    key = str(dev)
    if key not in _FLICKER_CACHE:
        ckpt = torch.load(TEMPORAL_FLICKER_CKPT, map_location=dev)
        model = TemporalFlicker3DNet(in_channels=6).to(dev)
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()
        _FLICKER_CACHE[key] = (model, int(ckpt.get("seq_len", 8)), int(ckpt.get("img_size", 192)))
    return _FLICKER_CACHE[key]


def _get_image_model(image_ckpt: str, visual_ckpt: str, dev: torch.device):
    key = f"{image_ckpt}_{visual_ckpt}_{dev}"
    if key not in _IMAGE_MODEL_CACHE:
        if os.path.exists(image_ckpt):
            ckpt = torch.load(image_ckpt, map_location=dev)
            arch = ckpt.get("arch", "legacy_efficientnet")
            opt_thresh = float(ckpt.get("optimal_threshold", 0.50))
            crop_size = int(ckpt.get("img_size", 320 if arch == "dual_convnext_tiny_320" else IMG_SIZE))
            if arch == "dual_convnext_tiny_320":
                model = DualStreamForensicImageNet(pretrained=False).to(dev)
                model.load_state_dict(ckpt["model_state_dict"])
                target_layer = model.rgb_backbone.stages[-1]
                mode_type = "dual_convnext"
            else:
                model = StandaloneImageNet(pretrained=False).to(dev)
                model.load_state_dict(ckpt["model_state_dict"])
                target_layer = model.backbone.conv_head
                mode_type = "legacy_image"
        else:
            model = VisualDeepfakeNet(pretrained=False).to(dev)
            model.load_state_dict(torch.load(visual_ckpt, map_location=dev)["model_state_dict"])
            target_layer = model.backbone.conv_head
            opt_thresh = 0.50
            crop_size = IMG_SIZE
            mode_type = "video_fallback"
        model.eval()
        _IMAGE_MODEL_CACHE[key] = (model, target_layer, opt_thresh, crop_size, mode_type)
    return _IMAGE_MODEL_CACHE[key]


def _get_universal_xlsr(dev: torch.device):
    if not os.path.exists(UNIVERSAL_XLSR_CKPT):
        return None
    key = str(dev)
    if key not in _XLSR_CACHE:
        ckpt = torch.load(UNIVERSAL_XLSR_CKPT, map_location=dev)
        model_id = ckpt.get("model_id", "facebook/wav2vec2-xls-r-300m")
        model = UniversalXLSRAudioNet(model_id=model_id).to(dev)
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()
        _XLSR_CACHE[key] = model
    return _XLSR_CACHE[key]


def _get_base_audio_model(audio_ckpt: str, dev: torch.device):
    if not os.path.exists(audio_ckpt):
        return None
    key = f"{audio_ckpt}_{dev}"
    if key not in _BASE_AUDIO_CACHE:
        ckpt = torch.load(audio_ckpt, map_location=dev)
        state = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
        opt_thresh = float(ckpt.get("optimal_threshold", 0.50)) if isinstance(ckpt, dict) else 0.50
        fixed_state = {k.replace("wav2vec2.", "encoder.").replace("backbone.", "encoder."): v for k, v in state.items()}
        model = CodecRobustAudioNet().to(dev)
        model.load_state_dict(fixed_state, strict=False)
        model.eval()
        _BASE_AUDIO_CACHE[key] = (model, opt_thresh)
    return _BASE_AUDIO_CACHE[key]


def _get_meta_fusion_calibrator():
    global _META_FUSION_CACHE
    if _META_FUSION_CACHE is None and os.path.exists(META_FUSION_CKPT):
        _META_FUSION_CACHE = joblib.load(META_FUSION_CKPT)
    return _META_FUSION_CACHE


def warmup_all_models(device: str = "cuda"):
    """Pre-loads all neural checkpoints into GPU memory once at FastAPI startup."""
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    _get_zeroshot_dinov2(dev)
    _get_face_forensic_dinov2(dev)
    _get_temporal_flicker(dev)
    _get_image_model("models/image_efficientnet_b0.pt", "models/visual_efficientnet_b0.pt", dev)
    _get_universal_xlsr(dev)
    _get_base_audio_model("models/audio_wav2vec2.pt", dev)
    _get_meta_fusion_calibrator()


def _detect_all_face_crops(pil_img: Image.Image, margin: float = 0.35) -> list[Image.Image]:
    rgb = np.array(pil_img.convert("RGB"))
    h, w, _ = rgb.shape
    boxes = []

    if _MP_FACE is not None:
        res = _MP_FACE.process(rgb)
        if res.detections:
            for det in res.detections:
                bb = det.location_data.relative_bounding_box
                x = max(0, int(bb.xmin * w))
                y = max(0, int(bb.ymin * h))
                fw = max(1, int(bb.width * w))
                fh = max(1, int(bb.height * h))
                boxes.append((x, y, fw, fh))

    if not boxes:
        scale = 640.0 / max(w, h)
        nw, nh = max(64, int(round(w * scale))), max(64, int(round(h * scale)))
        small_rgb = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small_rgb, cv2.COLOR_RGB2GRAY)
        gray_eq = cv2.equalizeHist(gray)
        gray_flip = cv2.flip(gray_eq, 1)

        for cascade in FACE_CASCADES:
            for g_img in (gray, gray_eq):
                dets = cascade.detectMultiScale(g_img, scaleFactor=1.06, minNeighbors=3, minSize=(28, 28))
                for (x, y, fw, fh) in dets:
                    boxes.append((int(x / scale), int(y / scale), int(fw / scale), int(fh / scale)))

            dets_flip = cascade.detectMultiScale(gray_flip, scaleFactor=1.06, minNeighbors=3, minSize=(28, 28))
            for (fx, fy, fw, fh) in dets_flip:
                x = nw - (fx + fw)
                boxes.append((int(x / scale), int(fy / scale), int(fw / scale), int(fh / scale)))

    merged = []
    for (x, y, fw, fh) in sorted(boxes, key=lambda b: b[2] * b[3], reverse=True):
        cx, cy = x + fw / 2.0, y + fh / 2.0
        if any(
            abs(cx - (mx + mfw / 2.0)) < 0.40 * max(fw, mfw)
            and abs(cy - (my + mfh / 2.0)) < 0.40 * max(fh, mfh)
            for (mx, my, mfw, mfh) in merged
        ):
            continue
        merged.append((x, y, fw, fh))

    crops = []
    for (x, y, fw, fh) in merged[:4]:
        pad_w, pad_h = int(fw * margin), int(fh * margin)
        x1, y1 = max(0, x - pad_w), max(0, y - pad_h)
        x2, y2 = min(w, x + fw + pad_w), min(h, y + fh + pad_h)
        crop = rgb[y1:y2, x1:x2]
        if crop.size > 0:
            crops.append(Image.fromarray(crop).resize((224, 224), Image.BICUBIC))
    return crops


def _predict_face_forensic_images(pil_images: list[Image.Image], dev: torch.device) -> float | None:
    bundle = _get_face_forensic_dinov2(dev)
    if bundle is None or not pil_images:
        return None
    processor, model = bundle
    per_frame_max_scores = []
    with torch.no_grad():
        for img in pil_images:
            face_crops = _detect_all_face_crops(img)
            if not face_crops:
                continue
            this_img_scores = []
            for fc in face_crops:
                views = [fc, ImageOps.mirror(fc)]
                px = processor(images=views, return_tensors="pt")["pixel_values"].to(dev)
                with torch.amp.autocast("cuda" if dev.type == "cuda" else "cpu"):
                    probs = torch.sigmoid(model(px)).float().cpu().numpy()
                this_img_scores.append(float(np.mean(probs)))
            per_frame_max_scores.append(max(this_img_scores))

    if not per_frame_max_scores:
        return None
    return float(np.median(per_frame_max_scores))


def _predict_temporal_flicker_video(video_path: str, dev: torch.device) -> float | None:
    bundle = _get_temporal_flicker(dev)
    if bundle is None:
        return None
    model, seq_len, img_size = bundle
    with tempfile.TemporaryDirectory() as tmpdir:
        out_pat = os.path.join(tmpdir, "f_%03d.jpg")
        subprocess.run(
            [
                "ffmpeg", "-y", "-ss", "0.5", "-i", video_path,
                "-vf", "fps=8", "-frames:v", str(seq_len + 4),
                "-q:v", "2", "-loglevel", "error", out_pat,
            ],
            capture_output=True,
            timeout=15,
        )
        jpgs = sorted(Path(tmpdir).glob("f_*.jpg"))
        if len(jpgs) < 3:
            return None
        if len(jpgs) > seq_len:
            jpgs = jpgs[1 : 1 + seq_len]
        while len(jpgs) < seq_len:
            jpgs.append(jpgs[-1])

        frames = []
        for p in jpgs[:seq_len]:
            img = cv2.imread(str(p))
            if img is None:
                return None
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            h, w, _ = img.shape
            scale = img_size / max(min(h, w), 1)
            nh, nw = max(img_size, int(round(h * scale))), max(img_size, int(round(w * scale)))
            img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_CUBIC)
            top, left = (nh - img_size) // 2, (nw - img_size) // 2
            frames.append(img[top : top + img_size, left : left + img_size])

    arr = np.stack(frames, axis=0).astype(np.float32) / 255.0
    rgb_diff = arr[1:] - arr[:-1]
    kernel = np.array([[-1.0, -1.0, -1.0], [-1.0, 8.0, -1.0], [-1.0, -1.0, -1.0]], dtype=np.float32) / 8.0
    hp_arr = np.stack([cv2.filter2D(arr[t], -1, kernel) for t in range(len(arr))], axis=0)
    hp_diff = hp_arr[1:] - hp_arr[:-1]
    res_tensor = np.transpose(np.concatenate([rgb_diff, hp_diff], axis=-1), (3, 0, 1, 2)).astype(np.float32)

    inp = torch.tensor(res_tensor, dtype=torch.float32, device=dev).unsqueeze(0)
    with torch.no_grad(), torch.amp.autocast("cuda" if dev.type == "cuda" else "cpu"):
        prob = float(torch.sigmoid(model(inp)).float().item())
    return prob


def _compute_dance_motion_anomaly(video_path: str, max_frames: int = 12) -> float | None:
    """
    Lightweight, training-free check for high-frequency edge/motion instability
    across consecutive frames (helpful on fast human/dance motion).
    Returns a score in [0.0, 1.0] or None if unreadable.
    """
    cap = cv2.VideoCapture(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total < 4:
        cap.release()
        return None

    idxs = np.linspace(int(total * 0.1), int(total * 0.85), max_frames, dtype=int)
    grays = []
    for idx in idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ok, frame = cap.read()
        if ok and frame is not None:
            g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
            g = cv2.resize(g, (224, 224), interpolation=cv2.INTER_AREA)
            grays.append(g)
    cap.release()

    if len(grays) < 4:
        return None

    stack = np.stack(grays, axis=0)
    lap = np.stack([np.abs(cv2.Laplacian(f, cv2.CV_32F, ksize=3)) for f in stack], axis=0)

    lap_diff = np.abs(lap[1:] - lap[:-1])
    mean_lap_diff = float(np.mean(lap_diff))

    if len(lap) >= 3:
        energy_series = lap.mean(axis=(1, 2))
        oscillation = float(np.mean(np.abs(np.diff(energy_series, n=2))))
    else:
        oscillation = 0.0

    raw_signal = 4.5 * mean_lap_diff + 12.0 * oscillation
    return float(max(0.0, min(1.0, raw_signal / (1.0 + raw_signal))))


def _extract_forensic_patches(pil_img: Image.Image, crop_size: int = 224) -> list[Image.Image]:
    rgb = pil_img.convert("RGB")
    w, h = rgb.size

    scale = 256.0 / max(min(w, h), 1)
    rw, rh = max(crop_size, int(round(w * scale))), max(crop_size, int(round(h * scale)))
    resized = rgb.resize((rw, rh), Image.BICUBIC)
    left, top = (rw - crop_size) // 2, (rh - crop_size) // 2
    center_overview = resized.crop((left, top, left + crop_size, top + crop_size))
    patches = [center_overview, ImageOps.mirror(center_overview)]

    if w >= crop_size and h >= crop_size:
        cx, cy = (w - crop_size) // 2, (h - crop_size) // 2
        patches.append(rgb.crop((cx, cy, cx + crop_size, cy + crop_size)))
        q1_x, q1_y = max(0, w // 4 - crop_size // 2), max(0, h // 3 - crop_size // 2)
        patches.append(rgb.crop((q1_x, q1_y, min(w, q1_x + crop_size), min(h, q1_y + crop_size))).resize((crop_size, crop_size), Image.BICUBIC))
        q2_x, q2_y = max(0, (3 * w) // 4 - crop_size // 2), max(0, h // 3 - crop_size // 2)
        patches.append(rgb.crop((q2_x, q2_y, min(w, q2_x + crop_size), min(h, q2_y + crop_size))).resize((crop_size, crop_size), Image.BICUBIC))
    return patches


def _predict_zeroshot_dinov2_images(pil_images: list[Image.Image], dev: torch.device) -> float | None:
    bundle = _get_zeroshot_dinov2(dev)
    if bundle is None or not pil_images:
        return None
    processor, model = bundle
    per_img_scores = []
    with torch.no_grad():
        for img in pil_images:
            patches = _extract_forensic_patches(img, crop_size=224)
            px = processor(images=patches, return_tensors="pt")["pixel_values"].to(dev)
            with torch.amp.autocast("cuda" if dev.type == "cuda" else "cpu"):
                probs = torch.sigmoid(model(px)).float().cpu().numpy()
            per_img_scores.append(float(np.median(probs)))

    return float(np.median(per_img_scores))


def _calibrate_prob(raw_prob: float, opt_thresh: float) -> float:
    if abs(opt_thresh - 0.50) < 1e-4:
        return raw_prob
    if raw_prob <= opt_thresh:
        return 0.50 * (raw_prob / max(opt_thresh, 1e-6))
    return 0.50 + 0.50 * ((raw_prob - opt_thresh) / max(1.0 - opt_thresh, 1e-6))


def _extract_temp_wav(video_path: str, out_wav_path: str, min_duration_sec: float = 1.2) -> bool:
    cmd = [
        "ffmpeg", "-y", "-i", video_path, "-vn",
        "-af", "highpass=f=80,lowpass=f=7400",
        "-acodec", "pcm_s16le", "-ar", "16000", "-ac", "1",
        "-loglevel", "error", out_wav_path,
    ]
    res = subprocess.run(cmd, capture_output=True)
    if res.returncode != 0 or not os.path.exists(out_wav_path):
        return False
    min_bytes = int(32000 * min_duration_sec)
    return os.path.getsize(out_wav_path) >= min_bytes


def _aspect_preserving_views(pil_img: Image.Image, target_size: int) -> list[Image.Image]:
    w, h = pil_img.size
    scale = target_size / min(w, h)
    new_w, new_h = max(target_size, int(round(w * scale))), max(target_size, int(round(h * scale)))
    resized = pil_img.resize((new_w, new_h), Image.BICUBIC)
    left = (new_w - target_size) // 2
    top = (new_h - target_size) // 2
    v1 = resized.crop((left, top, left + target_size, top + target_size))
    v2 = ImageOps.mirror(v1)

    zw, zh = int(w * 0.80), int(h * 0.80)
    zl, zt = (w - zw) // 2, (h - zh) // 2
    z_crop = pil_img.crop((zl, zt, zl + zw, zt + zh))
    z_scale = target_size / min(zw, zh)
    znw, znh = max(target_size, int(round(zw * z_scale))), max(target_size, int(round(zh * z_scale)))
    z_resized = z_crop.resize((znw, znh), Image.BICUBIC)
    v3 = z_resized.crop(((znw - target_size) // 2, (znh - target_size) // 2,
                         (znw - target_size) // 2 + target_size, (znh - target_size) // 2 + target_size))
    v4 = ImageOps.mirror(v3)
    return [v1, v2, v3, v4]


def _extract_active_interior_keyframes(video_path: str, max_frames: int = 5) -> list[Image.Image]:
    pils = []
    cap = cv2.VideoCapture(video_path)
    total_f = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_f > 5:
        fractions = np.linspace(0.10, 0.72, max_frames)
        for frac in fractions:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(total_f * float(frac)))
            ok, frame = cap.read()
            if ok and frame is not None:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                pils.append(Image.fromarray(rgb))
    cap.release()

    if pils:
        return pils

    with tempfile.TemporaryDirectory() as tmpdir:
        out_pattern = os.path.join(tmpdir, "kf_%02d.jpg")
        subprocess.run(
            [
                "ffmpeg", "-y", "-i", video_path,
                "-vf", "fps=1", "-frames:v", str(max_frames),
                "-q:v", "2", "-loglevel", "error", out_pattern,
            ],
            capture_output=True,
            timeout=15,
        )
        for jpg in sorted(Path(tmpdir).glob("kf_*.jpg")):
            pils.append(Image.open(jpg).convert("RGB"))
    return pils


def _score_video_frames_with_forensic_models(
    video_path: str,
    image_ckpt: str = "models/image_efficientnet_b0.pt",
    visual_ckpt: str = "models/visual_efficientnet_b0.pt",
    device: str = "cuda",
) -> tuple[float | None, float | None, float | None]:
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    pils = _extract_active_interior_keyframes(video_path, max_frames=5)
    if not pils:
        return None, None, None

    dino_prob = _predict_zeroshot_dinov2_images(pils, dev)
    face_prob = _predict_face_forensic_images(pils, dev)

    srm_prob = None
    model, _, opt_thresh, crop_size, mode_type = _get_image_model(image_ckpt, visual_ckpt, dev)
    if mode_type in {"dual_convnext", "legacy_image"}:
        norm = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
        frame_probs = []
        with torch.no_grad():
            for pil_img in pils:
                views = _aspect_preserving_views(pil_img, crop_size)
                batch = torch.stack([norm(v) for v in views], dim=0).to(dev)
                probs = torch.sigmoid(model(batch))
                raw_p = float(0.70 * probs[:2].mean().item() + 0.30 * probs[2:].mean().item())
                frame_probs.append(_calibrate_prob(raw_p, opt_thresh))
        if frame_probs:
            srm_prob = float(np.median(frame_probs))

    return dino_prob, face_prob, srm_prob


def _analyze_single_image(
    image_path: str,
    visual_ckpt: str = "models/visual_efficientnet_b0.pt",
    image_ckpt: str = "models/image_efficientnet_b0.pt",
    device: str = "cuda",
) -> dict:
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    model, target_layer, opt_thresh, crop_size, mode_type = _get_image_model(image_ckpt, visual_ckpt, dev)
    activations, gradients = [], []

    fh = target_layer.register_forward_hook(lambda _, __, out: activations.append(out))
    bh = target_layer.register_full_backward_hook(lambda _, __, gout: gradients.append(gout[0]))

    try:
        orig_pil = ImageOps.exif_transpose(Image.open(image_path)).convert("RGB")
        dino_prob = _predict_zeroshot_dinov2_images([orig_pil], dev)
        face_prob = _predict_face_forensic_images([orig_pil], dev)

        views = _aspect_preserving_views(orig_pil, crop_size)
        norm = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
        batch = torch.stack([norm(v) for v in views], dim=0).to(dev)

        with torch.enable_grad():
            model.zero_grad()
            if mode_type in {"dual_convnext", "legacy_image"}:
                logits = model(batch)
            else:
                logits, _ = model(batch.unsqueeze(1).repeat(1, NUM_FRAMES, 1, 1, 1))

            probs = torch.sigmoid(logits)
            primary_prob = float(probs[:2].mean().item())
            zoomed_prob = float(probs[2:].mean().item())
            raw_prob = 0.70 * primary_prob + 0.30 * zoomed_prob
            srm_prob = _calibrate_prob(raw_prob, opt_thresh)
            logits[0].backward()

        scores, weights = [], []
        if dino_prob is not None:
            scores.append(dino_prob)
            weights.append(0.45)
        if face_prob is not None:
            scores.append(face_prob)
            weights.append(0.45)
        scores.append(srm_prob)
        weights.append(0.10)
        final_prob = float(np.dot(scores, weights) / sum(weights))

        parts = []
        if dino_prob is not None:
            parts.append(f"Scene-DINOv2={dino_prob*100:.1f}%")
        if face_prob is not None:
            parts.append(f"Face-DINOv2={face_prob*100:.1f}%")
        parts.append(f"ConvNeXt-SRM={srm_prob*100:.1f}%")

        acts = activations[0][0].detach()
        grads = gradients[0][0].detach()
        cam_weights = grads.mean(dim=(1, 2), keepdim=True)
        cam = F.relu((cam_weights * acts).sum(dim=0, keepdim=True)).unsqueeze(0)
        cam_up = F.interpolate(cam, size=(crop_size, crop_size), mode="bilinear", align_corners=False)
        heatmap = cam_up.squeeze().cpu().numpy()

        h_min, h_max = heatmap.min(), heatmap.max()
        heatmap_norm = (heatmap - h_min) / (h_max - h_min + 1e-8)
        heatmap_color = cv2.cvtColor(
            cv2.applyColorMap(np.uint8(255 * heatmap_norm), cv2.COLORMAP_JET),
            cv2.COLOR_BGR2RGB,
        )
        base_rgb = np.array(views[0])
        overlay = cv2.addWeighted(base_rgb, 0.60, heatmap_color, 0.40, 0)

        buf = BytesIO()
        Image.fromarray(overlay).save(buf, format="PNG")
        b64_str = base64.b64encode(buf.getvalue()).decode("utf-8")

        verdict_lbl = "SYNTHETIC / DEEPFAKE" if final_prob >= 0.5 else "REAL"
        summary = (
            f"Multi-Scale Forensic Ensemble predicts {verdict_lbl} ({final_prob*100:.2f}% fake score; "
            f"{', '.join(parts)}). Grad-CAM highlights peak spatial/noise evidence."
        )

        return {
            "fake_prob": round(final_prob, 4),
            "dino_prob": round(dino_prob, 4) if dino_prob is not None else None,
            "face_prob": round(face_prob, 4) if face_prob is not None else None,
            "srm_prob": round(srm_prob, 4),
            "logit": float(torch.logit(torch.tensor(min(max(final_prob, 1e-6), 1.0 - 1e-6))).item()),
            "timestamps": [0.0],
            "frame_importance": [1.0],
            "overlays_base64": [b64_str],
            "summary": summary,
        }
    finally:
        fh.remove()
        bh.remove()


def _trim_silence(wav: np.ndarray, threshold_ratio: float = 0.05) -> np.ndarray:
    peak = np.max(np.abs(wav))
    if peak < 1e-5:
        return wav
    active = np.where(np.abs(wav) > peak * threshold_ratio)[0]
    if len(active) < 8000:
        return wav
    start = max(0, active[0] - 1600)
    end = min(len(wav), active[-1] + 1600)
    return wav[start:end]


def _suppress_percussive_beats(wav: np.ndarray) -> np.ndarray:
    try:
        y_harm, y_perc = librosa.effects.hpss(wav)
        harm_e = float(np.mean(y_harm ** 2))
        perc_e = float(np.mean(y_perc ** 2))
        if perc_e > 0.35 * max(harm_e, 1e-8) and np.std(y_harm) > 1e-4:
            return y_harm.astype(np.float32)
    except Exception:
        pass
    return wav


def _estimate_spectral_flatness(wav: np.ndarray) -> float:
    try:
        flatness = librosa.feature.spectral_flatness(y=wav, n_fft=512, hop_length=256)[0]
        return float(np.median(flatness))
    except Exception:
        return 0.05


def _run_calibrated_audio(wav_path: str, audio_ckpt: str, device: str) -> dict:
    dev = torch.device(device if torch.cuda.is_available() else "cpu")

    wav, _ = sf.read(wav_path, dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    wav = _trim_silence(wav)
    wav = _suppress_percussive_beats(wav)

    max_len = 16000 * 10
    if len(wav) > max_len:
        wav = wav[:max_len]
    elif len(wav) < 16000:
        wav = np.pad(wav, (0, 16000 - len(wav)))

    duration_sec = len(wav) / 16000.0
    flatness = _estimate_spectral_flatness(wav)
    wav_norm = (wav - wav.mean()) / (wav.std() + 1e-6)
    win_len = 16000 * 4

    xlsr_model = _get_universal_xlsr(dev)
    xlsr_prob = None
    hidden = None
    if xlsr_model is not None:
        with torch.enable_grad():
            full_inp = torch.tensor(wav_norm, dtype=torch.float32, device=dev).unsqueeze(0).requires_grad_(True)
            xlsr_model.zero_grad()
            full_logit, hidden = xlsr_model(full_inp, capture_grad=True)
            full_logit.backward()

        xlsr_logits = [float(full_logit.detach().item())]
        if len(wav_norm) > win_len + 8000:
            with torch.no_grad():
                for start in [0, (len(wav_norm) - win_len) // 2, len(wav_norm) - win_len]:
                    seg = wav_norm[start : start + win_len]
                    seg = (seg - seg.mean()) / (seg.std() + 1e-6)
                    seg_t = torch.tensor(seg, dtype=torch.float32, device=dev).unsqueeze(0)
                    seg_logit, _ = xlsr_model(seg_t, capture_grad=False)
                    xlsr_logits.append(float(seg_logit.item()))
        xlsr_prob = float(torch.sigmoid(torch.tensor(float(np.median(xlsr_logits)))).item())

    base_bundle = _get_base_audio_model(audio_ckpt, dev)
    base_prob = None
    if base_bundle is not None:
        base_model, opt_thresh = base_bundle
        if hidden is None:
            with torch.enable_grad():
                full_inp = torch.tensor(wav_norm, dtype=torch.float32, device=dev).unsqueeze(0).requires_grad_(True)
                base_model.zero_grad()
                b_logit, hidden = base_model(full_inp, capture_grad=True)
                b_logit.backward()
            base_logits = [float(b_logit.detach().item())]
        else:
            with torch.no_grad():
                full_inp = torch.tensor(wav_norm, dtype=torch.float32, device=dev).unsqueeze(0)
                b_logit, _ = base_model(full_inp, capture_grad=False)
            base_logits = [float(b_logit.item())]

        if len(wav_norm) > win_len + 8000:
            with torch.no_grad():
                for start in [0, (len(wav_norm) - win_len) // 2, len(wav_norm) - win_len]:
                    seg = wav_norm[start : start + win_len]
                    seg = (seg - seg.mean()) / (seg.std() + 1e-6)
                    seg_t = torch.tensor(seg, dtype=torch.float32, device=dev).unsqueeze(0)
                    seg_logit, _ = base_model(seg_t, capture_grad=False)
                    base_logits.append(float(seg_logit.item()))

        raw_p = float(torch.sigmoid(torch.tensor(float(np.median(base_logits)))).item())
        base_prob = _calibrate_prob(raw_p, opt_thresh)

    if xlsr_prob is not None and base_prob is not None:
        final_p = 0.65 * xlsr_prob + 0.35 * base_prob
        detail_str = f"Universal XLS-R={xlsr_prob*100:.1f}%, Wav2Vec2={base_prob*100:.1f}%"
    elif xlsr_prob is not None:
        final_p = xlsr_prob
        detail_str = f"Universal XLS-R={xlsr_prob*100:.1f}%"
    else:
        final_p = base_prob if base_prob is not None else 0.5
        detail_str = f"Wav2Vec2={final_p*100:.1f}%"

    cal_logit = float(torch.logit(torch.tensor(min(max(final_p, 1e-6), 1.0 - 1e-6))).item())

    if hidden is not None and hidden.grad is not None:
        grads = hidden.grad[0].detach()
        acts = hidden[0].detach()
        saliency = torch.relu((grads * acts).sum(dim=-1)).cpu().numpy()
    elif hidden is not None:
        saliency = hidden[0].detach().norm(dim=-1).cpu().numpy()
    else:
        saliency = np.zeros(50, dtype=np.float32)

    if saliency.max() > saliency.min():
        saliency = (saliency - saliency.min()) / (saliency.max() - saliency.min())
    else:
        saliency = np.zeros_like(saliency)

    num_bins = min(50, len(saliency))
    bins = np.array_split(saliency, num_bins)
    scores = [round(float(b.mean()), 4) for b in bins]
    times = [round(float(i * duration_sec / max(num_bins, 1)), 2) for i in range(num_bins)]

    peak_idx = int(np.argmax(scores)) if scores else 0
    peak_start = times[peak_idx] if times else 0.0
    peak_end = round(min(duration_sec, peak_start + duration_sec / max(num_bins, 1)), 2)

    verdict_lbl = "SYNTHETIC / CLONED SPEECH" if final_p >= 0.5 else "REAL SPEECH"
    summary = (
        f"Universal Audio Ensemble predicts {verdict_lbl} ({final_p*100:.2f}% fake score; "
        f"{detail_str}). Peak acoustic saliency at {peak_start:.2f}s–{peak_end:.2f}s."
    )

    return {
        "fake_prob": round(final_p, 4),
        "xlsr_prob": round(xlsr_prob, 4) if xlsr_prob is not None else None,
        "wav2vec_prob": round(base_prob, 4) if base_prob is not None else None,
        "spectral_flatness": round(flatness, 4),
        "logit": cal_logit,
        "timestamps": times,
        "scores": scores,
        "saliency_scores": scores,
        "peak_window": [peak_start, peak_end],
        "summary": summary,
    }


def _add_derived_features(feat_dict: dict) -> dict:
    d = dict(feat_dict)
    vis_vals = [
        float(d.get("dino_prob", 0.0)),
        float(d.get("face_prob", 0.0)) if float(d.get("has_face", 0.0)) > 0.5 else 0.0,
        float(d.get("flicker_prob", 0.0)),
        float(d.get("srm_prob", 0.0)),
    ]
    d["max_vis_prob"] = max(vis_vals)
    if float(d.get("has_audio", 0.0)) > 0.5:
        gap = abs(float(d.get("xlsr_prob", 0.0)) - float(d.get("wav2vec_prob", 0.0)))
        d["audio_agreement"] = max(0.0, 1.0 - gap)
    else:
        d["audio_agreement"] = 0.0
    return d


def extract_raw_specialist_features(
    file_path: str,
    visual_ckpt: str = "models/visual_efficientnet_b0.pt",
    image_ckpt: str = "models/image_efficientnet_b0.pt",
    audio_ckpt: str = "models/audio_wav2vec2.pt",
    device: str = "cuda",
) -> tuple[str, dict | None, dict | None, dict]:
    """Extracts standardized specialist scores & metadata vector for calibration or inference."""
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    ext = Path(file_path).suffix.lower()

    vis_res = None
    aud_res = None

    if ext in IMAGE_EXTS:
        media_type = "image"
        vis_res = _analyze_single_image(file_path, visual_ckpt=visual_ckpt, image_ckpt=image_ckpt, device=device)
        feat_dict = _add_derived_features({
            "dino_prob": float(vis_res["dino_prob"] or 0.0),
            "face_prob": float(vis_res["face_prob"] or 0.0),
            "has_face": 1.0 if vis_res["face_prob"] is not None else 0.0,
            "flicker_prob": 0.0,
            "srm_prob": float(vis_res["srm_prob"] or 0.0),
            "temporal_prob": 0.0,
            "xlsr_prob": 0.0,
            "wav2vec_prob": 0.0,
            "has_audio": 0.0,
            "spectral_flatness": 0.0,
        })
        return media_type, vis_res, None, feat_dict

    if ext in AUDIO_EXTS:
        media_type = "audio"
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp_wav:
            tmp_wav_path = tmp_wav.name
        try:
            subprocess.run(
                [
                    "ffmpeg", "-y", "-i", file_path,
                    "-af", "highpass=f=80,lowpass=f=7400",
                    "-acodec", "pcm_s16le", "-ar", "16000", "-ac", "1",
                    "-loglevel", "error", tmp_wav_path,
                ],
                check=True,
            )
            aud_res = _run_calibrated_audio(tmp_wav_path, audio_ckpt=audio_ckpt, device=device)
        finally:
            if os.path.exists(tmp_wav_path):
                os.remove(tmp_wav_path)

        feat_dict = _add_derived_features({
            "dino_prob": 0.0,
            "face_prob": 0.0,
            "has_face": 0.0,
            "flicker_prob": 0.0,
            "srm_prob": 0.0,
            "temporal_prob": 0.0,
            "xlsr_prob": float(aud_res["xlsr_prob"] or 0.0),
            "wav2vec_prob": float(aud_res["wav2vec_prob"] or 0.0),
            "has_audio": 1.0,
            "spectral_flatness": float(aud_res["spectral_flatness"]),
        })
        return media_type, None, aud_res, feat_dict

    if ext in VIDEO_EXTS:
        vis_raw = get_visual_gradcam(video_path=file_path, checkpoint_path=visual_ckpt, device=device)
        temporal_prob = float(vis_raw["fake_prob"])
        dino_prob, face_prob, srm_prob = _score_video_frames_with_forensic_models(
            file_path, image_ckpt=image_ckpt, visual_ckpt=visual_ckpt, device=device
        )
        flicker_prob = _predict_temporal_flicker_video(file_path, dev)
        motion_anomaly = _compute_dance_motion_anomaly(file_path)

        active_scores, weights = [], []
        if dino_prob is not None:
            active_scores.append(dino_prob)
            weights.append(0.45)
        if face_prob is not None:
            active_scores.append(face_prob)
            weights.append(0.30)
        if flicker_prob is not None:
            active_scores.append(flicker_prob)
            weights.append(0.10)
        if srm_prob is not None:
            active_scores.append(srm_prob)
            weights.append(0.08)
        active_scores.append(temporal_prob)
        weights.append(0.07)

        vis_prob = float(np.dot(active_scores, weights) / sum(weights))
        if motion_anomaly is not None and flicker_prob is not None and flicker_prob > 0.55:
            vis_prob = float(min(1.0, 0.94 * vis_prob + 0.06 * max(vis_prob, motion_anomaly)))

        detail_parts = []
        if face_prob is not None:
            detail_parts.append(f"Face-DINOv2={face_prob*100:.1f}%")
        if dino_prob is not None:
            detail_parts.append(f"Scene-DINOv2={dino_prob*100:.1f}%")
        if flicker_prob is not None:
            detail_parts.append(f"3D-Flicker={flicker_prob*100:.1f}%")
        if srm_prob is not None:
            detail_parts.append(f"ConvNeXt-SRM={srm_prob*100:.1f}%")
        detail_parts.append(f"Temporal={temporal_prob*100:.1f}%")

        vis_lbl = "SYNTHETIC / AI-EDITED" if vis_prob >= 0.50 else "REAL"
        peak_idx = int(np.argmax(vis_raw["frame_importance"])) if vis_raw["frame_importance"] else 0
        peak_t = vis_raw["timestamps"][peak_idx] if vis_raw["timestamps"] else 0.0
        peak_w = vis_raw["frame_importance"][peak_idx] * 100 if vis_raw["frame_importance"] else 100.0
        vis_summary = (
            f"Visual Forensics predicts {vis_lbl} ({vis_prob*100:.2f}% fake probability). "
            f"Peak spatial activation at t={peak_t:.2f}s (weight {peak_w:.1f}%). "
            f"| 4-Specialist Breakdown ({', '.join(detail_parts)})."
        )

        vis_res = {
            "fake_prob": round(vis_prob, 4),
            "face_prob": round(face_prob, 4) if face_prob is not None else None,
            "dino_prob": round(dino_prob, 4) if dino_prob is not None else None,
            "flicker_prob": round(flicker_prob, 4) if flicker_prob is not None else None,
            "srm_prob": round(srm_prob, 4) if srm_prob is not None else None,
            "temporal_prob": round(temporal_prob, 4),
            "timestamps": vis_raw["timestamps"],
            "frame_importance": vis_raw["frame_importance"],
            "overlays_base64": vis_raw["overlays_base64"],
            "summary": vis_summary,
        }

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp_wav:
            tmp_wav_path = tmp_wav.name
        try:
            has_audio = _extract_temp_wav(file_path, tmp_wav_path, min_duration_sec=1.2)
            if has_audio and (os.path.exists(UNIVERSAL_XLSR_CKPT) or os.path.exists(audio_ckpt)):
                aud_res = _run_calibrated_audio(tmp_wav_path, audio_ckpt=audio_ckpt, device=device)
        finally:
            if os.path.exists(tmp_wav_path):
                os.remove(tmp_wav_path)

        media_type = "video_audiovisual" if aud_res is not None else "video_silent"
        feat_dict = _add_derived_features({
            "dino_prob": float(dino_prob or 0.0),
            "face_prob": float(face_prob or 0.0),
            "has_face": 1.0 if face_prob is not None else 0.0,
            "flicker_prob": float(flicker_prob or 0.0),
            "srm_prob": float(srm_prob or 0.0),
            "temporal_prob": float(temporal_prob),
            "xlsr_prob": float(aud_res["xlsr_prob"] or 0.0) if aud_res else 0.0,
            "wav2vec_prob": float(aud_res["wav2vec_prob"] or 0.0) if aud_res else 0.0,
            "has_audio": 1.0 if aud_res is not None else 0.0,
            "spectral_flatness": float(aud_res["spectral_flatness"]) if aud_res else 0.0,
        })
        return media_type, vis_res, aud_res, feat_dict

    raise ValueError(f"Unsupported file format: {ext}")


def _has_wide_audio_disagreement(aud_res: dict | None, max_gap: float = 0.75) -> tuple[bool, float]:
    if not aud_res:
        return False, 0.0
    xp = aud_res.get("xlsr_prob")
    wp = aud_res.get("wav2vec_prob")
    if xp is None or wp is None:
        return False, 0.0
    gap = abs(float(xp) - float(wp))
    return gap >= max_gap, gap


def _predict_with_subcalibrator(meta_bundle: dict | None, model_key: str, feat_key: str, feat_dict: dict) -> float | None:
    if not meta_bundle:
        return None
    sub_model = meta_bundle.get(model_key)
    sub_cols = meta_bundle.get(feat_key)
    if sub_model is None or not sub_cols:
        return None
    x_vec = np.array([[float(feat_dict.get(c, 0.0)) for c in sub_cols]], dtype=np.float32)
    return float(sub_model.predict_proba(x_vec)[0, 1])


def analyze_media(
    file_path: str,
    visual_ckpt: str = "models/visual_efficientnet_b0.pt",
    image_ckpt: str = "models/image_efficientnet_b0.pt",
    audio_ckpt: str = "models/audio_wav2vec2.pt",
    fusion_ckpt: str = "models/fusion_mlp.pt",
    device: str = "cuda",
    uncertain_margin: float = 0.04,
    conflict_threshold: float = 0.70,
    max_audio_disagreement: float = 0.75,
) -> dict:
    t_start = time.perf_counter()
    media_type, vis_res, aud_res, feat_dict = extract_raw_specialist_features(
        file_path, visual_ckpt=visual_ckpt, image_ckpt=image_ckpt, audio_ckpt=audio_ckpt, device=device
    )

    meta_bundle = _get_meta_fusion_calibrator()
    modality_conflict = False
    audio_disagreement, audio_gap = _has_wide_audio_disagreement(aud_res, max_gap=max_audio_disagreement)

    if media_type == "image":
        cal_vis = _predict_with_subcalibrator(meta_bundle, "visual_model", "visual_features", feat_dict)
        fused_prob = cal_vis if cal_vis is not None else vis_res["fake_prob"]
        mode = (
            "Calibrated Visual Meta-Fusion (Image)"
            if cal_vis is not None
            else "Image-Only (Scene + Multi-Face DINOv2-Large + SRM + Grad-CAM)"
        )
    elif media_type == "audio":
        cal_aud = _predict_with_subcalibrator(meta_bundle, "audio_model", "audio_features", feat_dict)
        fused_prob = cal_aud if cal_aud is not None else aud_res["fake_prob"]
        mode = (
            "Calibrated Audio Meta-Fusion (XLS-R + Wav2Vec2)"
            if cal_aud is not None
            else "Audio-Only (Multilingual XLS-R-300M + Wav2Vec2 + Vocal Isolation)"
        )
    elif media_type == "video_audiovisual":
        vis_p = vis_res["fake_prob"]
        aud_p = aud_res["fake_prob"]
        av_model = (meta_bundle or {}).get("audiovisual_model") or (meta_bundle or {}).get("model")
        feat_cols = (meta_bundle or {}).get("audiovisual_features") or (meta_bundle or {}).get("features")
        if av_model is not None and feat_cols:
            x_vec = np.array([[float(feat_dict.get(c, 0.0)) for c in feat_cols]], dtype=np.float32)
            fused_prob = float(av_model.predict_proba(x_vec)[0, 1])
            mode = "Calibrated Logistic Meta-Fusion (4-Specialist Stack)"
        elif audio_disagreement:
            fused_prob = 0.75 * vis_p + 0.25 * aud_p
            mode = "Multimodal 4-Specialist Ensemble (Conflicting Audio Guard)"
        else:
            fused_prob = 0.55 * vis_p + 0.45 * aud_p
            mode = "Multimodal 4-Specialist Ensemble (Uncalibrated Fallback)"

        modality_conflict = (
            abs(vis_p - aud_p) >= conflict_threshold
            and 0.35 < fused_prob < 0.65
        )
    else:
        cal_vis = _predict_with_subcalibrator(meta_bundle, "visual_model", "visual_features", feat_dict)
        fused_prob = cal_vis if cal_vis is not None else vis_res["fake_prob"]
        mode = (
            "Calibrated Visual Meta-Fusion (Silent Video)"
            if cal_vis is not None
            else "Silent Video (Face + Scene DINOv2 + 3D-Flicker + Grad-CAM)"
        )

    fused_prob = max(0.0, min(1.0, float(fused_prob)))

    strong_audio_split = audio_disagreement and (0.35 < fused_prob < 0.65)

    if strong_audio_split:
        verdict = "UNCERTAIN"
        uncertainty_reason = (
            f"Extreme acoustic model disagreement (XLS-R={aud_res['xlsr_prob']*100:.1f}% vs "
            f"Wav2Vec2={aud_res['wav2vec_prob']*100:.1f}%, gap={audio_gap*100:.1f}%) with borderline fusion."
        )
    elif abs(fused_prob - 0.5) < uncertain_margin:
        verdict = "UNCERTAIN"
        uncertainty_reason = (
            f"Low decision margin (calibrated probability {fused_prob:.2f} within +/-{uncertain_margin:.2f} "
            f"of 0.50 threshold)."
        )
    elif modality_conflict:
        verdict = "UNCERTAIN"
        uncertainty_reason = (
            f"Conflicting modality evidence (Visual={vis_res['fake_prob']*100:.1f}% vs "
            f"Audio={aud_res['fake_prob']*100:.1f}%)."
        )
    elif fused_prob >= 0.5:
        verdict = "DEEPFAKE / SYNTHETIC"
        uncertainty_reason = None
    else:
        verdict = "AUTHENTIC / REAL"
        uncertainty_reason = None

    elapsed_ms = round((time.perf_counter() - t_start) * 1000, 1)

    return {
        "file_name": Path(file_path).name,
        "media_type": media_type,
        "verdict": verdict,
        "uncertainty_reason": uncertainty_reason,
        "fused_fake_prob": round(fused_prob, 4),
        "confidence_pct": round((fused_prob if fused_prob >= 0.5 else 1.0 - fused_prob) * 100, 2),
        "mode": mode,
        "inference_time_ms": elapsed_ms,
        "visual": vis_res,
        "audio": aud_res,
    }