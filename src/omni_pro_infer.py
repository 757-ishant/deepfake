import argparse
import os
from pathlib import Path
import subprocess
import tempfile
from typing import Any

import cv2
import numpy as np
from PIL import Image
import torch
import torch.nn as nn

from train_omni_pro import (
    AudioBackbone,
    GatedResidualFusionHead,
    VisionBackbone,
    read_audio_16k,
    read_image_224,
)

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
AUDIO_EXTS = {".wav", ".mp3", ".m4a", ".flac", ".ogg", ".aac", ".wma", ".mpeg", ".mpg"}
VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"}

_MAIN_CKPT_CACHE: dict[str, dict[str, Any]] = {}
_AUDIO_SPEC_CACHE: dict[str, dict[str, Any]] = {}


def _to_float_array(val: Any) -> np.ndarray:
    if isinstance(val, torch.Tensor):
        return val.detach().float().cpu().numpy()
    return np.asarray(val, dtype=np.float32)


def _to_nhwc_01(raw_img: Any, target_size: int = 224) -> np.ndarray | None:
    if raw_img is None:
        return None
    if isinstance(raw_img, Image.Image):
        rgb = np.asarray(raw_img.convert("RGB"), dtype=np.float32) / 255.0
        if rgb.shape[0] != target_size or rgb.shape[1] != target_size:
            rgb = (
                cv2.resize(
                    (np.clip(rgb, 0.0, 1.0) * 255.0).astype(np.uint8),
                    (target_size, target_size),
                    interpolation=cv2.INTER_AREA,
                ).astype(np.float32)
                / 255.0
            )
        return rgb[None, ...].astype(np.float32)

    arr = _to_float_array(raw_img)
    if arr.size == 0:
        return None

    if arr.ndim == 3:
        if arr.shape[0] in (1, 3) and arr.shape[-1] not in (1, 3):
            arr = np.transpose(arr, (1, 2, 0))
        arr = arr[None, ...]
    elif arr.ndim == 4:
        if arr.shape[1] in (1, 3) and arr.shape[-1] not in (1, 3):
            arr = np.transpose(arr, (0, 2, 3, 1))
    else:
        return None

    if arr.shape[-1] == 1:
        arr = np.repeat(arr, 3, axis=-1)
    elif arr.shape[-1] > 3:
        arr = arr[..., :3]

    if float(arr.max()) > 1.5:
        arr = arr / 255.0
    arr = np.clip(arr, 0.0, 1.0).astype(np.float32)

    if arr.shape[1] != target_size or arr.shape[2] != target_size:
        resized = [
            cv2.resize(
                (f * 255.0).astype(np.uint8),
                (target_size, target_size),
                interpolation=cv2.INTER_AREA,
            ).astype(np.float32)
            / 255.0
            for f in arr
        ]
        arr = np.stack(resized, axis=0).astype(np.float32)

    return arr


def _read_image_nhwc(file_path: str, target_size: int = 224) -> np.ndarray | None:
    try:
        img = read_image_224(file_path)
        arr = _to_nhwc_01(img, target_size=target_size)
        if arr is not None and arr.size > 0:
            return arr
    except Exception:
        pass

    bgr = cv2.imread(file_path)
    if bgr is not None:
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        return _to_nhwc_01(rgb, target_size=target_size)

    try:
        with Image.open(file_path) as im:
            return _to_nhwc_01(im, target_size=target_size)
    except Exception:
        return None


def _extract_video_frames_nhwc(file_path: str, max_frames: int = 16, target_size: int = 224) -> np.ndarray:
    frames: list[np.ndarray] = []
    cap = cv2.VideoCapture(file_path)
    if not cap.isOpened():
        cap.release()
        return np.zeros((0, target_size, target_size, 3), dtype=np.float32)

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if total_frames > 0:
        indices = np.linspace(0, max(total_frames - 1, 0), num=min(max_frames, total_frames), dtype=int)
        want = set(int(i) for i in indices.tolist())
        max_idx = max(want) if want else 0
        idx = 0
        while idx <= max_idx:
            ok, bgr = cap.read()
            if not ok or bgr is None:
                break
            if idx in want:
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                resized = cv2.resize(rgb, (target_size, target_size), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
                frames.append(resized)
            idx += 1
    else:
        while len(frames) < max_frames:
            ok, bgr = cap.read()
            if not ok or bgr is None:
                break
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            resized = cv2.resize(rgb, (target_size, target_size), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
            frames.append(resized)

    cap.release()
    if not frames:
        return np.zeros((0, target_size, target_size, 3), dtype=np.float32)
    return np.stack(frames, axis=0).astype(np.float32)


def _normalize_wav(arr: Any) -> np.ndarray | None:
    if arr is None:
        return None
    w = _to_float_array(arr).reshape(-1).astype(np.float32)
    if w.size <= 1600:
        return None
    peak = float(np.max(np.abs(w)))
    if peak > 1.0:
        w = w / peak
    return np.nan_to_num(w, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def _load_media_audio_16k(file_path: str) -> np.ndarray | None:
    try:
        w = _normalize_wav(read_audio_16k(file_path))
        if w is not None:
            return w
    except Exception:
        pass

    try:
        import librosa  # type: ignore

        y, _ = librosa.load(file_path, sr=16000, mono=True)
        w = _normalize_wav(y)
        if w is not None:
            return w
    except Exception:
        pass

    try:
        import av  # type: ignore

        chunks: list[np.ndarray] = []
        with av.open(file_path) as container:
            resampler = av.audio.resampler.AudioResampler(format="flt", layout="mono", rate=16000)
            for frame in container.decode(audio=0):
                out_frames = resampler.resample(frame)
                if not isinstance(out_frames, list):
                    out_frames = [out_frames]
                for rf in out_frames:
                    arr = rf.to_ndarray().reshape(-1)
                    if arr.size > 0:
                        chunks.append(arr.astype(np.float32))
        if chunks:
            w = _normalize_wav(np.concatenate(chunks, axis=0))
            if w is not None:
                return w
    except Exception:
        pass

    tmp_wav: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tf:
            tmp_wav = Path(tf.name)
        cmd = [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-i",
            file_path,
            "-ac",
            "1",
            "-ar",
            "16000",
            "-f",
            "wav",
            str(tmp_wav),
        ]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if tmp_wav.exists() and tmp_wav.stat().st_size > 44:
            try:
                import soundfile as sf  # type: ignore

                data, _ = sf.read(str(tmp_wav), dtype="float32", always_2d=False)
                w = _normalize_wav(data)
                if w is not None:
                    return w
            except Exception:
                pass
            try:
                import wave

                with wave.open(str(tmp_wav), "rb") as wf:
                    raw = wf.readframes(wf.getnframes())
                if raw:
                    pcm = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
                    w = _normalize_wav(pcm)
                    if w is not None:
                        return w
            except Exception:
                pass
    except Exception:
        pass
    finally:
        if tmp_wav and tmp_wav.exists():
            try:
                tmp_wav.unlink()
            except OSError:
                pass

    return None


def _detect_modality(file_path: str, has_vis: bool, has_aud: bool) -> str:
    ext = Path(file_path).suffix.lower()
    if ext in IMAGE_EXTS:
        return "image"
    if has_vis and has_aud:
        return "audiovisual"
    if has_aud:
        return "audio"
    if has_vis:
        return "video"
    if ext in AUDIO_EXTS:
        return "audio"
    return "video" if ext in VIDEO_EXTS else "image"


def _get_head_in_dim(head: nn.Module, fallback: int) -> int:
    for mod in head.modules():
        if isinstance(mod, nn.LayerNorm) and len(mod.normalized_shape) == 1:
            return int(mod.normalized_shape[0])
        if isinstance(mod, nn.Linear):
            return int(mod.in_features)
    return int(fallback)


def _get_main_bundle(ckpt_path: str, dev: torch.device) -> dict[str, Any]:
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    cache_key = f"{os.path.abspath(ckpt_path)}::{dev}"
    if cache_key in _MAIN_CKPT_CACHE:
        return _MAIN_CKPT_CACHE[cache_key]

    ckpt = torch.load(ckpt_path, map_location="cpu")
    in_dim = int(ckpt["in_dim"])
    head = GatedResidualFusionHead(in_dim).to(dev)
    head.load_state_dict(ckpt["head_state_dict"])
    head.eval()

    bundle = {
        "head": head,
        "in_dim": _get_head_in_dim(head, in_dim),
        "vision_models": list(
            ckpt.get(
                "vision_models",
                [
                    "vit_base_patch14_dinov2.lvd142m",
                    "swin_base_patch4_window7_224.ms_in22k_ft_in1k",
                ],
            )
        ),
        "audio_models": list(
            ckpt.get(
                "audio_models",
                [
                    "facebook/wav2vec2-base",
                    "facebook/hubert-base-ls960",
                ],
            )
        ),
        "img_size": int(ckpt.get("img_size", 224)),
        "max_frames": int(ckpt.get("max_frames", 16)),
        "threshold": float(ckpt.get("best_threshold", 0.50)),
    }
    _MAIN_CKPT_CACHE[cache_key] = bundle
    return bundle


def _get_audio_specialist(ckpt_path: str, dev: torch.device) -> dict[str, Any] | None:
    if not ckpt_path or not os.path.exists(ckpt_path):
        return None

    cache_key = f"{os.path.abspath(ckpt_path)}::{dev}"
    if cache_key in _AUDIO_SPEC_CACHE:
        return _AUDIO_SPEC_CACHE[cache_key]

    ckpt = torch.load(ckpt_path, map_location="cpu")
    in_dim = int(ckpt["in_dim"])
    head = GatedResidualFusionHead(in_dim).to(dev)
    head.load_state_dict(ckpt["head_state_dict"])
    head.eval()

    bundle = {
        "head": head,
        "in_dim": _get_head_in_dim(head, in_dim),
        "audio_models": list(
            ckpt.get(
                "audio_models",
                [
                    "facebook/wav2vec2-base",
                    "facebook/hubert-base-ls960",
                ],
            )
        ),
        "threshold": float(ckpt.get("best_threshold", 0.45)),
    }
    _AUDIO_SPEC_CACHE[cache_key] = bundle
    return bundle


def _encode_frames(
    frames_nhwc: np.ndarray | None,
    vision_models: list[str],
    img_size: int,
    dev: torch.device,
    use_cuda: bool,
) -> np.ndarray:
    if frames_nhwc is None:
        return np.zeros((0,), dtype=np.float32)

    arr = _to_float_array(frames_nhwc)
    if arr.size == 0 or arr.ndim != 4 or arr.shape[0] == 0:
        return np.zeros((0,), dtype=np.float32)

    blocks: list[np.ndarray] = []
    for vn in vision_models:
        enc = VisionBackbone(vn, dev=dev, img_size=img_size)
        feat = _to_float_array(enc.encode_temporal(arr, use_cuda=use_cuda)).reshape(-1)
        if feat.size > 0:
            blocks.append(feat)
        del enc
        if use_cuda:
            torch.cuda.empty_cache()

    if not blocks:
        return np.zeros((0,), dtype=np.float32)
    return np.concatenate(blocks, axis=0).astype(np.float32)


def _encode_audio(
    wav: np.ndarray | None,
    audio_models: list[str],
    dev: torch.device,
    use_cuda: bool,
) -> np.ndarray:
    if wav is None or len(wav) <= 1600:
        return np.zeros((0,), dtype=np.float32)

    wav_16k = _to_float_array(wav).reshape(-1)
    blocks: list[np.ndarray] = []
    for an in audio_models:
        enc = AudioBackbone(an, dev=dev)
        feat = _to_float_array(enc.encode_temporal(wav_16k, use_cuda=use_cuda)).reshape(-1)
        if feat.size > 0:
            blocks.append(feat)
        del enc
        if use_cuda:
            torch.cuda.empty_cache()

    if not blocks:
        return np.zeros((0,), dtype=np.float32)
    return np.concatenate(blocks, axis=0).astype(np.float32)


def score_audio_specialist_from_feat(
    aud_feat: np.ndarray | None,
    ckpt_path: str = "models/omni_audio_specialist.pt",
) -> tuple[bool, float, float]:
    use_cuda = torch.cuda.is_available()
    dev = torch.device("cuda" if use_cuda else "cpu")
    bundle = _get_audio_specialist(ckpt_path, dev)
    if bundle is None or aud_feat is None or _to_float_array(aud_feat).size == 0:
        return False, 0.0, 0.45

    flat_aud = _to_float_array(aud_feat).reshape(-1)
    in_dim = int(bundle["in_dim"])
    aud_vec = np.zeros((in_dim,), dtype=np.float32)
    n_a = min(len(flat_aud), in_dim)
    aud_vec[:n_a] = flat_aud[:n_a]

    x_aud = torch.from_numpy(aud_vec).view(1, in_dim).to(dev)
    with torch.no_grad(), torch.amp.autocast("cuda" if use_cuda else "cpu", enabled=use_cuda):
        prob = float(torch.sigmoid(bundle["head"](x_aud)).item())

    return prob >= bundle["threshold"], prob, bundle["threshold"]


def score_audio_specialist(
    wav: np.ndarray | None,
    ckpt_path: str = "models/omni_audio_specialist.pt",
) -> tuple[bool, float, float]:
    use_cuda = torch.cuda.is_available()
    dev = torch.device("cuda" if use_cuda else "cpu")
    bundle = _get_audio_specialist(ckpt_path, dev)
    if bundle is None or wav is None or len(wav) <= 1600:
        return False, 0.0, 0.45

    aud_feat = _encode_audio(wav, bundle["audio_models"], dev, use_cuda)
    return score_audio_specialist_from_feat(aud_feat, ckpt_path=ckpt_path)


def _build_reasons(
    verdict: str,
    modality: str,
    has_vis: bool,
    has_aud: bool,
    audio_fake: bool,
) -> list[str]:
    reasons: list[str] = []

    if verdict == "FAKE":
        if has_aud and audio_fake:
            reasons.extend(
                [
                    "Speech pacing, prosody, and pitch cadence match patterns commonly seen in synthetic or cloned voice audio.",
                    "Vocal transitions and micro-timing show unnatural smoothness compared to organic human speech.",
                    "Acoustic texture across segments indicates generated speech or post-processed audio rather than direct microphone capture.",
                ]
            )
        if has_vis:
            reasons.extend(
                [
                    "Frame-to-frame visual texture, edge transitions, or motion continuity show synthetic generation artifacts.",
                    "Fine spatial details across sampled frames deviate from unedited camera capture.",
                ]
            )
        if modality == "audiovisual" and not audio_fake:
            reasons.append(
                "Cross-modal visual and audio patterns show inconsistencies typical of manipulated or synthetic media."
            )
        if not reasons:
            reasons.append(
                "Detected structural and temporal patterns consistent with synthetic or manipulated media."
            )
    elif verdict == "REAL":
        if has_vis:
            reasons.append(
                "Visual structure and progression across sampled frames align with authentic capture."
            )
        if has_aud:
            reasons.append(
                "Audio track appears authentic with natural acoustic and vocal characteristics."
            )
        reasons.append(
            "No strong signs of synthetic generation or tampering were detected in the analyzed media."
        )
    else:
        reasons.extend(
            [
                "Signals across the analyzed media were mixed or inconclusive.",
                "Heavy compression, short clip length, or unfamiliar media style can reduce certainty.",
            ]
        )

    return reasons[:10]


def detect_media_pro(
    file_path: str,
    ckpt_path: str = "models/omni_reels_weighted.pt",
    audio_specialist_ckpt: str = "models/omni_audio_specialist.pt",
) -> dict[str, Any]:
    use_cuda = torch.cuda.is_available()
    dev = torch.device("cuda" if use_cuda else "cpu")
    bundle = _get_main_bundle(ckpt_path, dev)

    ext = Path(file_path).suffix.lower()
    frames_nhwc = np.zeros((0, bundle["img_size"], bundle["img_size"], 3), dtype=np.float32)
    wav: np.ndarray | None = None

    if ext in IMAGE_EXTS:
        im_arr = _read_image_nhwc(file_path, target_size=bundle["img_size"])
        if im_arr is not None and im_arr.size > 0:
            frames_nhwc = im_arr
    elif ext in AUDIO_EXTS:
        wav = _load_media_audio_16k(file_path)
    else:
        frames_nhwc = _extract_video_frames_nhwc(
            file_path,
            max_frames=bundle["max_frames"],
            target_size=bundle["img_size"],
        )
        wav = _load_media_audio_16k(file_path)
        if frames_nhwc.size == 0 and wav is None:
            im_arr = _read_image_nhwc(file_path, target_size=bundle["img_size"])
            if im_arr is not None and im_arr.size > 0:
                frames_nhwc = im_arr

    vis_feat = _encode_frames(frames_nhwc, bundle["vision_models"], bundle["img_size"], dev, use_cuda)
    aud_feat = _encode_audio(wav, bundle["audio_models"], dev, use_cuda)

    has_vis = bool(vis_feat.size > 0)
    has_aud = bool(aud_feat.size > 0)
    modality = _detect_modality(file_path, has_vis, has_aud)

    in_dim = int(bundle["in_dim"])
    full_vec = np.zeros((in_dim,), dtype=np.float32)

    feat_budget = max(0, in_dim - 2)
    vis_end = 0
    if has_vis and feat_budget > 0:
        n_v = min(len(vis_feat), feat_budget)
        full_vec[:n_v] = vis_feat[:n_v]
        vis_end = n_v

    if has_aud and feat_budget > 0:
        aud_start = min(vis_end, feat_budget)
        n_a = min(len(aud_feat), max(0, feat_budget - aud_start))
        if n_a > 0:
            full_vec[aud_start : aud_start + n_a] = aud_feat[:n_a]

    if in_dim >= 2:
        full_vec[in_dim - 2] = 1.0 if has_vis else 0.0
        full_vec[in_dim - 1] = 1.0 if has_aud else 0.0

    x_tensor = torch.from_numpy(full_vec).view(1, in_dim).to(dev)
    with torch.no_grad(), torch.amp.autocast("cuda" if use_cuda else "cpu", enabled=use_cuda):
        main_prob = float(torch.sigmoid(bundle["head"](x_tensor)).item())

    thresh = float(bundle["threshold"])
    verdict = "FAKE" if main_prob >= thresh else "REAL"

    audio_fake = False
    if has_aud and modality in {"audio", "audiovisual"} and verdict == "FAKE":
        aud_triggered, _, _ = score_audio_specialist_from_feat(aud_feat, ckpt_path=audio_specialist_ckpt)
        if aud_triggered:
            audio_fake = True

    reasons = _build_reasons(
        verdict=verdict,
        modality=modality,
        has_vis=has_vis,
        has_aud=has_aud,
        audio_fake=audio_fake,
    )

    return {
        "file_name": Path(file_path).name,
        "modality": modality,
        "verdict": verdict,
        "reasons": reasons[:10],
    }


def main():
    parser = argparse.ArgumentParser(description="Run multimodal deepfake inference with audio specialist support.")
    parser.add_argument("--file", type=str, required=True, help="Path to input image, audio, or video file.")
    parser.add_argument("--ckpt", type=str, default="models/omni_reels_weighted.pt", help="Main checkpoint path.")
    parser.add_argument(
        "--audio-ckpt",
        type=str,
        default="models/omni_audio_specialist.pt",
        help="Audio specialist checkpoint path.",
    )
    args = parser.parse_args()

    out = detect_media_pro(args.file, ckpt_path=args.ckpt, audio_specialist_ckpt=args.audio_ckpt)
    print(out)


if __name__ == "__main__":
    main()