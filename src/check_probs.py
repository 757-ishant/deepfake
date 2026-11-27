from pathlib import Path
import numpy as np
import torch

from omni_pro_infer import detect_media_pro
from train_omni_pro import (
    AUDIO_EXTS,
    AudioBackbone,
    GatedResidualFusionHead,
    IMAGE_EXTS,
    VisionBackbone,
    read_audio_16k,
    read_image_224,
    read_video_frames_224,
)


def raw_prob(file_path: str, ckpt_path: str = "models/omni_pro_multimodal.pt") -> tuple[float, float]:
    use_cuda = torch.cuda.is_available()
    dev = torch.device("cuda" if use_cuda else "cpu")
    ckpt = torch.load(ckpt_path, map_location=dev)

    vis_names = list(ckpt.get("vision_models", ["vit_base_patch14_dinov2.lvd142m"]))
    aud_names = list(ckpt.get("audio_models", ["facebook/wav2vec2-base"]))
    img_size = int(ckpt.get("img_size", 224))
    max_frames = int(ckpt.get("max_frames", 16))
    thresh = float(ckpt.get("best_threshold", 0.50))

    p = Path(file_path)
    ext = p.suffix.lower()
    is_audio = ".mp3" in p.name.lower() or ext in AUDIO_EXTS

    if ext in IMAGE_EXTS:
        frames, wav, has_vis, has_aud = read_image_224(file_path), None, True, False
    elif is_audio:
        wav = read_audio_16k(file_path)
        frames, has_vis, has_aud = None, None, wav is not None
    else:
        frames = read_video_frames_224(file_path, max_frames=max_frames)
        wav = read_audio_16k(file_path)
        has_vis, has_aud = True, wav is not None

    parts: list[np.ndarray] = []
    for vn in vis_names:
        enc = VisionBackbone(vn, dev=dev, img_size=img_size)
        parts.append(enc.encode_temporal(frames, use_cuda=use_cuda) if (has_vis and frames is not None) else np.zeros(enc.dim * 3, dtype=np.float32))
        del enc
        if use_cuda:
            torch.cuda.empty_cache()

    for an in aud_names:
        enc = AudioBackbone(an, dev=dev)
        parts.append(enc.encode_temporal(wav, use_cuda=use_cuda) if (has_aud and wav is not None) else np.zeros(enc.dim * 3, dtype=np.float32))
        del enc
        if use_cuda:
            torch.cuda.empty_cache()

    parts.append(np.array([1.0 if has_vis else 0.0, 1.0 if has_aud else 0.0], dtype=np.float32))
    feat = np.concatenate(parts, axis=-1).astype(np.float32)

    head = GatedResidualFusionHead(int(ckpt["in_dim"])).to(dev)
    head.load_state_dict(ckpt["head_state_dict"])
    head.eval()

    with torch.no_grad(), torch.amp.autocast("cuda" if use_cuda else "cpu", enabled=use_cuda):
        prob = float(torch.sigmoid(head(torch.from_numpy(feat).unsqueeze(0).to(dev))).float().item())
    return prob, thresh


def main():
    files = [
        r"C:\Users\ishan\Desktop\WhatsApp Video 2026-11-24 at 3.59.04 PM (2).mp4",
        r"C:\Users\ishan\Desktop\4.mp3.mpeg",
    ]
    for f in files:
        if Path(f).exists():
            prob, thresh = raw_prob(f)
            res = detect_media_pro(f)
            print(f"{Path(f).name} -> prob={prob:.4f} | thresh={thresh:.2f} | verdict={res['verdict']}")


if __name__ == "__main__":
    main()