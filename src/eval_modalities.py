import argparse
import csv
import glob
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
import torch

from omni_pro_infer import (
    _extract_video_frames_nhwc,
    _get_main_bundle,
    _load_media_audio_16k,
    _read_image_nhwc,
    _to_float_array,
)
from train_omni_pro import AudioBackbone, VisionBackbone

try:
    from train_omni_pro import collect_extra_folders, load_manifest_rows
except ImportError:
    load_manifest_rows = None
    collect_extra_folders = None


def _normalize_label(val: Any) -> int | None:
    if val is None:
        return None
    s = str(val).strip().lower()
    if s in {"1", "fake", "spoof", "synthetic", "tampered", "true"}:
        return 1
    if s in {"0", "real", "bonafide", "authentic", "clean", "false"}:
        return 0
    try:
        return 1 if float(s) > 0.5 else 0
    except ValueError:
        return None


def _resolve_path(raw_path: str, base_dir: Path) -> str | None:
    if not raw_path:
        return None
    p = Path(raw_path)
    if p.exists():
        return str(p.resolve())
    cand = base_dir / raw_path
    if cand.exists():
        return str(cand.resolve())
    return None


def load_rows_from_file(manifest_path: str) -> list[dict[str, Any]]:
    mp = Path(manifest_path)
    base_dir = mp.parent
    rows: list[dict[str, Any]] = []

    if mp.suffix.lower() == ".jsonl":
        with open(mp, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                r = json.loads(line)
                raw_p = r.get("path") or r.get("file_path") or r.get("filepath") or r.get("file") or ""
                rp = _resolve_path(str(raw_p), base_dir)
                mod = str(r.get("modality") or r.get("type") or "").strip().lower()
                lbl = _normalize_label(r.get("label") if "label" in r else r.get("target"))
                if rp and mod and lbl is not None:
                    rows.append({"path": rp, "modality": mod, "label": lbl})
        return rows

    with open(mp, "r", encoding="utf-8", errors="replace") as f:
        reader = csv.DictReader(f)
        for r in reader:
            raw_p = (
                r.get("path")
                or r.get("file_path")
                or r.get("filepath")
                or r.get("file")
                or ""
            )
            rp = _resolve_path(str(raw_p).strip(), base_dir)
            mod = str(r.get("modality") or r.get("type") or "").strip().lower()
            lbl = _normalize_label(r.get("label") if "label" in r else r.get("target"))
            if rp and mod and lbl is not None:
                rows.append({"path": rp, "modality": mod, "label": lbl})
    return rows


def load_default_rows(project_root: Path) -> list[dict[str, Any]]:
    # 1. Try train_omni_pro manifest helpers if available
    if callable(load_manifest_rows):
        try:
            raw_items = list(load_manifest_rows())
            if callable(collect_extra_folders):
                try:
                    raw_items.extend(list(collect_extra_folders()))
                except TypeError:
                    pass
            parsed: list[dict[str, Any]] = []
            for item in raw_items:
                if isinstance(item, dict):
                    rp = _resolve_path(str(item.get("path") or item.get("file_path") or ""), project_root)
                    mod = str(item.get("modality") or "").strip().lower()
                    lbl = _normalize_label(item.get("label"))
                elif isinstance(item, (tuple, list)) and len(item) >= 3:
                    rp = _resolve_path(str(item[0]), project_root)
                    mod = str(item[1]).strip().lower()
                    lbl = _normalize_label(item[2])
                else:
                    continue
                if rp and mod and lbl is not None:
                    parsed.append({"path": rp, "modality": mod, "label": lbl})
            if parsed:
                print(f"[INFO] Loaded {len(parsed)} rows via train_omni_pro manifest helpers.")
                return parsed
        except Exception as e:
            print(f"[WARN] train_omni_pro helper fallback: {e}")

    # 2. Otherwise search for CSV/JSONL manifest files in the project
    candidates = sorted(
        glob.glob(str(project_root / "**" / "*manifest*.csv"), recursive=True)
        + glob.glob(str(project_root / "**" / "*manifest*.jsonl"), recursive=True)
    )
    for c in candidates:
        rows = load_rows_from_file(c)
        if rows:
            print(f"[INFO] Auto-loaded {len(rows)} rows from {c}")
            return rows

    return []


def evaluate_subset(
    rows: list[dict[str, Any]],
    target_modality: str,
    bundle: dict[str, Any],
    dev: torch.device,
    use_cuda: bool,
    use_audio: bool = False,
) -> None:
    aliases = {"av": {"av", "audiovisual"}, "audiovisual": {"av", "audiovisual"}}
    valid_mods = aliases.get(target_modality, {target_modality})
    subset = [r for r in rows if r["modality"] in valid_mods]

    if not subset:
        print(f"[{target_modality.upper()}] 0 matching rows found in manifest.")
        return

    print(f"\n--- Evaluating {target_modality.upper()} (N={len(subset)}) ---")
    img_size = bundle["img_size"]
    max_frames = bundle["max_frames"]

    media_vis: list[np.ndarray | None] = []
    media_aud: list[np.ndarray | None] = []
    y_true: list[int] = []

    for r in subset:
        p = r["path"]
        y_true.append(r["label"])
        if target_modality == "image":
            media_vis.append(_read_image_nhwc(p, target_size=img_size))
            media_aud.append(None)
        elif target_modality == "video":
            frames = _extract_video_frames_nhwc(p, max_frames=max_frames, target_size=img_size)
            media_vis.append(frames if frames.size > 0 else None)
            media_aud.append(_load_media_audio_16k(p) if use_audio else None)
        elif target_modality in {"av", "audiovisual"}:
            frames = _extract_video_frames_nhwc(p, max_frames=max_frames, target_size=img_size)
            media_vis.append(frames if frames.size > 0 else None)
            media_aud.append(_load_media_audio_16k(p))
        else:
            media_vis.append(None)
            media_aud.append(_load_media_audio_16k(p))

    n_samples = len(subset)
    vis_blocks: list[list[np.ndarray]] = [[] for _ in range(n_samples)]
    aud_blocks: list[list[np.ndarray]] = [[] for _ in range(n_samples)]

    if any(v is not None for v in media_vis):
        for vn in bundle["vision_models"]:
            print(f"  Encoding vision backbone: {vn}")
            enc = VisionBackbone(vn, dev=dev, img_size=img_size)
            for i, frames in enumerate(media_vis):
                if frames is not None and frames.ndim == 4 and frames.shape[0] > 0:
                    feat = _to_float_array(enc.encode_temporal(frames, use_cuda=use_cuda)).reshape(-1)
                    if feat.size > 0:
                        vis_blocks[i].append(feat)
            del enc
            if use_cuda:
                torch.cuda.empty_cache()

    if any(a is not None for a in media_aud):
        for an in bundle["audio_models"]:
            print(f"  Encoding audio backbone: {an}")
            enc = AudioBackbone(an, dev=dev)
            for i, wav in enumerate(media_aud):
                if wav is not None and len(wav) > 1600:
                    feat = _to_float_array(enc.encode_temporal(wav, use_cuda=use_cuda)).reshape(-1)
                    if feat.size > 0:
                        aud_blocks[i].append(feat)
            del enc
            if use_cuda:
                torch.cuda.empty_cache()

    in_dim = int(bundle["in_dim"])
    feat_budget = max(0, in_dim - 2)
    head = bundle["head"]
    y_probs: list[float] = []

    for i in range(n_samples):
        vis_feat = np.concatenate(vis_blocks[i], axis=0).astype(np.float32) if vis_blocks[i] else np.zeros((0,), dtype=np.float32)
        aud_feat = np.concatenate(aud_blocks[i], axis=0).astype(np.float32) if aud_blocks[i] else np.zeros((0,), dtype=np.float32)

        has_vis = bool(vis_feat.size > 0)
        has_aud = bool(aud_feat.size > 0)

        full_vec = np.zeros((in_dim,), dtype=np.float32)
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
            prob = float(torch.sigmoid(head(x_tensor)).item())
        y_probs.append(prob)

    y_true_arr = np.array(y_true, dtype=int)
    y_probs_arr = np.array(y_probs, dtype=np.float32)
    thresh = float(bundle["threshold"])
    y_pred_arr = (y_probs_arr >= thresh).astype(int)

    acc = accuracy_score(y_true_arr, y_pred_arr) * 100.0
    macro_f1 = f1_score(y_true_arr, y_pred_arr, average="macro") * 100.0
    roc_auc = roc_auc_score(y_true_arr, y_probs_arr) if len(np.unique(y_true_arr)) > 1 else float("nan")

    print(
        f"[{target_modality.upper()}] N={len(y_true_arr)} | Thresh={thresh:.2f} | "
        f"Acc: {acc:.2f}% | Macro F1: {macro_f1:.2f}% | ROC-AUC: {roc_auc:.4f}"
    )


def main() -> None:
    project_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="Evaluate standalone modality scores.")
    parser.add_argument("--manifest", type=str, default="", help="Path to validation/test CSV/JSONL manifest.")
    parser.add_argument("--ckpt", type=str, default="models/omni_reels_weighted.pt", help="Main checkpoint path.")
    parser.add_argument(
        "--modalities",
        nargs="+",
        default=["image", "video"],
        help="Modalities to evaluate (e.g., image video av audio).",
    )
    parser.add_argument(
        "--video-use-audio",
        action="store_true",
        help="Include audio stream when evaluating video modality.",
    )
    args = parser.parse_args()

    use_cuda = torch.cuda.is_available()
    dev = torch.device("cuda" if use_cuda else "cpu")
    ckpt_path = args.ckpt if os.path.exists(args.ckpt) else str(project_root / args.ckpt)
    bundle = _get_main_bundle(ckpt_path, dev)

    if args.manifest:
        if not os.path.exists(args.manifest):
            print(f"[ERROR] Manifest file not found: {args.manifest}")
            return
        rows = load_rows_from_file(args.manifest)
        print(f"[INFO] Loaded {len(rows)} rows from {args.manifest}")
    else:
        rows = load_default_rows(project_root)

    if not rows:
        print("[ERROR] No manifest rows found. Pass --manifest path\\to\\your_actual_manifest.csv")
        return

    for mod in args.modalities:
        evaluate_subset(
            rows=rows,
            target_modality=mod.lower(),
            bundle=bundle,
            dev=dev,
            use_cuda=use_cuda,
            use_audio=args.video_use_audio,
        )


if __name__ == "__main__":
    main()