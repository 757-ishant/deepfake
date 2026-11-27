import argparse
from pathlib import Path
import os

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from inference import (
    AUDIO_EXTS,
    IMAGE_EXTS,
    VIDEO_EXTS,
    extract_raw_specialist_features,
)

ALL_EXTS = IMAGE_EXTS | AUDIO_EXTS | VIDEO_EXTS

FEATURE_COLS = [
    "dino_prob",
    "face_prob",
    "has_face",
    "flicker_prob",
    "srm_prob",
    "temporal_prob",
    "xlsr_prob",
    "wav2vec_prob",
    "has_audio",
    "spectral_flatness",
    "max_vis_prob",
    "audio_agreement",
]

VISUAL_FEATURE_COLS = [
    "dino_prob",
    "face_prob",
    "has_face",
    "flicker_prob",
    "srm_prob",
    "temporal_prob",
    "max_vis_prob",
]

AUDIO_FEATURE_COLS = [
    "xlsr_prob",
    "wav2vec_prob",
    "spectral_flatness",
    "audio_agreement",
]


def enrich_features(feat_dict: dict) -> dict:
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


def _collect_samples(data_dir: Path) -> list[tuple[Path, int]]:
    samples: list[tuple[Path, int]] = []
    for label, sub in [(0, "real"), (1, "fake")]:
        folder = data_dir / sub
        if not folder.exists():
            continue
        for p in sorted(folder.rglob("*")):
            if p.is_file() and p.suffix.lower() in ALL_EXTS:
                samples.append((p, label))
    return samples


def _fit_cv_calibrator(X: np.ndarray, y: np.ndarray, c_val: float = 0.25):
    unique_classes = np.unique(y)
    if len(y) < 8 or len(unique_classes) < 2:
        return None, None, None

    min_class_count = min(int(np.sum(y == c)) for c in unique_classes)
    n_splits = min(5, min_class_count)
    if n_splits < 2:
        return None, None, None

    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(C=c_val, max_iter=1000, class_weight="balanced")),
    ])
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    oof_probs = cross_val_predict(pipe, X, y, cv=cv, method="predict_proba")[:, 1]
    acc = float(accuracy_score(y, oof_probs >= 0.5))
    auc = float(roc_auc_score(y, oof_probs)) if len(np.unique(y)) > 1 else 0.5
    pipe.fit(X, y)
    return pipe, acc, auc


def main():
    parser = argparse.ArgumentParser(description="Calibrate multi-modality meta-fusion models.")
    parser.add_argument("--data-dir", type=str, default="data/realworld_cal")
    parser.add_argument("--out-path", type=str, default="models/calibrated_meta_fusion.joblib")
    parser.add_argument("--c-val", type=float, default=0.25)
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    samples = _collect_samples(data_dir)
    if not samples:
        print(f"Found only 0 files in '{data_dir}'. Put files inside '{data_dir}/real' and '{data_dir}/fake'.")
        return

    rows_all, y_all, groups = [], [], []
    for idx, (path, label) in enumerate(samples, start=1):
        media_type, _, _, raw_feat = extract_raw_specialist_features(str(path))
        feat_dict = enrich_features(raw_feat)
        rows_all.append([float(feat_dict.get(col, 0.0)) for col in FEATURE_COLS])
        y_all.append(label)
        groups.append(media_type)
        if idx % 10 == 0 or idx == len(samples):
            print(f"Processed {idx}/{len(samples)}")

    X_all = np.asarray(rows_all, dtype=np.float32)
    y_arr = np.asarray(y_all, dtype=np.int64)
    g_arr = np.asarray(groups)

    global_pipe, global_acc, global_auc = _fit_cv_calibrator(X_all, y_arr, c_val=args.c_val)

    av_mask = g_arr == "video_audiovisual"
    av_pipe, av_acc, av_auc = _fit_cv_calibrator(X_all[av_mask], y_arr[av_mask], c_val=args.c_val)

    # Only use subset audiovisual model if it beats global CV ROC-AUC with enough samples
    if av_pipe is not None and int(np.sum(av_mask)) >= 40 and (av_auc or 0.0) > (global_auc or 0.0):
        primary_model = av_pipe
        chosen_av_tag = "Subset Audiovisual"
    else:
        primary_model = global_pipe
        chosen_av_tag = "Global Multi-Modality (Higher ROC-AUC)"

    vis_mask = np.isin(g_arr, ["image", "video_silent"])
    vis_idx = [FEATURE_COLS.index(c) for c in VISUAL_FEATURE_COLS]
    vis_pipe, vis_acc, vis_auc = _fit_cv_calibrator(X_all[vis_mask][:, vis_idx], y_arr[vis_mask], c_val=args.c_val)

    aud_mask = g_arr == "audio"
    aud_idx = [FEATURE_COLS.index(c) for c in AUDIO_FEATURE_COLS]
    aud_pipe, aud_acc, aud_auc = _fit_cv_calibrator(X_all[aud_mask][:, aud_idx], y_arr[aud_mask], c_val=args.c_val)

    if global_acc is not None and global_auc is not None:
        print(f"Overall Cross-Val Accuracy: {global_acc * 100:.2f}% | ROC-AUC: {global_auc:.4f}")
    if av_acc is not None and av_auc is not None:
        print(f"Audiovisual Subset CV:      {av_acc * 100:.2f}% | ROC-AUC: {av_auc:.4f} -> Using {chosen_av_tag}")
    if vis_acc is not None and vis_auc is not None:
        print(f"Visual (Image/Silent) CV:   {vis_acc * 100:.2f}% | ROC-AUC: {vis_auc:.4f}")
    if aud_acc is not None and aud_auc is not None:
        print(f"Audio-Only CV:              {aud_acc * 100:.2f}% | ROC-AUC: {aud_auc:.4f}")

    bundle = {
        "model": primary_model,
        "features": FEATURE_COLS,
        "audiovisual_model": primary_model,
        "audiovisual_features": FEATURE_COLS,
        "visual_model": vis_pipe,
        "visual_features": VISUAL_FEATURE_COLS,
        "audio_model": aud_pipe,
        "audio_features": AUDIO_FEATURE_COLS,
    }

    out_dir = os.path.dirname(args.out_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    joblib.dump(bundle, args.out_path)
    print(f"Saved calibrated meta-fusion bundle to {args.out_path}")


if __name__ == "__main__":
    main()