import argparse
import random
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.linear_model import LogisticRegression

VISUAL_FEAT_PATH = Path("data/embeddings/visual_features.pt")
AUDIO_FEAT_PATH = Path("data/embeddings/audio_features.pt")
FUSION_SAVE_PATH = Path("models/fusion_mlp.pt")
SEED = 42


def seed_everything(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def compute_metrics(y_true, y_probs, threshold: float = 0.5) -> dict:
    y_preds = [1 if p >= threshold else 0 for p in y_probs]
    return {
        "Accuracy (%)": round(accuracy_score(y_true, y_preds) * 100, 2),
        "Precision": round(precision_score(y_true, y_preds, zero_division=0), 4),
        "Recall": round(recall_score(y_true, y_preds, zero_division=0), 4),
        "F1-Score": round(f1_score(y_true, y_preds, zero_division=0), 4),
        "ROC-AUC": round(roc_auc_score(y_true, y_probs), 4),
    }


class FeatureLevelFusionMLP(nn.Module):
    """
    Concatenates L2-normalized Visual [1280] + Audio [768] embeddings -> [2048]
    and projects through a regularized MLP for multimodal interaction learning.
    """
    def __init__(self, visual_dim: int = 1280, audio_dim: int = 768, dropout: float = 0.35):
        super().__init__()
        in_dim = visual_dim + audio_dim
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Dropout(dropout),
            nn.Linear(in_dim, 512),
            nn.GELU(),
            nn.LayerNorm(512),
            nn.Dropout(dropout),
            nn.Linear(512, 128),
            nn.GELU(),
            nn.Linear(128, 1),
        )

    def forward(self, v_emb: torch.Tensor, a_emb: torch.Tensor) -> torch.Tensor:
        v_norm = nn.functional.normalize(v_emb, p=2, dim=-1)
        a_norm = nn.functional.normalize(a_emb, p=2, dim=-1)
        fused = torch.cat([v_norm, a_norm], dim=-1)
        return self.net(fused).squeeze(-1)


def create_mock_audio_features(vis_feats: dict) -> dict:
    """Generates synthetic [768] audio features ONLY for pipeline dry-run testing."""
    rng = np.random.default_rng(SEED)
    mock = {}
    for sid, item in vis_feats.items():
        lbl = item["label"]
        signal = 0.4 if lbl == 1 else -0.4
        emb = torch.tensor(rng.normal(loc=signal, scale=1.0, size=(768,)), dtype=torch.float32)
        logit = float(rng.normal(loc=1.5 if lbl == 1 else -1.5, scale=0.8))
        prob = float(1.0 / (1.0 + np.exp(-logit)))
        mock[sid] = {
            "embedding": emb,
            "logit": logit,
            "prob": prob,
            "label": lbl,
            "split": item["split"],
        }
    return mock


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mock_audio", action="store_true", help="Dry-run test before audio_features.pt arrives")
    args = parser.parse_args()

    seed_everything(SEED)
    FUSION_SAVE_PATH.parent.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if not VISUAL_FEAT_PATH.exists():
        raise FileNotFoundError(f"Missing {VISUAL_FEAT_PATH}. Run 02_train_visual.py first.")

    vis_feats = torch.load(VISUAL_FEAT_PATH, map_location="cpu")

    if args.mock_audio:
        print("[DRY RUN] Using synthetic mock audio features to verify fusion pipeline...")
        aud_feats = create_mock_audio_features(vis_feats)
    else:
        if not AUDIO_FEAT_PATH.exists():
            raise FileNotFoundError(
                f"Missing {AUDIO_FEAT_PATH}. Wait for your teammate's audio_features.pt "
                f"or test the pipeline now with: python src/04_train_fusion.py --mock_audio"
            )
        aud_feats = torch.load(AUDIO_FEAT_PATH, map_location="cpu")

    # Align strictly on common sample_ids
    common_ids = sorted(set(vis_feats.keys()) & set(aud_feats.keys()))
    print(f"Aligned {len(common_ids)} multimodal samples across Visual & Audio branches.")

    splits_data = {s: {"v_emb": [], "a_emb": [], "v_logit": [], "a_logit": [], "v_prob": [], "a_prob": [], "y": []}
                   for s in ["train", "val", "test"]}

    for sid in common_ids:
        v = vis_feats[sid]
        a = aud_feats[sid]
        assert v["split"] == a["split"], f"Split mismatch on {sid}: {v['split']} vs {a['split']}"
        assert v["label"] == a["label"], f"Label mismatch on {sid}: {v['label']} vs {a['label']}"

        sp = v["split"]
        splits_data[sp]["v_emb"].append(v["embedding"])
        splits_data[sp]["a_emb"].append(a["embedding"])
        splits_data[sp]["v_logit"].append(v["logit"])
        splits_data[sp]["a_logit"].append(a["logit"])
        splits_data[sp]["v_prob"].append(v["prob"])
        splits_data[sp]["a_prob"].append(a["prob"])
        splits_data[sp]["y"].append(v["label"])

    for sp in splits_data:
        splits_data[sp]["v_emb"] = torch.stack(splits_data[sp]["v_emb"])
        splits_data[sp]["a_emb"] = torch.stack(splits_data[sp]["a_emb"])
        splits_data[sp]["y_tensor"] = torch.tensor(splits_data[sp]["y"], dtype=torch.float32)

    # 1. Late Fusion (Weighted Logit Blending tuned on Val + Logistic Meta-Classifier)
    X_val_logits = np.column_stack([splits_data["val"]["v_logit"], splits_data["val"]["a_logit"]])
    y_val = np.array(splits_data["val"]["y"])
    X_test_logits = np.column_stack([splits_data["test"]["v_logit"], splits_data["test"]["a_logit"]])
    y_test = np.array(splits_data["test"]["y"])

    meta_clf = LogisticRegression(random_state=SEED)
    meta_clf.fit(X_val_logits, y_val)
    late_fusion_test_probs = meta_clf.predict_proba(X_test_logits)[:, 1].tolist()

    # 2. Feature-Level MLP Fusion (Trained on Train embeddings, selected on Val AUC)
    train_ds = TensorDataset(
        splits_data["train"]["v_emb"], splits_data["train"]["a_emb"], splits_data["train"]["y_tensor"]
    )
    train_loader = DataLoader(train_ds, batch_size=64, shuffle=True)

    visual_dim = splits_data["train"]["v_emb"].shape[1]
    audio_dim = splits_data["train"]["a_emb"].shape[1]
    mlp_model = FeatureLevelFusionMLP(visual_dim=visual_dim, audio_dim=audio_dim).to(device)

    optimizer = torch.optim.AdamW(mlp_model.parameters(), lr=5e-4, weight_decay=1e-3)
    criterion = nn.BCEWithLogitsLoss()

    best_val_auc = 0.0
    best_state = None

    for epoch in range(1, 26):
        mlp_model.train()
        for vb, ab, yb in train_loader:
            vb, ab, yb = vb.to(device), ab.to(device), yb.to(device)
            optimizer.zero_grad()
            logits = mlp_model(vb, ab)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()

        mlp_model.eval()
        with torch.no_grad():
            val_logits = mlp_model(
                splits_data["val"]["v_emb"].to(device),
                splits_data["val"]["a_emb"].to(device),
            )
            val_probs = torch.sigmoid(val_logits).cpu().numpy()
            val_auc = roc_auc_score(y_val, val_probs)
            if val_auc >= best_val_auc:
                best_val_auc = val_auc
                best_state = {k: v.cpu() for k, v in mlp_model.state_dict().items()}

    mlp_model.load_state_dict(best_state)
    mlp_model.eval()
    with torch.no_grad():
        test_logits = mlp_model(
            splits_data["test"]["v_emb"].to(device),
            splits_data["test"]["a_emb"].to(device),
        )
        mlp_fusion_test_probs = torch.sigmoid(test_logits).cpu().numpy().tolist()

    # Save fusion checkpoint (both Feature-Level MLP + Late Fusion meta-weights)
    torch.save(
        {
            "mlp_state_dict": best_state,
            "visual_dim": visual_dim,
            "audio_dim": audio_dim,
            "late_fusion_coef": meta_clf.coef_.tolist(),
            "late_fusion_intercept": meta_clf.intercept_.tolist(),
            "best_val_auc": best_val_auc,
        },
        FUSION_SAVE_PATH,
    )

    # Print Comparison Table for Research Report
    results = {
        "Unimodal Visual (EfficientNet-B0)": compute_metrics(y_test, splits_data["test"]["v_prob"]),
        "Unimodal Audio (Wav2Vec2)": compute_metrics(y_test, splits_data["test"]["a_prob"]),
        "Late Fusion (Logit Meta-Learner)": compute_metrics(y_test, late_fusion_test_probs),
        "Feature-Level Fusion (MLP)": compute_metrics(y_test, mlp_fusion_test_probs),
    }

    report_df = pd.DataFrame(results).T
    print("\n================ MULTIMODAL TEST COMPARISON ================")
    print(report_df.to_string())
    print("============================================================")
    print(f"Saved trained fusion checkpoint to {FUSION_SAVE_PATH}")


if __name__ == "__main__":
    main()