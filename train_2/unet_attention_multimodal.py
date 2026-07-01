"""
Multimodal Cross-Attention: radiomics features + U-Net learned features.
שני סוגי features מה-CSVs הקיימים — ללא טעינת CT גולמי.

Text branch:  ANOVA top-5 מ-all_series_radiomics.csv  (hand-crafted)
Image branch: ANOVA top-5 מ-unet_features.csv          (learned, U-Net autoencoder)

Q = radiomics features  ("מה לחפש")
K/V = U-Net features    ("מה נלמד מהתמונה")

Split: patient-level — כל series של אותו חולה → אותה קבוצה.
  Train: Patient_1, Patient_GA
  Val:   Patient_2
  Test:  Patient_KB, Patient_VT  → ממוצע משוקלל 1/rank לכל חולה

Threshold: 0.4

Run: .venv\\Scripts\\python.exe train_2\\unet_attention_multimodal.py
"""

import sys, os, warnings, time, copy
sys.path.insert(0, r"C:\Users\ronin\PycharmProjects\PFinalproject")
warnings.filterwarnings("ignore")
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler

from pipeline.clean_features  import clean_features, cv_filter
from pipeline.select_features import select_anova
from pipeline.metrics         import metrics
from pipeline.series_weight   import series_weight

# ── Paths & constants ─────────────────────────────────────────────────────────

CSV_RAD  = r"C:\Users\ronin\PycharmProjects\PFinalproject\Cropped_Data\all_series_radiomics.csv"
CSV_UNET = r"C:\Users\ronin\PycharmProjects\PFinalproject\Cropped_Data\unet_features.csv"

ATTN_DIM = 64
EPOCHS   = 60
LR       = 3e-4
DEVICE   = torch.device("cuda" if torch.cuda.is_available() else "cpu")

TRAIN_PATIENTS = ["Patient_1", "Patient_GA"]
VAL_PATIENTS   = ["Patient_2"]
TEST_PATIENTS  = ["Patient_KB", "Patient_VT"]

PATIENT_META = {
    "Patient_1_After":    {"group": "Patient_1",  "label": 1},
    "Patient_1_Before":   {"group": "Patient_1",  "label": 1},
    "Patient_2_After":    {"group": "Patient_2",  "label": 1},
    "Patient_2_Before":   {"group": "Patient_2",  "label": 1},
    "Patient_KB_Cancer":  {"group": "Patient_KB", "label": 1},
    "Patient_KB_Before":  {"group": "Patient_KB", "label": 1},
    "Patient_GA_Healthy": {"group": "Patient_GA", "label": 0},
    "Patient_VT_Healthy": {"group": "Patient_VT", "label": 0},
}


# ══════════════════════════════════════════════════════════════════════════════
# Model
# ══════════════════════════════════════════════════════════════════════════════

class CrossAttentionFusion(nn.Module):
    """
    Q = radiomics features ("מה לחפש")
    K/V = U-Net features — כל feature dimension = token בנפרד
    """
    def __init__(self, n_rad=5, n_unet=5, attn_dim=ATTN_DIM):
        super().__init__()

        # Query מרדיומיקה
        self.rad_proj = nn.Sequential(
            nn.Linear(n_rad, 32), nn.ReLU(),
            nn.Linear(32, attn_dim),
        )

        # K/V מ-U-Net features: כל ממד feature = token
        self.token_proj = nn.Linear(1, attn_dim)
        self.k_proj     = nn.Linear(attn_dim, attn_dim, bias=False)
        self.v_proj     = nn.Linear(attn_dim, attn_dim, bias=False)
        self.scale      = attn_dim ** -0.5

        # Classifier
        self.head = nn.Sequential(
            nn.Linear(attn_dim + n_rad, 64), nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 32), nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, rad, unet_feat):
        """
        rad:       (B, n_rad)
        unet_feat: (B, n_unet)
        """
        # Query מרדיומיקה
        q = self.rad_proj(rad).unsqueeze(1)          # (B, 1, attn_dim)

        # כל ממד U-Net = token נפרד
        tokens = self.token_proj(
            unet_feat.unsqueeze(-1)                  # (B, n_unet, 1)
        )                                             # (B, n_unet, attn_dim)

        k = self.k_proj(tokens)                      # (B, n_unet, attn_dim)
        v = self.v_proj(tokens)

        scores  = (q @ k.transpose(-2, -1)) * self.scale   # (B, 1, n_unet)
        context = (torch.softmax(scores, dim=-1) @ v).squeeze(1)  # (B, attn_dim)

        fused = torch.cat([context, rad], dim=-1)    # (B, attn_dim + n_rad)
        return self.head(fused).squeeze(-1)          # (B,)


# ══════════════════════════════════════════════════════════════════════════════
# Dataset
# ══════════════════════════════════════════════════════════════════════════════

class SeriesDataset(Dataset):
    def __init__(self, data):
        self.items = [
            (
                torch.tensor(s["rad"],  dtype=torch.float32),
                torch.tensor(s["unet"], dtype=torch.float32),
                torch.tensor(s["label"], dtype=torch.float32),
            )
            for s in data
        ]

    def __len__(self): return len(self.items)
    def __getitem__(self, i): return self.items[i]


# ══════════════════════════════════════════════════════════════════════════════
# Training
# ══════════════════════════════════════════════════════════════════════════════

def train_model(train_data, val_data, n_rad, n_unet):
    y_train = [s["label"] for s in train_data]
    n_pos   = max(sum(y_train), 1)
    n_neg   = max(len(y_train) - n_pos, 1)
    pos_w   = torch.tensor([n_neg / n_pos], dtype=torch.float32).to(DEVICE)

    train_loader = DataLoader(
        SeriesDataset(train_data), batch_size=min(4, len(train_data)), shuffle=True)
    val_loader   = DataLoader(
        SeriesDataset(val_data),   batch_size=min(4, len(val_data)),   shuffle=False)

    model     = CrossAttentionFusion(n_rad=n_rad, n_unet=n_unet).to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=LR, weight_decay=1e-3)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    loss_fn   = nn.BCEWithLogitsLoss(pos_weight=pos_w)

    best_val   = float('inf')
    best_state = None

    for epoch in range(EPOCHS):
        model.train()
        t_loss = 0.0
        for rad_b, unet_b, lbl_b in train_loader:
            rad_b, unet_b, lbl_b = rad_b.to(DEVICE), unet_b.to(DEVICE), lbl_b.to(DEVICE)
            optimizer.zero_grad()
            loss = loss_fn(model(rad_b, unet_b), lbl_b)
            loss.backward()
            optimizer.step()
            t_loss += loss.item()
        scheduler.step()

        model.eval()
        v_loss = 0.0
        with torch.no_grad():
            for rad_b, unet_b, lbl_b in val_loader:
                v_loss += loss_fn(
                    model(rad_b.to(DEVICE), unet_b.to(DEVICE)), lbl_b.to(DEVICE)
                ).item()

        if v_loss < best_val:
            best_val   = v_loss
            best_state = copy.deepcopy(model.state_dict())

        if (epoch + 1) % 10 == 0:
            print(f"    epoch {epoch+1:>2}/{EPOCHS}  "
                  f"train={t_loss:.3f}  val={v_loss:.3f}")

    model.load_state_dict(best_state)
    print(f"  Best val loss: {best_val:.4f}")
    return model


def predict(model, data):
    model.eval()
    probs = []
    with torch.no_grad():
        for s in data:
            rad  = torch.tensor(s["rad"],  dtype=torch.float32).unsqueeze(0).to(DEVICE)
            unet = torch.tensor(s["unet"], dtype=torch.float32).unsqueeze(0).to(DEVICE)
            probs.append(torch.sigmoid(model(rad, unet)).item())
    return probs


def evaluate_series(model, data, name):
    probs  = predict(model, data)
    labels = [s["label"] for s in data]
    preds  = [int(p >= 0.4) for p in probs]
    acc, sens, spec, auc, f1 = metrics(labels, preds, probs)
    print(f"  {name:<5}: Acc={acc:.0%}  Sens={sens:.0%}  "
          f"Spec={spec:.0%}  AUC={auc:.3f}  F1={f1:.3f}  ({len(data)} series)")


# ══════════════════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print(f"Device: {DEVICE}")
    t0 = time.time()

    # ── טעינת רדיומיקה + ANOVA top-5 ─────────────────────────────────────────
    print("\nטוען radiomics → ANOVA top-5...")
    df_rad   = pd.read_csv(CSV_RAD)
    rad_cols = [c for c in df_rad.columns if c not in ("series","patient","group","label")]
    X_rad, fn_rad = clean_features(df_rad[rad_cols].values.astype(float), list(rad_cols))
    cv_rad        = cv_filter(X_rad, fn_rad)
    idx_rad, _    = select_anova(X_rad, df_rad["label"].values.astype(int), fn_rad, cv_rad)
    print(f"  ANOVA top-5 radiomics: {[fn_rad[i] for i in idx_rad]}")
    X_rad_sc   = StandardScaler().fit_transform(X_rad[:, idx_rad]).astype(np.float32)
    rad_lookup = {row["series"]: X_rad_sc[i] for i, row in df_rad.iterrows()}

    # ── טעינת U-Net features + ANOVA top-5 ───────────────────────────────────
    print("טוען U-Net features → ANOVA top-5...")
    df_unet   = pd.read_csv(CSV_UNET)
    unet_cols = [c for c in df_unet.columns if c not in ("series","patient","group","label")]
    X_unet, fn_unet = clean_features(df_unet[unet_cols].values.astype(float), list(unet_cols))
    cv_unet         = cv_filter(X_unet, fn_unet)
    idx_unet, _     = select_anova(X_unet, df_unet["label"].values.astype(int), fn_unet, cv_unet)
    print(f"  ANOVA top-5 U-Net:     {[fn_unet[i] for i in idx_unet]}")
    X_unet_sc   = StandardScaler().fit_transform(X_unet[:, idx_unet]).astype(np.float32)
    unet_lookup = {row["series"]: X_unet_sc[i] for i, row in df_unet.iterrows()}

    # ── בנייה של series_meta (intersection) ───────────────────────────────────
    series_meta = []
    for stem, info in [
        (row["series"], PATIENT_META.get(
            next((k for k in PATIENT_META if row["series"].startswith(k)), None)
        ))
        for _, row in df_rad.iterrows()
    ]:
        if info is None: continue
        if stem not in unet_lookup: continue
        series_meta.append({
            "stem":  stem,
            "group": info["group"],
            "label": info["label"],
            "rad":   rad_lookup[stem],
            "unet":  unet_lookup[stem],
        })

    print(f"\n{len(series_meta)} series (intersection radiomics ∩ U-Net)")

    # ── Patient-level split ────────────────────────────────────────────────────
    def get_split(patient_list):
        return [s for s in series_meta if s["group"] in patient_list]

    train_data = get_split(TRAIN_PATIENTS)
    val_data   = get_split(VAL_PATIENTS)
    test_data  = get_split(TEST_PATIENTS)

    print(f"\nחלוקה לפי חולים:")
    print(f"  Train: {TRAIN_PATIENTS}  → {len(train_data)} series")
    print(f"  Val:   {VAL_PATIENTS}    → {len(val_data)} series")
    print(f"  Test:  {TEST_PATIENTS}   → {len(test_data)} series")

    # ── Train ──────────────────────────────────────────────────────────────────
    n_rad  = len(idx_rad)
    n_unet = len(idx_unet)

    print("\n" + "="*70)
    print("  Multimodal CrossAttention — Radiomics + U-Net Features")
    print("="*70)
    print(f"\n  Training for {EPOCHS} epochs...")

    model = train_model(train_data, val_data, n_rad=n_rad, n_unet=n_unet)

    # ── Series-level הערכה (train/val) ────────────────────────────────────────
    print()
    evaluate_series(model, train_data, "Train")
    evaluate_series(model, val_data,   "Val")

    # ── Patient-level הערכה בטסט (1/rank weighting) ───────────────────────────
    print(f"\n  Test — 1/rank weighted average per patient  (סף=0.4)")
    print("  " + "-"*60)
    pat_true, pat_pred, pat_prob = [], [], []

    for patient in TEST_PATIENTS:
        pat_series = [s for s in test_data if s["group"] == patient]
        true_lbl   = pat_series[0]["label"]

        probs_p  = predict(model, pat_series)
        stems_p  = [s["stem"] for s in pat_series]
        weights  = np.array([series_weight(s) for s in stems_p])
        avg_prob = float(np.average(probs_p, weights=weights))
        pred     = int(avg_prob >= 0.4)
        status   = "OK" if pred == true_lbl else ("FP" if pred else "FN")
        true_s   = "Cancer"  if true_lbl else "Healthy"
        pred_s   = "Cancer"  if pred     else "Healthy"

        series_str = "  ".join(
            f"{s.split('_s')[-1]}={p:.2f}"
            for s, p in zip(stems_p, probs_p)
        )
        print(f"  {patient:<15}  True={true_s:<8} Pred={pred_s:<8} "
              f"avg={avg_prob:.3f}  [{series_str}]  {status}")

        pat_true.append(true_lbl)
        pat_pred.append(pred)
        pat_prob.append(avg_prob)

    acc, sens, spec, auc, f1 = metrics(pat_true, pat_pred, pat_prob)

    print(f"\n{'='*70}")
    print("  FINAL TEST RESULTS — רמת חולה")
    print(f"{'='*70}")
    print(f"  Acc={acc:.0%}  Sens={sens:.0%}  Spec={spec:.0%}  "
          f"AUC={auc:.3f}  F1={f1:.3f}  (threshold=0.4)")
    print(f"\n  Total time: {(time.time()-t0)/60:.1f} min")
    print(f"{'='*70}")
