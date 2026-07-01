"""
Multimodal Cross-Attention + LOOCV — הגישה הטובה ביותר עם dataset קטן.

למה זו הגישה הטובה ביותר:
  ResNet18 קפוא → features איכותיים גם עם 5 חולים, גם עם 500
  CrossAttention → לומד אילו slices רלוונטיים לפי ה-features הטבלאיים
  LOOCV → הגדרה נכונה לנתונים רפואיים קטנים
  כשיגיע דאטה נוסף → אפשר לשחרר את ResNet18 לאימון מלא

אדריכלות:
  Image: ResNet18 (קפוא, ImageNet) → 512d per slice → (n_slices, 512)
  Text:  ANOVA/VaRFS top-5 → query (64d)
  Fusion: cross-attention (Q=text, K/V=image) → context → MLP → P(cancer)

LOOCV:
  בכל fold: test=1 חולה, val=חולה אחרון מהטריין, train=שאר
  אימון: כל series = דוגמה עצמאית
  טסט:  1/rank weighted average על כל series של חולה הטסט

קוד קיים בשימוש:
  pipeline/clean_features.py   → clean_features, cv_filter
  pipeline/compute_icc.py      → compute_icc
  pipeline/select_features.py  → select_anova, select_varfs
  pipeline/metrics.py          → metrics
  pipeline/series_weight.py    → series_weight

Run: .venv\\Scripts\\python.exe train_2\\multimodal_loocv.py
"""

import sys, os, re, warnings, time, copy
sys.path.insert(0, r"C:\Users\ronin\PycharmProjects\PFinalproject")
warnings.filterwarnings("ignore")
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np
import pandas as pd
import nibabel as nib
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler
import torchvision.models as tvm
import torchvision.transforms.functional as TF

from pipeline.clean_features  import clean_features, cv_filter
from pipeline.compute_icc     import compute_icc
from pipeline.select_features import select_anova, select_varfs
from pipeline.metrics         import metrics
from pipeline.series_weight   import series_weight

# ── Paths & constants ─────────────────────────────────────────────────────────

CT_DIR   = r"C:\Users\ronin\PycharmProjects\PFinalproject\Cropped_Data\All_Series_CT"
MASK_DIR = r"C:\Users\ronin\PycharmProjects\PFinalproject\Cropped_Data\All_Series_Masks"
CSV_RAD  = r"C:\Users\ronin\PycharmProjects\PFinalproject\Cropped_Data\all_series_radiomics.csv"

IMG_SIZE     = 224
MIN_LIVER_PX = 200
SLICE_STRIDE = 3
ATTN_DIM     = 64
EPOCHS       = 60
PATIENCE     = 10
LR           = 3e-4
BATCH_SIZE   = 4
DEVICE       = torch.device("cuda" if torch.cuda.is_available() else "cpu")

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

PATIENTS = ["Patient_1", "Patient_2", "Patient_KB", "Patient_GA", "Patient_VT"]

PATIENT_LABEL = {
    "Patient_1": 1, "Patient_2": 1, "Patient_KB": 1,
    "Patient_GA": 0, "Patient_VT": 0,
}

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
# ResNet18 feature extraction — פעם אחת לכל series
# ══════════════════════════════════════════════════════════════════════════════

def hu_to_tensor(sl):
    img = np.clip(sl, -100, 400).astype(np.float32)
    img = (img - (-100)) / 500.0
    t   = TF.resize(torch.from_numpy(img).unsqueeze(0), [IMG_SIZE, IMG_SIZE])
    t   = t.repeat(3, 1, 1)
    for c in range(3):
        t[c] = (t[c] - IMAGENET_MEAN[c]) / IMAGENET_STD[c]
    return t


def extract_resnet_features():
    """
    ResNet18 קפוא (ImageNet) — חילוץ פעם אחת, לא מתאמן מחדש.
    מחזיר: dict  stem -> (n_slices, 512)
    """
    backbone    = tvm.resnet18(weights=tvm.ResNet18_Weights.IMAGENET1K_V1)
    backbone.fc = nn.Identity()
    backbone    = backbone.to(DEVICE).eval()

    series_feats = {}
    for fname in sorted(f for f in os.listdir(CT_DIR) if f.endswith(".nii.gz")):
        stem  = fname.removeprefix("cropped_").removesuffix(".nii.gz")
        match = re.match(r'^(.+)_(s\d+)$', stem)
        if not match or match.group(1) not in PATIENT_META:
            continue
        mask_path = os.path.join(MASK_DIR, f"cropped_{stem}_mask.nii.gz")
        if not os.path.exists(mask_path):
            continue
        ct   = nib.load(os.path.join(CT_DIR, fname)).get_fdata().astype(float)
        mask = nib.load(mask_path).get_fdata().astype(np.uint8)
        tensors = [
            hu_to_tensor(ct[:, :, z].T.astype(np.float32))
            for z in range(0, ct.shape[2], SLICE_STRIDE)
            if int(mask[:, :, z].T.sum()) >= MIN_LIVER_PX
        ]
        if not tensors:
            continue
        with torch.no_grad():
            feats = backbone(torch.stack(tensors).to(DEVICE)).cpu().numpy()
        series_feats[stem] = feats
        print(f"  {stem:<42}  {feats.shape[0]} slices")
    return series_feats


# ══════════════════════════════════════════════════════════════════════════════
# Model — CrossAttention (Q=text, K/V=image sequence)
# ══════════════════════════════════════════════════════════════════════════════

class CrossAttentionFusion(nn.Module):
    """
    Q = CSV radiomics features  ("מה לחפש")
    K/V = רצף slice embeddings  ("מה יש בכל תמונה")
    """
    def __init__(self, n_features=5, img_dim=512, attn_dim=ATTN_DIM):
        super().__init__()
        self.feat_proj = nn.Sequential(
            nn.Linear(n_features, 32), nn.ReLU(),
            nn.Linear(32, attn_dim),
        )
        self.k_proj = nn.Linear(img_dim, attn_dim, bias=False)
        self.v_proj = nn.Linear(img_dim, attn_dim, bias=False)
        self.scale  = attn_dim ** -0.5
        self.head   = nn.Sequential(
            nn.Linear(attn_dim + n_features, 64), nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(64, 32), nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, feat, img_seq, valid_mask=None):
        """
        feat:     (B, n_features)
        img_seq:  (B, n_slices, 512)
        valid_mask: (B, n_slices) bool
        """
        q      = self.feat_proj(feat).unsqueeze(1)              # (B, 1, D)
        k      = self.k_proj(img_seq)                           # (B, S, D)
        v      = self.v_proj(img_seq)
        scores = (q @ k.transpose(-2, -1)) * self.scale         # (B, 1, S)
        if valid_mask is not None:
            scores = scores.masked_fill(~valid_mask.unsqueeze(1), float('-inf'))
        context = (torch.softmax(scores, dim=-1) @ v).squeeze(1)  # (B, D)
        return self.head(torch.cat([context, feat], dim=-1)).squeeze(-1)


# ══════════════════════════════════════════════════════════════════════════════
# Dataset — series-level (כל series = דוגמה אחת)
# ══════════════════════════════════════════════════════════════════════════════

class SeriesDataset(Dataset):
    def __init__(self, series_data, series_feats, max_slices):
        self.items = []
        for s in series_data:
            img = series_feats.get(s["stem"])
            if img is None:
                continue
            n     = img.shape[0]
            valid = np.zeros(max_slices, dtype=bool)
            valid[:min(n, max_slices)] = True
            if n < max_slices:
                img = np.vstack([img, np.zeros((max_slices - n, 512), dtype=np.float32)])
            else:
                img = img[:max_slices]
            self.items.append((
                torch.from_numpy(img.astype(np.float32)),
                torch.from_numpy(s["feat"].astype(np.float32)),
                torch.tensor(s["label"], dtype=torch.float32),
                torch.from_numpy(valid),
            ))

    def __len__(self): return len(self.items)
    def __getitem__(self, i): return self.items[i]


# ══════════════════════════════════════════════════════════════════════════════
# Training
# ══════════════════════════════════════════════════════════════════════════════

def train_fold(train_data, val_data, series_feats, n_features, max_slices):
    y_train = [s["label"] for s in train_data]
    n_pos   = max(sum(y_train), 1)
    n_neg   = max(len(y_train) - n_pos, 1)
    pos_w   = torch.tensor([n_neg / n_pos], dtype=torch.float32).to(DEVICE)

    train_loader = DataLoader(
        SeriesDataset(train_data, series_feats, max_slices),
        batch_size=min(BATCH_SIZE, len(train_data)), shuffle=True)
    val_loader = DataLoader(
        SeriesDataset(val_data, series_feats, max_slices),
        batch_size=min(BATCH_SIZE, len(val_data)), shuffle=False)

    model     = CrossAttentionFusion(n_features=n_features).to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=LR, weight_decay=1e-3)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    loss_fn   = nn.BCEWithLogitsLoss(pos_weight=pos_w)

    best_val   = float('inf')
    best_state = None
    no_improve = 0

    for epoch in range(EPOCHS):
        model.train()
        t_loss = 0.0
        for img_b, feat_b, lbl_b, mask_b in train_loader:
            img_b, feat_b = img_b.to(DEVICE), feat_b.to(DEVICE)
            lbl_b, mask_b = lbl_b.to(DEVICE), mask_b.to(DEVICE)
            optimizer.zero_grad()
            loss = loss_fn(model(feat_b, img_b, mask_b), lbl_b)
            loss.backward()
            optimizer.step()
            t_loss += loss.item()
        scheduler.step()

        model.eval()
        v_loss = 0.0
        with torch.no_grad():
            for img_b, feat_b, lbl_b, mask_b in val_loader:
                v_loss += loss_fn(
                    model(feat_b.to(DEVICE), img_b.to(DEVICE), mask_b.to(DEVICE)),
                    lbl_b.to(DEVICE),
                ).item()

        if v_loss < best_val:
            best_val   = v_loss
            best_state = copy.deepcopy(model.state_dict())
            no_improve = 0
        else:
            no_improve += 1

        if (epoch + 1) % 10 == 0:
            print(f"      epoch {epoch+1:>2}  train={t_loss:.3f}  "
                  f"val={v_loss:.3f}  no_improve={no_improve}")

        if no_improve >= PATIENCE:
            print(f"      Early stop @ epoch {epoch+1}")
            break

    model.load_state_dict(best_state)
    return model


def predict_series_prob(model, s, series_feats, max_slices):
    img = series_feats.get(s["stem"])
    if img is None:
        return 0.5
    n     = img.shape[0]
    valid = np.zeros(max_slices, dtype=bool)
    valid[:min(n, max_slices)] = True
    if n < max_slices:
        img = np.vstack([img, np.zeros((max_slices - n, 512), dtype=np.float32)])
    else:
        img = img[:max_slices]
    model.eval()
    with torch.no_grad():
        logit = model(
            torch.from_numpy(s["feat"]).unsqueeze(0).to(DEVICE),
            torch.from_numpy(img.astype(np.float32)).unsqueeze(0).to(DEVICE),
            torch.from_numpy(valid).unsqueeze(0).to(DEVICE),
        )
    return torch.sigmoid(logit).item()


# ══════════════════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print(f"Device: {DEVICE}")
    t0 = time.time()

    # ── ResNet18 — חילוץ פעם אחת ──────────────────────────────────────────────
    print("\nחילוץ ResNet18 features (פעם אחת, קפוא)...")
    series_feats = extract_resnet_features()
    print(f"  Done: {len(series_feats)} series  ({time.time()-t0:.0f}s)")

    # ── CSV features + בחירה ──────────────────────────────────────────────────
    print("\nטוען CSV features...")
    df3d     = pd.read_csv(CSV_RAD)
    rad_cols = [c for c in df3d.columns if c not in ("series","patient","group","label")]
    y_all    = df3d["label"].values.astype(int)
    X3d, fn  = clean_features(df3d[rad_cols].values.astype(float), list(rad_cols))
    cv_keep  = cv_filter(X3d, fn)
    icc_vals = compute_icc(df3d, fn)

    idx_anova, _       = select_anova(X3d, y_all, fn, cv_keep)
    idx_varfs, _, _, _ = select_varfs(X3d, y_all, fn, icc_vals, cv_keep)
    print(f"  ANOVA top-5: {[fn[i] for i in idx_anova]}")
    print(f"  VaRFS top-5: {[fn[i] for i in idx_varfs]}")

    max_slices = max(series_feats[s].shape[0] for s in series_feats)

    def build_meta(idx_feat):
        sc = StandardScaler().fit_transform(X3d[:, idx_feat]).astype(np.float32)
        feat_lut = {row["series"]: sc[i] for i, row in df3d.iterrows()}
        meta = []
        for stem in series_feats:
            m = re.match(r'^(.+)_(s\d+)$', stem)
            if not m: continue
            pkey = m.group(1)
            if pkey not in PATIENT_META or stem not in feat_lut: continue
            info = PATIENT_META[pkey]
            meta.append({
                "stem":  stem,
                "group": info["group"],
                "label": info["label"],
                "feat":  feat_lut[stem],
            })
        return meta

    def run_loocv(exp_label, idx_feat):
        series_meta = build_meta(idx_feat)
        n_feat      = len(idx_feat)

        print(f"\n{'='*70}")
        print(f"  {exp_label}  —  LOOCV + ResNet18")
        print(f"{'='*70}")

        fold_true, fold_pred, fold_prob = [], [], []

        for test_patient in PATIENTS:
            train_patients = [p for p in PATIENTS if p != test_patient]
            # val = חולה סרטן מהטריין → חולים בריאים נשארים בטריין תמיד
            cancer_in_train = [p for p in train_patients if PATIENT_LABEL[p] == 1]
            val_patient     = cancer_in_train[-1]
            pure_train_pts  = [p for p in train_patients if p != val_patient]

            test_data  = [s for s in series_meta if s["group"] == test_patient]
            val_data   = [s for s in series_meta if s["group"] == val_patient]
            train_data = [s for s in series_meta if s["group"] in pure_train_pts]
            true_label = test_data[0]["label"]

            n_c = sum(1 for s in train_data if s["label"] == 1)
            n_h = sum(1 for s in train_data if s["label"] == 0)
            print(f"\n  Fold test={test_patient}  "
                  f"(train: {n_c} cancer / {n_h} healthy series)")

            model = train_fold(train_data, val_data, series_feats, n_feat, max_slices)

            # 1/rank weighted patient prediction
            test_stems = [s["stem"] for s in test_data]
            probs      = [predict_series_prob(model, s, series_feats, max_slices)
                          for s in test_data]
            weights    = np.array([series_weight(s) for s in test_stems])
            avg_prob   = float(np.average(probs, weights=weights))
            pred       = int(avg_prob >= 0.4)
            status     = "OK" if pred == true_label else ("FP" if pred else "FN")
            true_s     = "Cancer"  if true_label else "Healthy"
            pred_s     = "Cancer"  if pred       else "Healthy"

            series_str = "  ".join(
                f"{s.split('_s')[-1]}={p:.2f}"
                for s, p in zip(test_stems, probs)
            )
            print(f"    True={true_s:<8} Pred={pred_s:<8} "
                  f"avg={avg_prob:.3f}  [{series_str}]  {status}")

            fold_true.append(true_label)
            fold_pred.append(pred)
            fold_prob.append(avg_prob)

        acc, sens, spec, auc, f1 = metrics(fold_true, fold_pred, fold_prob)
        print(f"\n  LOOCV → Acc={acc:.0%}  Sens={sens:.0%}  Spec={spec:.0%}  "
              f"AUC={auc:.3f}  F1={f1:.3f}")
        return acc, sens, spec, auc, f1

    res_anova = run_loocv("ANOVA top-5", idx_anova)
    res_varfs = run_loocv("VaRFS top-5", idx_varfs)

    print(f"\n{'='*70}")
    print("  COMPARISON FINAL — ResNet18 + CrossAttention + LOOCV")
    print(f"{'='*70}")
    print(f"  {'Method':<22} {'Acc':>5} {'Sens':>6} {'Spec':>6} {'AUC':>7} {'F1':>7}")
    print("  " + "-"*55)
    for name, (acc, sens, spec, auc, f1) in [
        ("ANOVA top-5", res_anova),
        ("VaRFS top-5", res_varfs),
    ]:
        print(f"  {name:<22} {acc:>4.0%}  {sens:>5.0%}  {spec:>5.0%}  "
              f"{auc:>6.3f}  {f1:>6.3f}")
    print(f"\n  Total time: {(time.time()-t0)/60:.1f} min")
    print(f"{'='*70}")
