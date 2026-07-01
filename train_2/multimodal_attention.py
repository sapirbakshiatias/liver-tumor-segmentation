"""
Multimodal Cross-Attention model: 2D CT slices + 3D radiomics features.

Architecture:
  Image branch:
    ResNet18 (frozen) extracts 512-d embedding per axial slice
    All slices of a series → sequence of shape (n_slices, 512)

  Feature branch:
    5 VaRFS features (from 3D radiomics) → Linear(5→64) → query vector

  Cross-Attention fusion:
    Query (Q):  64-d from 3D features   "what am I looking for?"
    Key   (K):  from image slices        "what does each slice contain?"
    Value (V):  from image slices        "what information to extract?"
    Attention weights: softmax(Q·K^T / sqrt(64)) → which slices matter most
    Context vector: weighted sum of V    → (64,) fused representation

  Classifier:
    concat(context, raw_features) → MLP(69 → 64 → 32 → 1) → P(Cancer)

Training protocol (same as train_2):
  - Feature selection: VaRFS top-5 on all data, before any split
  - LOOCV: one patient = test, other 4 = train
  - Train set: each series = independent sample (volume as patient)
  - Patient prediction: 1/rank weighted average of series predictions

Why cross-attention?
  The 3D features capture WHAT is wrong with the liver (high dissimilarity, low p10).
  The attention mechanism uses this knowledge to find WHICH SLICES show it best.
  A slice with high local contrast near the center of the liver gets more weight
  when the 3D features indicate high sagittal_glcm_dissimilarity.

Run: .venv\Scripts\python.exe train_2\multimodal_attention.py
"""

import sys, os, re, warnings, time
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
import torchvision.models as tvm
import torchvision.transforms.functional as TF

from pipeline.clean_features  import clean_features, cv_filter
from pipeline.compute_icc     import compute_icc
from pipeline.select_features import select_varfs
from pipeline.metrics         import metrics
from pipeline.series_weight   import series_weight

# ── Paths & constants ─────────────────────────────────────────────────────────

CT_DIR   = r"C:\Users\ronin\PycharmProjects\PFinalproject\Cropped_Data\All_Series_CT"
MASK_DIR = r"C:\Users\ronin\PycharmProjects\PFinalproject\Cropped_Data\All_Series_Masks"
CSV_3D   = r"C:\Users\ronin\PycharmProjects\PFinalproject\Cropped_Data\all_series_radiomics.csv"

IMG_SIZE     = 224
MIN_LIVER_PX = 200
SLICE_STRIDE = 3
ATTN_DIM     = 64
EPOCHS       = 30
LR           = 3e-4
DEVICE       = torch.device("cuda" if torch.cuda.is_available() else "cpu")
PATIENTS     = ["Patient_1", "Patient_2", "Patient_KB", "Patient_GA", "Patient_VT"]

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

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]


# ══════════════════════════════════════════════════════════════════════════════
# Step 1: Extract ResNet18 features once (run on all series, frozen backbone)
# ══════════════════════════════════════════════════════════════════════════════

def hu_to_tensor(slice_2d):
    """Normalize HU slice to ImageNet-ready tensor."""
    img = np.clip(slice_2d, -100, 400)
    img = (img - (-100)) / 500.0                   # [0, 1]
    img = torch.from_numpy(img.astype(np.float32))
    img = TF.resize(img.unsqueeze(0), [IMG_SIZE, IMG_SIZE])
    img = img.repeat(3, 1, 1)                        # grayscale → RGB
    for c in range(3):
        img[c] = (img[c] - IMAGENET_MEAN[c]) / IMAGENET_STD[c]
    return img


def extract_resnet_features_all():
    """
    For every series: load CT, extract per-slice ResNet18 features.
    Returns: dict  series_stem -> (n_slices, 512) float32 array
    """
    backbone = tvm.resnet18(weights=tvm.ResNet18_Weights.IMAGENET1K_V1)
    backbone.fc = nn.Identity()
    backbone = backbone.to(DEVICE).eval()

    series_feats = {}

    ct_files = sorted(f for f in os.listdir(CT_DIR) if f.endswith(".nii.gz"))
    for ct_fname in ct_files:
        stem = ct_fname.removeprefix("cropped_").removesuffix(".nii.gz")
        m = re.match(r'^(.+)_(s\d+)$', stem)
        if not m or m.group(1) not in PATIENT_META:
            continue
        mask_path = os.path.join(MASK_DIR, f"cropped_{stem}_mask.nii.gz")
        if not os.path.exists(mask_path):
            continue

        ct   = nib.load(os.path.join(CT_DIR, ct_fname)).get_fdata().astype(float)
        mask = nib.load(mask_path).get_fdata().astype(np.uint8)
        n_z  = ct.shape[2]

        slice_tensors = []
        for z in range(0, n_z, SLICE_STRIDE):
            sl  = ct[:, :, z].T.astype(np.float32)
            msk = mask[:, :, z].T
            if int(msk.sum()) < MIN_LIVER_PX:
                continue
            slice_tensors.append(hu_to_tensor(sl))

        if not slice_tensors:
            continue

        batch = torch.stack(slice_tensors).to(DEVICE)  # (N, 3, 224, 224)
        with torch.no_grad():
            feats = backbone(batch).cpu().numpy()       # (N, 512)
        series_feats[stem] = feats
        print(f"  {stem:<42}  {feats.shape[0]} slices  →  {feats.shape}")

    return series_feats


# ══════════════════════════════════════════════════════════════════════════════
# Step 2: Cross-Attention Multimodal Model
# ══════════════════════════════════════════════════════════════════════════════

class CrossAttentionFusion(nn.Module):
    """
    Query = 3D radiomics features (what to look for)
    Key/Value = 2D image slice features (where to look)

    The model learns: given these 3D texture features,
    which slices carry the most diagnostic information?
    """
    def __init__(self, n_features=5, img_dim=512, attn_dim=ATTN_DIM):
        super().__init__()

        # Feature branch: project 3D features to query space
        self.feat_proj = nn.Sequential(
            nn.Linear(n_features, 32),
            nn.ReLU(),
            nn.Linear(32, attn_dim),
        )

        # Image branch: project each slice embedding to key/value space
        self.k_proj = nn.Linear(img_dim, attn_dim, bias=False)
        self.v_proj = nn.Linear(img_dim, attn_dim, bias=False)

        self.scale = attn_dim ** -0.5

        # Classifier: context vector + original features -> cancer probability
        self.head = nn.Sequential(
            nn.Linear(attn_dim + n_features, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, feat, img_seq):
        """
        feat:    (B, n_features)       3D radiomics features
        img_seq: (B, n_slices, 512)    ResNet18 slice embeddings
        """
        # Query from 3D features
        q = self.feat_proj(feat).unsqueeze(1)        # (B, 1, attn_dim)

        # Keys and values from image slices
        k = self.k_proj(img_seq)                      # (B, n_slices, attn_dim)
        v = self.v_proj(img_seq)                      # (B, n_slices, attn_dim)

        # Scaled dot-product attention
        attn_scores  = (q @ k.transpose(-2, -1)) * self.scale   # (B, 1, n_slices)
        attn_weights = torch.softmax(attn_scores, dim=-1)        # (B, 1, n_slices)
        context      = (attn_weights @ v).squeeze(1)             # (B, attn_dim)

        # Classify using both context and raw features
        fused = torch.cat([context, feat], dim=-1)               # (B, attn_dim + n_features)
        return self.head(fused).squeeze(-1)                       # (B,)

    def get_attention_weights(self, feat, img_seq):
        """Return per-slice attention weights for interpretability."""
        with torch.no_grad():
            q = self.feat_proj(feat).unsqueeze(1)
            k = self.k_proj(img_seq)
            attn = torch.softmax((q @ k.transpose(-2,-1)) * self.scale, dim=-1)
        return attn.squeeze(1)  # (B, n_slices)


# ══════════════════════════════════════════════════════════════════════════════
# Step 3: Dataset
# ══════════════════════════════════════════════════════════════════════════════

class SeriesDataset(Dataset):
    """One item = one series = (image_features, radiomics_features, label)."""
    def __init__(self, series_list, series_feats, rad_feats, labels, max_slices=None):
        self.data = []
        slice_counts = [series_feats[s].shape[0] for s in series_list if s in series_feats]
        self.max_slices = max_slices or (max(slice_counts) if slice_counts else 50)

        for stem, rad, lbl in zip(series_list, rad_feats, labels):
            if stem not in series_feats:
                continue
            img = series_feats[stem]  # (n_slices, 512)

            # Pad or truncate to fixed length for batching
            n = img.shape[0]
            if n < self.max_slices:
                pad = np.zeros((self.max_slices - n, 512), dtype=np.float32)
                img = np.vstack([img, pad])
            else:
                img = img[:self.max_slices]

            self.data.append((
                torch.from_numpy(img.astype(np.float32)),   # (max_slices, 512)
                torch.from_numpy(rad.astype(np.float32)),   # (n_features,)
                torch.tensor(lbl, dtype=torch.float32),
            ))

    def __len__(self): return len(self.data)
    def __getitem__(self, i): return self.data[i]


# ══════════════════════════════════════════════════════════════════════════════
# Step 4: LOOCV training loop
# ══════════════════════════════════════════════════════════════════════════════

def train_one_fold(train_img, train_rad, train_lbl,
                   test_img,  test_rad,  n_features, max_slices):
    """Train cross-attention model and return test probabilities."""
    # Class weight for imbalance
    n_pos = sum(train_lbl)
    n_neg = len(train_lbl) - n_pos
    pos_weight = torch.tensor([n_neg / max(n_pos, 1)], dtype=torch.float32).to(DEVICE)

    dataset    = SeriesDataset(list(range(len(train_lbl))),
                               {i: train_img[i] for i in range(len(train_lbl))},
                               train_rad, train_lbl,
                               max_slices=max_slices)

    # Handle tiny datasets
    bs = min(4, len(dataset))
    loader = DataLoader(dataset, batch_size=bs, shuffle=True)

    model     = CrossAttentionFusion(n_features=n_features).to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)
    loss_fn   = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    model.train()
    for epoch in range(EPOCHS):
        for img_b, rad_b, lbl_b in loader:
            img_b, rad_b, lbl_b = img_b.to(DEVICE), rad_b.to(DEVICE), lbl_b.to(DEVICE)
            optimizer.zero_grad()
            logit = model(rad_b, img_b)
            loss  = loss_fn(logit, lbl_b)
            loss.backward()
            optimizer.step()

    # Predict on test series (one per series, then aggregate)
    model.eval()
    probs = []
    with torch.no_grad():
        for img_arr, rad_arr in zip(test_img, test_rad):
            # Pad/truncate
            n = img_arr.shape[0]
            if n < max_slices:
                pad = np.zeros((max_slices - n, 512), dtype=np.float32)
                img_arr = np.vstack([img_arr, pad])
            else:
                img_arr = img_arr[:max_slices]

            img_t = torch.from_numpy(img_arr).unsqueeze(0).to(DEVICE)  # (1, max_slices, 512)
            rad_t = torch.from_numpy(rad_arr).unsqueeze(0).to(DEVICE)  # (1, n_features)
            logit = model(rad_t, img_t)
            prob  = torch.sigmoid(logit).item()
            probs.append(prob)

    return probs, model


# ══════════════════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print(f"Device: {DEVICE}")
    t0 = time.time()

    # ── Load & extract image features ─────────────────────────────────────────
    print("\nExtracting ResNet18 features from all series (run once)...")
    series_feats = extract_resnet_features_all()
    print(f"  Done: {len(series_feats)} series  ({time.time()-t0:.0f}s)")

    # ── Load 3D radiomics features + select VaRFS top-5 ──────────────────────
    print("\nLoading 3D radiomics and selecting VaRFS top-5 features...")
    df3d = pd.read_csv(CSV_3D)
    rad_cols = [c for c in df3d.columns if c not in ("series","patient","group","label")]
    y_all3d  = df3d["label"].values.astype(int)
    X3d_raw  = df3d[rad_cols].values.astype(float)
    X3d, fn3d    = clean_features(X3d_raw, list(rad_cols))
    cv_keep      = cv_filter(X3d, fn3d)
    icc_vals     = compute_icc(df3d, fn3d)
    idx_v, f_sc, _, _ = select_varfs(X3d, y_all3d, fn3d, icc_vals, cv_keep)
    print(f"  VaRFS top-5: {[fn3d[i] for i in idx_v]}")

    # Build per-series lookup
    rad_lookup = {}  # stem -> 5-d array
    sc_3d = __import__('sklearn.preprocessing', fromlist=['StandardScaler']).StandardScaler()
    X3d_5 = sc_3d.fit_transform(X3d[:, idx_v])
    for i, row in df3d.iterrows():
        stem = row["series"]
        rad_lookup[stem] = X3d_5[i].astype(np.float32)

    # ── Build per-series metadata ──────────────────────────────────────────────
    series_meta = []
    for stem, feats in series_feats.items():
        m = re.match(r'^(.+)_(s\d+)$', stem)
        if not m: continue
        pkey = m.group(1)
        if pkey not in PATIENT_META: continue
        if stem not in rad_lookup: continue
        meta = PATIENT_META[pkey]
        series_meta.append({
            "stem":  stem,
            "group": meta["group"],
            "label": meta["label"],
            "img":   feats,
            "rad":   rad_lookup[stem],
        })

    groups_all = [s["group"] for s in series_meta]
    stems_all  = [s["stem"]  for s in series_meta]
    print(f"\n{len(series_meta)} series ready for LOOCV")

    # ── Compute max_slices across all series ──────────────────────────────────
    max_slices = max(s["img"].shape[0] for s in series_meta)
    print(f"Max slices per series: {max_slices}")

    # ── LOOCV ─────────────────────────────────────────────────────────────────
    print("\n" + "="*70)
    print("  Multimodal Cross-Attention LOOCV (series-as-patients)")
    print("="*70)

    fold_true, fold_pred, fold_prob = [], [], []
    per_patient = {}

    for patient in PATIENTS:
        print(f"\n  Fold: test={patient}")
        test_mask  = [g == patient for g in groups_all]
        train_mask = [not m for m in test_mask]

        train_data = [s for s, m in zip(series_meta, train_mask) if m]
        test_data  = [s for s, m in zip(series_meta, test_mask)  if m]
        true_label = test_data[0]["label"]

        train_img = [s["img"] for s in train_data]
        train_rad = np.array([s["rad"] for s in train_data])
        train_lbl = [s["label"] for s in train_data]
        test_img  = [s["img"] for s in test_data]
        test_rad  = np.array([s["rad"] for s in test_data])
        test_stems = [s["stem"] for s in test_data]

        n_cancer  = sum(train_lbl)
        n_healthy = len(train_lbl) - n_cancer
        print(f"    Train: {len(train_lbl)} series  "
              f"(cancer={n_cancer}, healthy={n_healthy})")

        probs, model = train_one_fold(
            train_img, train_rad, train_lbl,
            test_img, test_rad,
            n_features=5, max_slices=max_slices)

        # 1/rank weighted patient prediction
        weights   = np.array([series_weight(s) for s in test_stems])
        avg_prob  = float(np.average(probs, weights=weights))
        pred      = int(avg_prob >= 0.5)
        status    = "OK" if pred == true_label else \
                    ("FP" if pred==1 and true_label==0 else "FN")

        print(f"    Series probs: " +
              "  ".join(f"{s.split('_s')[-1]}={p:.2f}" for s, p in zip(test_stems, probs)))
        print(f"    Weighted avg: {avg_prob:.3f}  →  {status}")

        fold_true.append(true_label)
        fold_pred.append(pred)
        fold_prob.append(avg_prob)
        per_patient[patient] = (true_label, pred, avg_prob)

    # ── Results ────────────────────────────────────────────────────────────────
    acc, sens, spec, auc, f1 = metrics(fold_true, fold_pred, fold_prob)

    print(f"\n{'='*70}")
    print("  RESULTS — Multimodal Cross-Attention")
    print(f"{'='*70}")
    print(f"  Acc={acc:.0%}  Sens={sens:.0%}  Spec={spec:.0%}  "
          f"AUC={auc:.3f}  F1={f1:.3f}")
    print()
    print(f"  {'Patient':<15} {'True':<10} {'Pred':<10} {'P(Cancer)':>10}  Status")
    print("  " + "-"*55)
    for p in PATIENTS:
        tl, pl, prob = per_patient[p]
        true_s = "Cancer"  if tl==1 else "Healthy"
        pred_s = "Cancer"  if pl==1 else "Healthy"
        ok     = "OK" if tl==pl else ("FP" if pl==1 and tl==0 else "FN")
        print(f"  {p:<15} {true_s:<10} {pred_s:<10} {prob:>10.3f}  {ok}")

    print(f"\n  Total time: {(time.time()-t0)/60:.1f} min")

    print(f"\n{'='*70}")
    print("  COMPARISON")
    print(f"{'='*70}")
    refs = [
        ("3D VaRFS+KNN (1/rank)",        "100%", "100%", "1.000"),
        ("2D+3D ANOVA+MLP (thresh=0.45)","100%", "100%", "1.000"),
        ("train_2 VaRFS+KNN",            "100%", "100%", "1.000"),
        ("train_2 VaRFS+SVM",            "100%", "100%", "1.000"),
    ]
    print(f"  {'Approach':<42} {'Acc':>5} {'Spec':>5} {'AUC':>6}")
    print("  " + "-"*58)
    for name, acc_r, spec_r, auc_r in refs:
        print(f"  {name:<42} {acc_r:>5} {spec_r:>5} {auc_r:>6}")
    print("  " + "-"*58)
    print(f"  {'Multimodal Cross-Attention':<42} {acc:>4.0%} {spec:>5.0%} "
          f"{auc:>6.3f}")
    print(f"{'='*70}")
