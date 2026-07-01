"""
Multimodal Cross-Attention: 2D CT slices + U-Net learned features.
Train / Val / Test split (60 / 20 / 20, stratified by label).

Text branch:  VaRFS top-5 from U-Net autoencoder features (learned, not hand-crafted).
Image branch: ResNet18 frozen (ImageNet) — pre-computed once per series.

The key difference from multimodal_split.py:
  radiomics features (41 hand-crafted) → U-Net features (64 learned)
  Both reduced to top-5 via VaRFS before cross-attention.

Run: .venv\\Scripts\\python.exe train_2\\multimodal_unet_split.py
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
from sklearn.model_selection import train_test_split
import torchvision.models as tvm
import torchvision.transforms.functional as TF

from pipeline.clean_features  import clean_features, cv_filter
from pipeline.select_features import select_anova
from pipeline.metrics         import metrics

# ── Paths & constants ─────────────────────────────────────────────────────────

CT_DIR    = r"C:\Users\ronin\PycharmProjects\PFinalproject\Cropped_Data\All_Series_CT"
MASK_DIR  = r"C:\Users\ronin\PycharmProjects\PFinalproject\Cropped_Data\All_Series_Masks"
CSV_UNET  = r"C:\Users\ronin\PycharmProjects\PFinalproject\Cropped_Data\unet_features.csv"

IMG_SIZE     = 224
MIN_LIVER_PX = 200
SLICE_STRIDE = 3
ATTN_DIM     = 64
EPOCHS       = 50
LR           = 3e-4
SEED         = 42
DEVICE       = torch.device("cuda" if torch.cuda.is_available() else "cpu")

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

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
# ResNet18 feature extraction (frozen, run once)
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
# Model  (identical to multimodal_split.py)
# ══════════════════════════════════════════════════════════════════════════════

class CrossAttentionFusion(nn.Module):
    """
    Q = learned U-Net text features ("what to look for")
    K/V = image slice embeddings ("what each slice shows")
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
            nn.Dropout(0.3),
            nn.Linear(64, 32), nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, feat, img_seq, valid_mask=None):
        q      = self.feat_proj(feat).unsqueeze(1)
        k, v   = self.k_proj(img_seq), self.v_proj(img_seq)
        scores = (q @ k.transpose(-2, -1)) * self.scale
        if valid_mask is not None:
            scores = scores.masked_fill(~valid_mask.unsqueeze(1), float('-inf'))
        context = (torch.softmax(scores, dim=-1) @ v).squeeze(1)
        return self.head(torch.cat([context, feat], dim=-1)).squeeze(-1)


# ══════════════════════════════════════════════════════════════════════════════
# Dataset
# ══════════════════════════════════════════════════════════════════════════════

class SeriesDataset(Dataset):
    def __init__(self, indices, series_meta, series_feats, max_slices):
        self.items = []
        for i in indices:
            s   = series_meta[i]
            img = series_feats[s["stem"]]
            n   = img.shape[0]
            valid = np.zeros(max_slices, dtype=bool)
            valid[:min(n, max_slices)] = True
            if n < max_slices:
                img = np.vstack([img, np.zeros((max_slices - n, 512), dtype=np.float32)])
            else:
                img = img[:max_slices]
            self.items.append((
                torch.from_numpy(img.astype(np.float32)),
                torch.from_numpy(s["unet_feats"].astype(np.float32)),
                torch.tensor(s["label"], dtype=torch.float32),
                torch.from_numpy(valid),
            ))

    def __len__(self): return len(self.items)
    def __getitem__(self, i): return self.items[i]


# ══════════════════════════════════════════════════════════════════════════════
# Training
# ══════════════════════════════════════════════════════════════════════════════

def run_training(train_idx, val_idx, test_idx, series_meta, series_feats,
                 n_features, max_slices):

    def make_loader(idx, shuffle=False):
        return DataLoader(
            SeriesDataset(idx, series_meta, series_feats, max_slices),
            batch_size=min(4, len(idx)), shuffle=shuffle,
        )

    train_loader = make_loader(train_idx, shuffle=True)
    val_loader   = make_loader(val_idx)
    test_loader  = make_loader(test_idx)

    y_train = [series_meta[i]["label"] for i in train_idx]
    n_pos   = max(sum(y_train), 1)
    n_neg   = max(len(y_train) - n_pos, 1)
    pos_w   = torch.tensor([n_neg / n_pos], dtype=torch.float32).to(DEVICE)

    model     = CrossAttentionFusion(n_features=n_features).to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    loss_fn   = nn.BCEWithLogitsLoss(pos_weight=pos_w)

    best_val   = float('inf')
    best_state = None

    print(f"\n  Training for {EPOCHS} epochs...")
    for epoch in range(EPOCHS):
        model.train()
        t_loss = 0.0
        for img_b, unet_b, lbl_b, mask_b in train_loader:
            img_b, unet_b, lbl_b, mask_b = (
                img_b.to(DEVICE), unet_b.to(DEVICE),
                lbl_b.to(DEVICE), mask_b.to(DEVICE),
            )
            optimizer.zero_grad()
            loss = loss_fn(model(unet_b, img_b, mask_b), lbl_b)
            loss.backward()
            optimizer.step()
            t_loss += loss.item()
        scheduler.step()

        model.eval()
        v_loss = 0.0
        with torch.no_grad():
            for img_b, unet_b, lbl_b, mask_b in val_loader:
                v_loss += loss_fn(
                    model(unet_b.to(DEVICE), img_b.to(DEVICE), mask_b.to(DEVICE)),
                    lbl_b.to(DEVICE),
                ).item()

        if v_loss < best_val:
            best_val   = v_loss
            best_state = copy.deepcopy(model.state_dict())

        if (epoch + 1) % 10 == 0:
            print(f"    epoch {epoch+1:>2}/{EPOCHS}  "
                  f"train={t_loss:.3f}  val={v_loss:.3f}"
                  + ("  *" if v_loss == best_val else ""))

    model.load_state_dict(best_state)
    print(f"  Best val loss: {best_val:.4f}")

    def evaluate(loader, name):
        model.eval()
        trues, preds, probs = [], [], []
        with torch.no_grad():
            for img_b, unet_b, lbl_b, mask_b in loader:
                p = torch.sigmoid(
                    model(unet_b.to(DEVICE), img_b.to(DEVICE), mask_b.to(DEVICE))
                ).cpu().numpy()
                trues.extend(lbl_b.numpy().astype(int))
                preds.extend((p >= 0.4).astype(int))
                probs.extend(p.tolist())
        acc, sens, spec, auc, f1 = metrics(trues, preds, probs)
        print(f"  {name:<5}: Acc={acc:.0%}  Sens={sens:.0%}  "
              f"Spec={spec:.0%}  AUC={auc:.3f}  F1={f1:.3f}")
        return acc, sens, spec, auc, f1

    print()
    evaluate(train_loader, "Train")
    evaluate(val_loader,   "Val")
    return evaluate(test_loader, "Test")


# ══════════════════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print(f"Device: {DEVICE}")
    t0 = time.time()

    print("\nExtracting ResNet18 features (run once)...")
    series_feats = extract_resnet_features()
    print(f"  Done: {len(series_feats)} series  ({time.time()-t0:.0f}s)")

    # ── Load U-Net features + VaRFS top-5 ────────────────────────────────────
    print("\nLoading U-Net features, selecting VaRFS top-5...")
    df_unet   = pd.read_csv(CSV_UNET)
    unet_cols = [c for c in df_unet.columns if c not in ("series","patient","group","label")]
    y_all     = df_unet["label"].values.astype(int)
    X_raw     = df_unet[unet_cols].values.astype(float)

    X_clean, fn  = clean_features(X_raw, list(unet_cols))
    cv_keep      = cv_filter(X_clean, fn)
    idx_v, _     = select_anova(X_clean, y_all, fn, cv_keep)
    print(f"  ANOVA top-5 (U-Net): {[fn[i] for i in idx_v]}")

    X5_sc       = StandardScaler().fit_transform(X_clean[:, idx_v]).astype(np.float32)
    unet_lookup = {row["series"]: X5_sc[i] for i, row in df_unet.iterrows()}

    # ── Build series list (intersection: image ∩ U-Net text ∩ PATIENT_META) ──
    series_meta = []
    for stem in series_feats:
        m = re.match(r'^(.+)_(s\d+)$', stem)
        if not m: continue
        pkey = m.group(1)
        if pkey not in PATIENT_META or stem not in unet_lookup: continue
        info = PATIENT_META[pkey]
        series_meta.append({
            "stem":       stem,
            "label":      info["label"],
            "unet_feats": unet_lookup[stem],
        })

    y_labels   = np.array([s["label"] for s in series_meta])
    max_slices = max(series_feats[s["stem"]].shape[0] for s in series_meta)
    print(f"\n{len(series_meta)} series  |  max_slices={max_slices}")
    print(f"Labels: {y_labels.sum()} cancer / {(y_labels==0).sum()} healthy")

    # ── 60 / 20 / 20 stratified split ─────────────────────────────────────────
    idx_all  = np.arange(len(series_meta))
    idx_tr, idx_tmp = train_test_split(
        idx_all, test_size=0.4, stratify=y_labels, random_state=SEED)
    idx_val, idx_te = train_test_split(
        idx_tmp, test_size=0.5, stratify=y_labels[idx_tmp], random_state=SEED)

    print(f"\nSplit: train={len(idx_tr)}  val={len(idx_val)}  test={len(idx_te)}")
    for name, idx in [("Train", idx_tr), ("Val", idx_val), ("Test", idx_te)]:
        yl = y_labels[idx]
        print(f"  {name}: {int(yl.sum())} cancer / {int((yl==0).sum())} healthy")

    print("\n" + "="*60)
    print("  Multimodal CrossAttention + U-Net Features  (train/val/test)")
    print("="*60)

    acc, sens, spec, auc, f1 = run_training(
        idx_tr, idx_val, idx_te,
        series_meta, series_feats,
        n_features=5, max_slices=max_slices,
    )

    print(f"\n{'='*60}")
    print("  FINAL TEST RESULTS")
    print(f"{'='*60}")
    print(f"  Acc={acc:.0%}  Sens={sens:.0%}  Spec={spec:.0%}  "
          f"AUC={auc:.3f}  F1={f1:.3f}")

    refs = [
        ("3D VaRFS+KNN  (LOOCV)",               "100%", "100%", "1.000"),
        ("Multimodal Radiomics  (train/val/test)", "???", " ???", "?.???"),
    ]
    print(f"\n  {'Approach':<44} {'Acc':>5} {'Spec':>5} {'AUC':>6}")
    print("  " + "-"*60)
    for nm, a, s2, au in refs:
        print(f"  {nm:<44} {a:>5} {s2:>5} {au:>6}")
    print("  " + "-"*60)
    print(f"  {'Multimodal U-Net Feats  (train/val/test)':<44} "
          f"{acc:>4.0%} {spec:>5.0%} {auc:>6.3f}")
    print(f"\n  Total time: {(time.time()-t0)/60:.1f} min")
