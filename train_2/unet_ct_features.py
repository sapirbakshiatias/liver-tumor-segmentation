"""
U-Net Slice-level Classifier עם LOOCV (Leave-One-Patient-Out).

LOOCV: בכל fold חולה אחד = טסט, 4 הנשארים = טריין.
  → בכל fold יש לפחות 1-2 חולים בריאים בטריין
  → הכי טובה עם dataset קטן

Training:  כל 2D slice = sample עצמאי (label = label של החולה)
Test:      כל ה-slices של חולה הטסט → ממוצע → תחזית חולה

Image branch: U-Net encoder + cross-attention מרחבי
Text branch:  ANOVA top-5 / VaRFS top-5 מ-all_series_radiomics.csv

Run: .venv\\Scripts\\python.exe train_2\\unet_ct_features.py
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
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from sklearn.preprocessing import StandardScaler
import torchvision.transforms.functional as TF

from pipeline.clean_features  import clean_features, cv_filter
from pipeline.compute_icc     import compute_icc
from pipeline.select_features import select_anova, select_varfs
from pipeline.metrics         import metrics

# ── Paths & constants ─────────────────────────────────────────────────────────

CT_DIR   = r"C:\Users\ronin\PycharmProjects\PFinalproject\Cropped_Data\All_Series_CT"
MASK_DIR = r"C:\Users\ronin\PycharmProjects\PFinalproject\Cropped_Data\All_Series_Masks"
CSV_RAD  = r"C:\Users\ronin\PycharmProjects\PFinalproject\Cropped_Data\all_series_radiomics.csv"

IMG_SIZE     = 128
PATCH_SIZE   = 64   # crop size: train=random, val/test=center
MIN_LIVER_PX = 200
SLICE_STRIDE = 3
ENC_DIM      = 128
ATTN_DIM     = 64
EPOCHS       = 60
PATIENCE     = 10
LR           = 1e-4
L1_LAMBDA    = 1e-4  # LASSO על שכבת feat_proj בלבד
BATCH_SIZE   = 16
DEVICE       = torch.device("cuda" if torch.cuda.is_available() else "cpu")

PATIENTS = ["Patient_1", "Patient_2", "Patient_KB", "Patient_GA", "Patient_VT"]

PATIENT_LABELS = {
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
# Data loading
# ══════════════════════════════════════════════════════════════════════════════

def hu_to_tensor(sl):
    img = np.clip(sl, -100, 400).astype(np.float32)
    img = (img - (-100)) / 500.0
    return TF.resize(torch.from_numpy(img).unsqueeze(0), [IMG_SIZE, IMG_SIZE])


def load_all_slices():
    """
    מחזיר שני dicts:
      series_slices:   stem -> tensor (n, 1, H, W)
      series_liver_px: stem -> array  (n,)  פיקסלי כבד לכל slice
    """
    slices_dict   = {}
    liver_px_dict = {}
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
        slices, liver_pxs = [], []
        for z in range(0, ct.shape[2], SLICE_STRIDE):
            px = int(mask[:, :, z].T.sum())
            if px >= MIN_LIVER_PX:
                slices.append(hu_to_tensor(ct[:, :, z].T.astype(np.float32)))
                liver_pxs.append(px)
        if slices:
            slices_dict[stem]   = torch.stack(slices)
            liver_px_dict[stem] = np.array(liver_pxs, dtype=np.float32)
            print(f"  {stem:<42}  {len(slices)} slices")
    return slices_dict, liver_px_dict


# ══════════════════════════════════════════════════════════════════════════════
# Model
# ══════════════════════════════════════════════════════════════════════════════

class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch, drop2d=0.0):
        super().__init__()
        layers = [
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
        ]
        if drop2d > 0:
            layers.append(nn.Dropout2d(drop2d))
        self.net = nn.Sequential(*layers)

    def forward(self, x): return self.net(x)


class UNetEncoder(nn.Module):
    def __init__(self, enc_dim=ENC_DIM):
        super().__init__()
        self.pool = nn.MaxPool2d(2)
        self.e1   = ConvBlock(1,       16,  drop2d=0.4)
        self.e2   = ConvBlock(16,      32,  drop2d=0.4)
        self.e3   = ConvBlock(32,      64,  drop2d=0.4)
        self.e4   = ConvBlock(64,  enc_dim, drop2d=0.4)

    def forward(self, x):
        x = self.e1(x)
        x = self.e2(self.pool(x))
        x = self.e3(self.pool(x))
        x = self.e4(self.pool(x))
        return x


class UNetSliceFusion(nn.Module):
    """
    Q = CSV features, K/V = מיקומים מרחביים ב-feature map.
    כל slice נכנס בנפרד.
    """
    def __init__(self, n_features=5, enc_dim=ENC_DIM, attn_dim=ATTN_DIM):
        super().__init__()
        self.encoder    = UNetEncoder(enc_dim)
        self.token_proj = nn.Linear(enc_dim, attn_dim)
        self.k_proj     = nn.Linear(attn_dim, attn_dim, bias=False)
        self.v_proj     = nn.Linear(attn_dim, attn_dim, bias=False)
        self.scale      = attn_dim ** -0.5
        self.feat_proj  = nn.Sequential(
            nn.Linear(n_features, 32), nn.ReLU(),
            nn.Linear(32, attn_dim),
        )
        self.head = nn.Sequential(
            nn.Linear(attn_dim * 2, 64), nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(64, 32), nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(32, 1),
        )

    def forward(self, sl, feat):
        feat_emb = self.feat_proj(feat)
        q        = feat_emb.unsqueeze(1)
        enc      = self.encoder(sl)
        B, C, h, w = enc.shape
        tokens   = self.token_proj(enc.flatten(2).transpose(1, 2))
        k        = self.k_proj(tokens)
        v        = self.v_proj(tokens)
        scores   = (q @ k.transpose(-2, -1)) * self.scale
        context  = (torch.softmax(scores, dim=-1) @ v).squeeze(1)
        return self.head(torch.cat([context, feat_emb], dim=-1)).squeeze(-1)


# ══════════════════════════════════════════════════════════════════════════════
# Dataset
# ══════════════════════════════════════════════════════════════════════════════

class SliceDataset(Dataset):
    def __init__(self, series_data, series_slices, augment=False):
        self.augment = augment
        self.items   = []
        for s in series_data:
            slices_t = series_slices.get(s["stem"])
            if slices_t is None:
                continue
            feat_t = torch.tensor(s["feat"], dtype=torch.float32)
            lbl_t  = torch.tensor(s["label"], dtype=torch.float32)
            for sl in slices_t:
                self.items.append((sl.clone(), feat_t, lbl_t))

    def __len__(self): return len(self.items)

    def __getitem__(self, i):
        sl, feat, lbl = self.items[i]
        if self.augment:
            # Patch-Based: random crop 64×64 → כופה למידת טקסטורה מקומית
            _, H, W = sl.shape
            top  = torch.randint(0, H - PATCH_SIZE + 1, (1,)).item()
            left = torch.randint(0, W - PATCH_SIZE + 1, (1,)).item()
            sl = sl[:, top:top+PATCH_SIZE, left:left+PATCH_SIZE]

            is_healthy = lbl.item() == 0
            if torch.rand(1).item() > 0.5:
                sl = torch.flip(sl, [-1])
            if is_healthy:
                if torch.rand(1).item() > 0.5:
                    sl = torch.flip(sl, [-2])
                if torch.rand(1).item() > 0.5:
                    angle = float(torch.randint(-15, 16, (1,)).item())
                    sl = TF.rotate(sl, angle)
                if torch.rand(1).item() > 0.5:
                    factor = 0.8 + torch.rand(1).item() * 0.4
                    sl = TF.adjust_brightness(sl, factor)
        else:
            # val/test: center crop קבוע 64×64 → הערכה עקבית
            sl = TF.center_crop(sl, [PATCH_SIZE, PATCH_SIZE])
        return sl, feat, lbl


# ══════════════════════════════════════════════════════════════════════════════
# Training
# ══════════════════════════════════════════════════════════════════════════════

def train_model(train_data, val_data, series_slices, n_features):
    train_ds = SliceDataset(train_data, series_slices, augment=True)
    val_ds   = SliceDataset(val_data,   series_slices, augment=False)

    # Balanced sampling: כל batch מכיל 50% סרטן + 50% בריא
    labels  = [item[2].item() for item in train_ds.items]
    n_pos   = max(sum(1 for l in labels if l == 1), 1)
    n_neg   = max(sum(1 for l in labels if l == 0), 1)
    weights = [1.0/n_pos if l == 1 else 1.0/n_neg for l in labels]
    sampler = WeightedRandomSampler(weights, len(weights), replacement=True)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, sampler=sampler)
    val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False)

    pos_w = torch.tensor([1.0], dtype=torch.float32).to(DEVICE)  # balanced ע"י sampler

    model     = UNetSliceFusion(n_features=n_features).to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=LR, weight_decay=1e-2)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    loss_fn   = nn.BCEWithLogitsLoss(pos_weight=pos_w)

    best_val   = float('inf')
    best_state = None
    no_improve = 0

    for epoch in range(EPOCHS):
        model.train()
        t_loss = 0.0
        for sl_b, feat_b, lbl_b in train_loader:
            sl_b, feat_b, lbl_b = sl_b.to(DEVICE), feat_b.to(DEVICE), lbl_b.to(DEVICE)
            optimizer.zero_grad()
            loss = loss_fn(model(sl_b, feat_b), lbl_b)
            l1 = sum(p.abs().sum() for p in model.feat_proj.parameters())
            loss = loss + L1_LAMBDA * l1
            loss.backward()
            optimizer.step()
            t_loss += loss.item()
        scheduler.step()

        model.eval()
        v_loss = 0.0
        with torch.no_grad():
            for sl_b, feat_b, lbl_b in val_loader:
                v_loss += loss_fn(
                    model(sl_b.to(DEVICE), feat_b.to(DEVICE)), lbl_b.to(DEVICE)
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
    return model, best_val


def predict_patient(model, patient_data, series_slices, liver_px_dict=None):
    """ממוצע הסתברויות על כל ה-slices של חולה, משוקלל לפי פיקסלי כבד."""
    model.eval()
    probs, weights = [], []
    with torch.no_grad():
        for s in patient_data:
            slices_t = series_slices.get(s["stem"])
            if slices_t is None:
                continue
            px_arr = liver_px_dict.get(s["stem"]) if liver_px_dict else None
            feat_t = torch.tensor(s["feat"], dtype=torch.float32).unsqueeze(0).to(DEVICE)
            for i, sl in enumerate(slices_t):
                p = torch.sigmoid(model(sl.unsqueeze(0).to(DEVICE), feat_t)).item()
                probs.append(p)
                weights.append(float(px_arr[i]) if px_arr is not None else 1.0)
    if not probs:
        return 0.5
    w = np.array(weights, dtype=np.float32)
    return float(np.average(probs, weights=w / w.sum()))


def find_optimal_threshold(model, all_train_data, series_slices, liver_px_dict=None):
    """
    מוצא את הסף שנותן הכי הרבה נכון על חולי הטריין.
    מחושב לפי ממוצע ה-slices של כל חולה (patient-level).
    """
    patients = list({s["group"]: s["label"] for s in all_train_data}.items())
    probs, labels = [], []
    for patient, label in patients:
        pat_data = [s for s in all_train_data if s["group"] == patient]
        probs.append(predict_patient(model, pat_data, series_slices, liver_px_dict))
        labels.append(label)

    best_t, best_acc = 0.5, 0.0
    for t in np.arange(0.05, 0.96, 0.01):
        acc = sum(1 for p, l in zip(probs, labels) if int(p >= t) == l) / len(labels)
        if acc > best_acc:
            best_acc, best_t = acc, float(t)
    return best_t, best_acc, dict(zip([p for p, _ in patients], probs))


# ══════════════════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print(f"Device: {DEVICE}")
    t0 = time.time()

    print("\nטוען תמונות CT מקוריות...")
    series_slices, liver_px_dict = load_all_slices()
    print(f"  Done: {len(series_slices)} series  ({time.time()-t0:.0f}s)")

    print("\nטוען features מה-CSV...")
    df_rad    = pd.read_csv(CSV_RAD)
    rad_cols  = [c for c in df_rad.columns if c not in ("series","patient","group","label")]
    y_all     = df_rad["label"].values.astype(int)
    X_rad, fn = clean_features(df_rad[rad_cols].values.astype(float), list(rad_cols))
    cv_keep   = cv_filter(X_rad, fn)
    icc_vals  = compute_icc(df_rad, fn)

    idx_anova, _       = select_anova(X_rad, y_all, fn, cv_keep)
    idx_varfs, _, _, _ = select_varfs(X_rad, y_all, fn, icc_vals, cv_keep)
    print(f"  ANOVA top-5: {[fn[i] for i in idx_anova]}")
    print(f"  VaRFS top-5: {[fn[i] for i in idx_varfs]}")

    # ממוצע פיקסלי כבד per series (מנורמל ל-z-score על כל ה-series)
    series_mean_px = {stem: float(np.mean(px)) for stem, px in liver_px_dict.items()}
    px_vals = np.array(list(series_mean_px.values()), dtype=np.float32)
    px_mean, px_std = px_vals.mean(), px_vals.std() + 1e-8

    def build_meta(idx_feat):
        sc = StandardScaler().fit_transform(X_rad[:, idx_feat]).astype(np.float32)
        feat_lookup = {row["series"]: sc[i] for i, row in df_rad.iterrows()}
        meta = []
        for stem in series_slices:
            m = re.match(r'^(.+)_(s\d+)$', stem)
            if not m: continue
            pkey = m.group(1)
            if pkey not in PATIENT_META or stem not in feat_lookup: continue
            info = PATIENT_META[pkey]
            # מחברים coverage מנורמל כ-feature נוסף
            coverage = np.array([(series_mean_px.get(stem, px_mean) - px_mean) / px_std],
                                dtype=np.float32)
            feat = np.concatenate([feat_lookup[stem], coverage])
            meta.append({
                "stem": stem, "group": info["group"],
                "label": info["label"], "feat": feat,
            })
        return meta

    def run_loocv(exp_label, idx_feat):
        series_meta = build_meta(idx_feat)
        n_feat      = len(idx_feat) + 1  # +1 עבור liver coverage feature

        print(f"\n{'='*70}")
        print(f"  {exp_label}  —  LOOCV (Leave-One-Patient-Out)")
        print(f"{'='*70}")

        fold_true, fold_pred, fold_prob = [], [], []

        for test_patient in PATIENTS:
            train_patients = [p for p in PATIENTS if p != test_patient]

            train_data = [s for s in series_meta if s["group"] in train_patients]
            # כשהטסט הוא בריא — val = חולה סרטן, כדי שבריא נשאר ב-pure_train
            if PATIENT_LABELS[test_patient] == 0:
                val_patient = next(p for p in train_patients if PATIENT_LABELS[p] == 1)
            else:
                val_patient = train_patients[-1]
            val_data   = [s for s in series_meta if s["group"] == val_patient]
            pure_train = [s for s in train_data  if s["group"] != val_patient]
            test_data  = [s for s in series_meta if s["group"] == test_patient]
            true_label = test_data[0]["label"]

            n_tr_slices = sum(series_slices[s["stem"]].shape[0]
                              for s in pure_train if s["stem"] in series_slices)
            n_cancer    = sum(1 for s in train_data if s["label"] == 1)
            n_healthy   = sum(1 for s in train_data if s["label"] == 0)

            print(f"\n  Fold test={test_patient}  "
                  f"(train: {n_cancer} cancer / {n_healthy} healthy series, "
                  f"{n_tr_slices} slices)")

            model, _ = train_model(
                pure_train, val_data, series_slices, n_feat)

            # סף אופטימלי מחולי הטריין (כולל חולה הval)
            all_train = pure_train + val_data
            opt_t, train_acc, _ = find_optimal_threshold(
                model, all_train, series_slices, liver_px_dict)

            avg_prob  = predict_patient(model, test_data, series_slices, liver_px_dict)
            pred      = int(avg_prob >= opt_t)
            status    = "OK" if pred == true_label else ("FP" if pred else "FN")
            true_s    = "Cancer"  if true_label else "Healthy"
            pred_s    = "Cancer"  if pred       else "Healthy"
            n_test_sl = sum(series_slices[s["stem"]].shape[0]
                            for s in test_data if s["stem"] in series_slices)

            print(f"    True={true_s:<8} Pred={pred_s:<8} "
                  f"P={avg_prob:.3f}  thresh={opt_t:.2f}(acc={train_acc:.0%})  "
                  f"({n_test_sl} slices)  {status}")

            fold_true.append(true_label)
            fold_pred.append(pred)
            fold_prob.append(avg_prob)

        acc, sens, spec, auc, f1 = metrics(fold_true, fold_pred, fold_prob)
        print(f"\n  LOOCV → Acc={acc:.0%}  Sens={sens:.0%}  Spec={spec:.0%}  "
              f"AUC={auc:.3f}  F1={f1:.3f}")
        return acc, sens, spec, auc, f1

    res_anova = run_loocv("U-Net + ANOVA top-5", idx_anova)
    res_varfs = run_loocv("U-Net + VaRFS top-5", idx_varfs)

    print(f"\n{'='*70}")
    print("  COMPARISON — ANOVA vs VaRFS  (LOOCV)")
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
