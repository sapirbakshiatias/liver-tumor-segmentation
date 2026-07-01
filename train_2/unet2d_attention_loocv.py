"""
2D Attention U-Net — חילוץ features מ-CT slices + סיווג סרטן עתידי.

ארכיטקטורה:
  Encoder בלבד (ללא decoder) — 4 בלוקים עם CBAM attention בכל בלוק.
  CBAM = Channel Attention + Spatial Attention:
    Channel: מה לחפש — אילו feature maps חשובים
    Spatial: איפה לחפש — אילו אזורים בתמונה חשובים
  GlobalAvgPool → FC head → P(cancer)

אגרגציה:
  Slice  → series:  ממוצע משוקלל לפי פיקסלי כבד (liver_px)
  Series → חולה:   ממוצע משוקלל לפי 1/rank (s01 > s02 > ...)

LOOCV:
  val = תמיד חולה סרטן → חולים בריאים נשארים ב-pure_train בכל fold

Run: .venv\\Scripts\\python.exe train_2\\unet2d_attention_loocv.py
"""

import sys, os, re, warnings, time, copy
sys.path.insert(0, r"C:\Users\ronin\PycharmProjects\PFinalproject")
warnings.filterwarnings("ignore")
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np
import nibabel as nib
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
import torchvision.transforms.functional as TF

from pipeline.metrics      import metrics
from pipeline.series_weight import series_weight

# ── Paths & constants ─────────────────────────────────────────────────────────

CT_DIR   = r"C:\Users\ronin\PycharmProjects\PFinalproject\Cropped_Data\All_Series_CT"
MASK_DIR = r"C:\Users\ronin\PycharmProjects\PFinalproject\Cropped_Data\All_Series_Masks"

IMG_SIZE     = 128
MIN_LIVER_PX = 200
SLICE_STRIDE = 3
EPOCHS       = 60
PATIENCE     = 15
LR           = 1e-4
L1_LAMBDA    = 1e-4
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
    """מחזיר: series_slices (stem→tensor), liver_px_dict (stem→array)."""
    slices_dict, liver_px_dict = {}, {}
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
# CBAM Attention
# ══════════════════════════════════════════════════════════════════════════════

class ChannelAttention(nn.Module):
    """Squeeze-and-Excitation על channels — מה לחפש."""
    def __init__(self, channels, ratio=4):
        super().__init__()
        mid = max(channels // ratio, 4)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.mlp = nn.Sequential(
            nn.Flatten(),
            nn.Linear(channels, mid, bias=False), nn.ReLU(),
            nn.Linear(mid, channels, bias=False),
        )
        self.sig = nn.Sigmoid()

    def forward(self, x):
        avg = self.mlp(self.avg_pool(x))
        mx  = self.mlp(self.max_pool(x))
        return x * self.sig(avg + mx).unsqueeze(-1).unsqueeze(-1)


class SpatialAttention(nn.Module):
    """Spatial attention — איפה לחפש."""
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size=7, padding=3, bias=False)
        self.sig  = nn.Sigmoid()

    def forward(self, x):
        avg = x.mean(dim=1, keepdim=True)
        mx  = x.max(dim=1, keepdim=True).values
        return x * self.sig(self.conv(torch.cat([avg, mx], dim=1)))


class CBAM(nn.Module):
    """Channel + Spatial attention בסדר רצוף."""
    def __init__(self, channels):
        super().__init__()
        self.ca = ChannelAttention(channels)
        self.sa = SpatialAttention()

    def forward(self, x):
        return self.sa(self.ca(x))


# ══════════════════════════════════════════════════════════════════════════════
# Model — 2D Attention U-Net Encoder
# ══════════════════════════════════════════════════════════════════════════════

class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch, drop=0.0):
        super().__init__()
        layers = [
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
        ]
        if drop > 0:
            layers.append(nn.Dropout2d(drop))
        self.net = nn.Sequential(*layers)

    def forward(self, x): return self.net(x)


class AttentionUNet2D(nn.Module):
    """
    Encoder-only U-Net עם CBAM אחרי כל בלוק.
    GlobalAvgPool → FC head → logit.
    """
    def __init__(self):
        super().__init__()
        self.pool = nn.MaxPool2d(2)

        self.enc1 = ConvBlock(1,   16)
        self.att1 = CBAM(16)

        self.enc2 = ConvBlock(16,  32)
        self.att2 = CBAM(32)

        self.enc3 = ConvBlock(32,  64, drop=0.2)
        self.att3 = CBAM(64)

        self.bot  = ConvBlock(64, 128, drop=0.3)
        self.att4 = CBAM(128)

        self.gap  = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128, 64), nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(64, 1),
        )

    def forward(self, x):
        x = self.att1(self.enc1(x))
        x = self.att2(self.enc2(self.pool(x)))
        x = self.att3(self.enc3(self.pool(x)))
        x = self.att4(self.bot(self.pool(x)))
        return self.head(self.gap(x)).squeeze(-1)


# ══════════════════════════════════════════════════════════════════════════════
# Dataset
# ══════════════════════════════════════════════════════════════════════════════

class SliceDataset(Dataset):
    def __init__(self, series_list, series_slices, augment=False):
        self.augment = augment
        self.items   = []
        for s in series_list:
            slices_t = series_slices.get(s["stem"])
            if slices_t is None:
                continue
            lbl = torch.tensor(s["label"], dtype=torch.float32)
            for sl in slices_t:
                self.items.append((sl.clone(), lbl))

    def __len__(self): return len(self.items)

    def __getitem__(self, i):
        sl, lbl = self.items[i]
        if self.augment:
            if torch.rand(1) > 0.5:
                sl = torch.flip(sl, [-1])
            if lbl.item() == 0 and torch.rand(1) > 0.5:
                sl = torch.flip(sl, [-2])
            if torch.rand(1) > 0.5:
                angle = float(torch.randint(-15, 16, (1,)))
                sl = TF.rotate(sl, angle)
            if torch.rand(1) > 0.5:
                sl = TF.adjust_brightness(sl, 0.8 + torch.rand(1).item() * 0.4)
        return sl, lbl


# ══════════════════════════════════════════════════════════════════════════════
# Training
# ══════════════════════════════════════════════════════════════════════════════

def train_model(train_data, val_data, series_slices):
    train_ds = SliceDataset(train_data, series_slices, augment=True)
    val_ds   = SliceDataset(val_data,   series_slices, augment=False)

    labels  = [item[1].item() for item in train_ds.items]
    n_pos   = max(sum(1 for l in labels if l == 1), 1)
    n_neg   = max(sum(1 for l in labels if l == 0), 1)
    weights = [1.0/n_pos if l == 1 else 1.0/n_neg for l in labels]
    sampler = WeightedRandomSampler(weights, len(weights), replacement=True)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, sampler=sampler)
    val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False)

    model     = AttentionUNet2D().to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=LR, weight_decay=1e-3)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    loss_fn   = nn.BCEWithLogitsLoss()

    best_val, best_state, no_improve = float('inf'), None, 0

    for epoch in range(EPOCHS):
        model.train()
        t_loss = 0.0
        for sl_b, lbl_b in train_loader:
            sl_b, lbl_b = sl_b.to(DEVICE), lbl_b.to(DEVICE)
            optimizer.zero_grad()
            logits = model(sl_b)
            l1 = sum(p.abs().sum() for p in model.head.parameters())
            loss = loss_fn(logits, lbl_b) + L1_LAMBDA * l1
            loss.backward()
            optimizer.step()
            t_loss += loss.item()
        scheduler.step()

        model.eval()
        v_loss = 0.0
        with torch.no_grad():
            for sl_b, lbl_b in val_loader:
                v_loss += loss_fn(model(sl_b.to(DEVICE)), lbl_b.to(DEVICE)).item()

        if v_loss < best_val:
            best_val, best_state, no_improve = v_loss, copy.deepcopy(model.state_dict()), 0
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


# ══════════════════════════════════════════════════════════════════════════════
# Prediction — liver_px slice weighting + 1/rank series weighting
# ══════════════════════════════════════════════════════════════════════════════

def predict_patient(model, patient_data, series_slices, liver_px_dict):
    """1/rank weighted average over series, liver_px weighted over slices."""
    model.eval()
    series_probs, series_weights = [], []
    with torch.no_grad():
        for s in patient_data:
            slices_t = series_slices.get(s["stem"])
            if slices_t is None:
                continue
            px_arr = liver_px_dict.get(s["stem"])
            probs, px_w = [], []
            for i, sl in enumerate(slices_t):
                p = torch.sigmoid(model(sl.unsqueeze(0).to(DEVICE))).item()
                probs.append(p)
                px_w.append(float(px_arr[i]) if px_arr is not None else 1.0)
            px_w = np.array(px_w, dtype=np.float32)
            series_p = float(np.average(probs, weights=px_w / px_w.sum()))
            series_probs.append(series_p)
            series_weights.append(series_weight(s["stem"]))
    if not series_probs:
        return 0.5
    w = np.array(series_weights, dtype=np.float32)
    return float(np.average(series_probs, weights=w / w.sum()))


def find_optimal_threshold(model, all_train_data, series_slices, liver_px_dict):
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
    return best_t, best_acc


# ══════════════════════════════════════════════════════════════════════════════
# Main — LOOCV
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print(f"Device: {DEVICE}")
    t0 = time.time()

    print("\nטוען CT slices...")
    series_slices, liver_px_dict = load_all_slices()
    print(f"  Done: {len(series_slices)} series  ({time.time()-t0:.0f}s)")

    # בניית רשימת series עם meta
    series_meta = []
    for stem in series_slices:
        m = re.match(r'^(.+)_(s\d+)$', stem)
        if not m: continue
        pkey = m.group(1)
        if pkey not in PATIENT_META: continue
        info = PATIENT_META[pkey]
        series_meta.append({"stem": stem, "group": info["group"], "label": info["label"]})

    print(f"\n{'='*70}")
    print("  2D Attention U-Net (CBAM) — LOOCV")
    print(f"{'='*70}")

    fold_true, fold_pred, fold_prob = [], [], []

    for test_patient in PATIENTS:
        train_patients = [p for p in PATIENTS if p != test_patient]
        # val = חולה סרטן → חולים בריאים נשארים ב-pure_train תמיד
        cancer_in_train = [p for p in train_patients if PATIENT_LABELS[p] == 1]
        val_patient     = cancer_in_train[-1]
        pure_train_pts  = [p for p in train_patients if p != val_patient]

        train_data = [s for s in series_meta if s["group"] in pure_train_pts]
        val_data   = [s for s in series_meta if s["group"] == val_patient]
        test_data  = [s for s in series_meta if s["group"] == test_patient]
        true_label = test_data[0]["label"]

        n_c = sum(1 for s in train_data if s["label"] == 1)
        n_h = sum(1 for s in train_data if s["label"] == 0)
        n_slices = sum(series_slices[s["stem"]].shape[0]
                       for s in train_data if s["stem"] in series_slices)
        print(f"\n  Fold test={test_patient}  "
              f"(train: {n_c} cancer / {n_h} healthy series, {n_slices} slices)")

        model = train_model(train_data, val_data, series_slices)

        all_train = train_data + val_data
        opt_t, train_acc = find_optimal_threshold(model, all_train, series_slices, liver_px_dict)

        avg_prob = predict_patient(model, test_data, series_slices, liver_px_dict)
        pred     = int(avg_prob >= opt_t)
        status   = "OK" if pred == true_label else ("FP" if pred else "FN")
        true_s   = "Cancer"  if true_label else "Healthy"
        pred_s   = "Cancer"  if pred       else "Healthy"

        print(f"    True={true_s:<8} Pred={pred_s:<8} "
              f"P={avg_prob:.3f}  thresh={opt_t:.2f}(acc={train_acc:.0%})  {status}")

        fold_true.append(true_label)
        fold_pred.append(pred)
        fold_prob.append(avg_prob)

    acc, sens, spec, auc, f1 = metrics(fold_true, fold_pred, fold_prob)
    print(f"\n{'='*70}")
    print(f"  LOOCV → Acc={acc:.0%}  Sens={sens:.0%}  Spec={spec:.0%}  "
          f"AUC={auc:.3f}  F1={f1:.3f}")
    print(f"  Total time: {(time.time()-t0)/60:.1f} min")
    print(f"{'='*70}")
