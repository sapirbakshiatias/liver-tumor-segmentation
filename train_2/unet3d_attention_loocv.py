"""
3D Attention U-Net — חילוץ features מ-CT volumes שלמים + סיווג סרטן עתידי.

ארכיטקטורה:
  Encoder 3D בלבד עם SE (Squeeze-and-Excitation) attention בכל בלוק.
  SE = channel attention: מה לחפש בכל feature map תלת-ממדי.
  Volume מוקטן ל-64×64×64 לפני כניסה לרשת.
  GlobalAvgPool3d → FC head → P(cancer)

אגרגציה:
  series → חולה: ממוצע משוקלל לפי 1/rank (s01 > s02 > ...)

LOOCV:
  val = תמיד חולה סרטן → חולים בריאים נשארים ב-pure_train בכל fold

הבדל מ-2D: כל series = דוגמה אחת (לא per-slice), המודל רואה את כל הנפח.

Run: .venv\\Scripts\\python.exe train_2\\unet3d_attention_loocv.py
"""

import sys, os, re, warnings, time, copy
sys.path.insert(0, r"C:\Users\ronin\PycharmProjects\PFinalproject")
warnings.filterwarnings("ignore")
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np
import nibabel as nib
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler

from pipeline.metrics       import metrics
from pipeline.series_weight import series_weight

# ── Paths & constants ─────────────────────────────────────────────────────────

CT_DIR   = r"C:\Users\ronin\PycharmProjects\PFinalproject\Cropped_Data\All_Series_CT"
MASK_DIR = r"C:\Users\ronin\PycharmProjects\PFinalproject\Cropped_Data\All_Series_Masks"

VOL_SIZE     = 64       # resize כל volume ל-64×64×64
EPOCHS       = 60
PATIENCE     = 15
LR           = 1e-4
L1_LAMBDA    = 1e-4
BATCH_SIZE   = 2        # נפחים 3D גדולים — batch קטן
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
# Data loading — 3D volumes
# ══════════════════════════════════════════════════════════════════════════════

def load_volume(ct_path):
    """טוען volume, מבצע HU clip + נרמול, מחזיר tensor (1, D, H, W) ב-VOL_SIZE."""
    ct = nib.load(ct_path).get_fdata().astype(np.float32)
    ct = np.clip(ct, -100, 400)
    ct = (ct - (-100)) / 500.0
    # ct shape: (H, W, D) → transpose ל-(D, H, W)
    ct = ct.transpose(2, 0, 1)
    t  = torch.from_numpy(ct).unsqueeze(0).unsqueeze(0)  # (1, 1, D, H, W)
    t  = F.interpolate(t, size=(VOL_SIZE, VOL_SIZE, VOL_SIZE),
                       mode='trilinear', align_corners=False)
    return t.squeeze(0)  # (1, 64, 64, 64)


def load_all_volumes():
    """מחזיר dict: stem → tensor (1, 64, 64, 64)."""
    vols = {}
    for fname in sorted(f for f in os.listdir(CT_DIR) if f.endswith(".nii.gz")):
        stem  = fname.removeprefix("cropped_").removesuffix(".nii.gz")
        match = re.match(r'^(.+)_(s\d+)$', stem)
        if not match or match.group(1) not in PATIENT_META:
            continue
        ct_path = os.path.join(CT_DIR, fname)
        try:
            vols[stem] = load_volume(ct_path)
            print(f"  {stem:<42}  {tuple(vols[stem].shape)}")
        except Exception as e:
            print(f"  !! {stem}: {e}")
    return vols


# ══════════════════════════════════════════════════════════════════════════════
# SE Attention 3D
# ══════════════════════════════════════════════════════════════════════════════

class SE3D(nn.Module):
    """Squeeze-and-Excitation attention לחלקים תלת-ממדיים."""
    def __init__(self, channels, ratio=4):
        super().__init__()
        mid = max(channels // ratio, 4)
        self.gap = nn.AdaptiveAvgPool3d(1)
        self.fc  = nn.Sequential(
            nn.Flatten(),
            nn.Linear(channels, mid, bias=False), nn.ReLU(),
            nn.Linear(mid, channels, bias=False), nn.Sigmoid(),
        )

    def forward(self, x):
        w = self.fc(self.gap(x))
        return x * w.view(w.shape[0], w.shape[1], 1, 1, 1)


# ══════════════════════════════════════════════════════════════════════════════
# Model — 3D Attention U-Net Encoder
# ══════════════════════════════════════════════════════════════════════════════

class ConvBlock3D(nn.Module):
    def __init__(self, in_ch, out_ch, drop=0.0):
        super().__init__()
        layers = [
            nn.Conv3d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm3d(out_ch), nn.ReLU(inplace=True),
            nn.Conv3d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm3d(out_ch), nn.ReLU(inplace=True),
        ]
        if drop > 0:
            layers.append(nn.Dropout3d(drop))
        self.net = nn.Sequential(*layers)

    def forward(self, x): return self.net(x)


class AttentionUNet3D(nn.Module):
    """
    Encoder-only 3D U-Net עם SE attention אחרי כל בלוק.
    GlobalAvgPool3d → FC head → logit.
    """
    def __init__(self):
        super().__init__()
        self.pool = nn.MaxPool3d(2)

        self.enc1 = ConvBlock3D(1,   16)
        self.se1  = SE3D(16)

        self.enc2 = ConvBlock3D(16,  32)
        self.se2  = SE3D(32)

        self.enc3 = ConvBlock3D(32,  64, drop=0.2)
        self.se3  = SE3D(64)

        self.bot  = ConvBlock3D(64, 128, drop=0.3)
        self.se4  = SE3D(128)

        self.gap  = nn.AdaptiveAvgPool3d(1)
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128, 64), nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(64, 1),
        )

    def forward(self, x):
        x = self.se1(self.enc1(x))
        x = self.se2(self.enc2(self.pool(x)))
        x = self.se3(self.enc3(self.pool(x)))
        x = self.se4(self.bot(self.pool(x)))
        return self.head(self.gap(x)).squeeze(-1)


# ══════════════════════════════════════════════════════════════════════════════
# Dataset — series-level (כל series = דוגמה אחת)
# ══════════════════════════════════════════════════════════════════════════════

class VolumeDataset(Dataset):
    def __init__(self, series_list, volumes, augment=False):
        self.augment = augment
        self.items   = []
        for s in series_list:
            vol = volumes.get(s["stem"])
            if vol is None:
                continue
            self.items.append((
                vol.clone(),
                torch.tensor(s["label"], dtype=torch.float32),
            ))

    def __len__(self): return len(self.items)

    def __getitem__(self, i):
        vol, lbl = self.items[i]
        if self.augment:
            # flip אקסיאלי
            if torch.rand(1) > 0.5:
                vol = torch.flip(vol, [-1])
            # flip קורונלי
            if lbl.item() == 0 and torch.rand(1) > 0.5:
                vol = torch.flip(vol, [-2])
        return vol, lbl


# ══════════════════════════════════════════════════════════════════════════════
# Training
# ══════════════════════════════════════════════════════════════════════════════

def train_model(train_data, val_data, volumes):
    train_ds = VolumeDataset(train_data, volumes, augment=True)
    val_ds   = VolumeDataset(val_data,   volumes, augment=False)

    labels  = [item[1].item() for item in train_ds.items]
    n_pos   = max(sum(1 for l in labels if l == 1), 1)
    n_neg   = max(sum(1 for l in labels if l == 0), 1)
    weights = [1.0/n_pos if l == 1 else 1.0/n_neg for l in labels]
    sampler = WeightedRandomSampler(weights, len(weights), replacement=True)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, sampler=sampler)
    val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False)

    model     = AttentionUNet3D().to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=LR, weight_decay=1e-3)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    loss_fn   = nn.BCEWithLogitsLoss()

    best_val, best_state, no_improve = float('inf'), None, 0

    for epoch in range(EPOCHS):
        model.train()
        t_loss = 0.0
        for vol_b, lbl_b in train_loader:
            vol_b, lbl_b = vol_b.to(DEVICE), lbl_b.to(DEVICE)
            optimizer.zero_grad()
            logits = model(vol_b)
            l1   = sum(p.abs().sum() for p in model.head.parameters())
            loss = loss_fn(logits, lbl_b) + L1_LAMBDA * l1
            loss.backward()
            optimizer.step()
            t_loss += loss.item()
        scheduler.step()

        model.eval()
        v_loss = 0.0
        with torch.no_grad():
            for vol_b, lbl_b in val_loader:
                v_loss += loss_fn(model(vol_b.to(DEVICE)), lbl_b.to(DEVICE)).item()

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
# Prediction — 1/rank series weighting
# ══════════════════════════════════════════════════════════════════════════════

def predict_patient(model, patient_data, volumes):
    """1/rank weighted average על series של החולה."""
    model.eval()
    probs, weights = [], []
    with torch.no_grad():
        for s in patient_data:
            vol = volumes.get(s["stem"])
            if vol is None:
                continue
            p = torch.sigmoid(model(vol.unsqueeze(0).to(DEVICE))).item()
            probs.append(p)
            weights.append(series_weight(s["stem"]))
    if not probs:
        return 0.5
    w = np.array(weights, dtype=np.float32)
    return float(np.average(probs, weights=w / w.sum()))


def find_optimal_threshold(model, all_train_data, volumes):
    patients = list({s["group"]: s["label"] for s in all_train_data}.items())
    probs, labels = [], []
    for patient, label in patients:
        pat_data = [s for s in all_train_data if s["group"] == patient]
        probs.append(predict_patient(model, pat_data, volumes))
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

    print(f"\nטוען volumes 3D (resize ל-{VOL_SIZE}³)...")
    volumes = load_all_volumes()
    print(f"  Done: {len(volumes)} series  ({time.time()-t0:.0f}s)")

    series_meta = []
    for stem in volumes:
        m = re.match(r'^(.+)_(s\d+)$', stem)
        if not m: continue
        pkey = m.group(1)
        if pkey not in PATIENT_META: continue
        info = PATIENT_META[pkey]
        series_meta.append({"stem": stem, "group": info["group"], "label": info["label"]})

    print(f"\n{'='*70}")
    print("  3D Attention U-Net (SE) — LOOCV")
    print(f"{'='*70}")

    fold_true, fold_pred, fold_prob = [], [], []

    for test_patient in PATIENTS:
        train_patients  = [p for p in PATIENTS if p != test_patient]
        cancer_in_train = [p for p in train_patients if PATIENT_LABELS[p] == 1]
        val_patient     = cancer_in_train[-1]
        pure_train_pts  = [p for p in train_patients if p != val_patient]

        train_data = [s for s in series_meta if s["group"] in pure_train_pts]
        val_data   = [s for s in series_meta if s["group"] == val_patient]
        test_data  = [s for s in series_meta if s["group"] == test_patient]
        true_label = test_data[0]["label"]

        n_c = sum(1 for s in train_data if s["label"] == 1)
        n_h = sum(1 for s in train_data if s["label"] == 0)
        print(f"\n  Fold test={test_patient}  "
              f"(train: {n_c} cancer / {n_h} healthy series)")

        model = train_model(train_data, val_data, volumes)

        all_train       = train_data + val_data
        opt_t, train_acc = find_optimal_threshold(model, all_train, volumes)

        avg_prob = predict_patient(model, test_data, volumes)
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
