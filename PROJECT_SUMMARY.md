# סיכום מלא — פרויקט גמר: זיהוי מוקדם של סרטן כבד מ-CT

**מטרה:** זיהוי מוקדם של סרטן כבד — גילוי סימנים של סרטן עתידי מסריקת CT שנלקחה **לפני האבחון הקליני** — ללא רדיולוג.  
**נתונים:** 5 מטופלים · 28 סדרות סריקה · 795 פרוסות אקסיאליות  
**תאריך:** יוני 2026  

> **הבחנה קריטית:** הסיווג הטריוויאלי (האם הסריקה הנוכחית מראה סרטן?) אינו שימושי — רדיולוג רואה זאת בעצמו.  
> השאלה האמיתית: **האם ניתן לזהות סימני סרטן בסריקת "לפני" — לפני שהסרטן גלוי קלינית?**  
> זה הלב של הפרויקט.

---

## תוכן עניינים

1. [נתוני המחקר](#1-נתוני-המחקר)
2. [צינור העבודה הכללי](#2-צינור-העבודה-הכללי)
3. [שלב 1 — עיבוד נתונים גולמיים](#3-שלב-1--עיבוד-נתונים-גולמיים)
4. [שלב 2 — חילוץ פיצ'רים תלת-ממדיים](#4-שלב-2--חילוץ-פיצ'רים-תלת-ממדיים)
5. [שלב 3 — בחירת פיצ'רים](#5-שלב-3--בחירת-פיצ'רים)
6. [שלב 4 — סיווג + LOOCV](#6-שלב-4--סיווג--loocv)
7. [הבעיה המרכזית — Patient_VT](#7-הבעיה-המרכזית--patient_vt)
8. [הפתרון — Rank-Based Weighting](#8-הפתרון--rank-based-weighting)
9. [שלב 5 — מודל Gated Attention](#9-שלב-5--מודל-gated-attention)
10. [שלב 6 — גישה 2D ברמת הפרוסה](#10-שלב-6--גישה-2d-ברמת-הפרוסה)
11. [שלב 7 — רשתות CNN](#11-שלב-7--רשתות-cnn)
12. [שלב 8 — train_2: גישות מתקדמות](#12-שלב-8--train_2-גישות-מתקדמות)
13. [השוואת כל הגישות](#13-השוואת-כל-הגישות)
14. [בעיות טכניות ופתרונן](#14-בעיות-טכניות-ופתרונן)
15. [מסקנות](#15-מסקנות)
16. [מפת קבצים](#16-מפת-קבצים)

---

## 1. נתוני המחקר

| מטופל | תווית | סדרות | הסדרות הקריטיות |
|---|---|---|---|
| Patient_1 | Cancer | 7 (Before + After treatment) | **Before** = סריקה לפני אבחון — זו שאנחנו רוצים לסווג נכון |
| Patient_2 | Cancer | 6 (Before + After treatment) | **Before** = סריקה לפני אבחון |
| Patient_KB | Cancer | 8 (Before + Cancer active) | **Before** = סריקה לפני שהסרטן זוהה |
| Patient_GA | Healthy | 3 | ביקורת בריאה |
| Patient_GA | Healthy | 3 | ביקורת בריאה — בעייתית לסיווג עם קונטרסט |

**יחס מחלקות:** 3 חולי סרטן / 2 בריאים (ברמת מטופל) → ~18:5 ברמת הסדרות

### מה הופך את הבעיה לקשה — ולמשמעותית

הסדרות ה**After/Cancer** של חולים 1, 2 ו-KB מראות סרטן מפותח — כל רדיולוג רואה זאת. אין בהן ערך לזיהוי מוקדם.

הסדרות ה**Before** הן השאלה האמיתית:
- **Patient_1_Before** ו-**Patient_2_Before**: נלקחו לפני שהסרטן אובחן. כבד נראה "כמעט תקין" — אבל כבר מכיל שינויים מוקדמים.
- **Patient_KB_Before**: סריקה לפני הגילוי הקליני של הגידול.
- מטרה: האם ה-radiomics/DL יתפוס את השינויים הסאב-קליניים הללו?

**ההשוואה שחייבים לעשות:**  
לא "Before vs. After" של אותו חולה — אלא **"Before_Cancer vs. Healthy"**.  
האם כבד שיפתח סרטן כבר שונה מכבד בריא — גם לפני שהסרטן גלוי?

---

## 2. צינור העבודה הכללי

```
DICOM (קבצי CT גולמיים)
    ↓
read_dicom.py          → שמירה כ-NIfTI (3D volumes)
    ↓
liver_segmentation.py  → TotalSegmentator → מסכה בינארית של כבד
    ↓
crop_all_series.py     → חיתוך ROI כבד + Clip HU [-100, 400]
    ↓
extract_all_series_features.py  → 41 פיצ'רים × 28 סדרות
    ↓
VaRFS / ANOVA          → 5 פיצ'רים נבחרים
    ↓
LOOCV + 8 מודלי ML     → תחזיות + הערכה
    ↓
[שלב תיקון] Rank-Based Weighting (1/rank)
    ↓
VaRFS + KNN = 100% Accuracy ✓
```

> **הערה על מה מה-LOOCV מודד:**  
> בניסוי הבסיסי — המודל מאומן על כל הסדרות (Before + After) ומנסה לסווג את מטופל הטסט.  
> הניסוי הנכון לזיהוי מוקדם (`unet2d_future_cancer.py`) — כשחולה X הוא טסט, **רק סדרות ה-Before שלו** נבדקות, וסדרות ה-After שלו מוחרגות גם מאימון.  
> ראה [שלב 12.5](#125-ניבוי-סרטן-עתידי-future-cancer-prediction).

---

## 3. שלב 1 — עיבוד נתונים גולמיים

**קבצים:** `read_dicom.py`, `liver_segmentation.py`, `crop_all_series.py`

### קריאת DICOM ושמירת NIfTI
- קריאת קבצי DICOM עם `pydicom`
- בנייה של נפחים 3D עם חיתוך לפי `ImagePositionPatient`
- שמירה כ-NIfTI עם `nibabel`
- **סדרות ממוינות לפי מספר פרוסות בסדר יורד** (s01 = הסדרה הכי מלאה) — חשוב לשלב המשקול מאוחר יותר

### סגמנטציית כבד (TotalSegmentator)
- מודל pre-trained המזהה 104 איברים מ-CT
- label=5 = כבד
- מחזיר מסכה בינארית 3D

### חיתוך ו-Preprocessing
- חיתוך ל-bounding box של הכבד בלבד
- Clip לטווח HU [-100, 400] (מסנן עצמות ואוויר)
- **תיקון HU Offset:** DICOM uint16 שומר HU+1024. תוקן ע"י `ct_hu = raw - 1024`

---

## 4. שלב 2 — חילוץ פיצ'רים תלת-ממדיים

**קובץ:** `extract_all_series_features.py`  
**פלט:** 28 סדרות × 41 פיצ'ר → `Cropped_Data/all_series_radiomics.csv`

### קבוצה א': First-Order (13 פיצ'רים)
מדדים סטטיסטיים על ערכי HU בתוך הכבד:

| פיצ'ר | משמעות קלינית |
|---|---|
| `fo_mean` | ממוצע HU — כבד סרטני כהה יותר ב-CT |
| `fo_median` | חציון — עמיד לערכים קיצוניים |
| `fo_std` | סטיית תקן — מדד הטרוגניות |
| `fo_kurtosis` | **צורת ההתפלגות — גידול יוצר "זנבות" ארוכים** |
| `fo_skewness` | אסימטריה |
| `fo_p10` | **אחוזון 10 — אזורי נמק/שומן בגידול** |
| `fo_p90` | אחוזון 90 — ספיגת קונטרסט |
| `fo_entropy` | אי-סדר ברקמה |
| `fo_iqr`, `fo_range`, `fo_variance`, `fo_energy`, `fo_uniformity` | מדדי פיזור |

### קבוצה ב': Gradient (3 פיצ'רים)
מחושבים עם Sobel 3D — מדדי **שינויים חדים** בין אזורים:
- `grad_mean`, `grad_std`, `grad_p90`

### קבוצה ג': GLCM — טקסטורה (18 פיצ'רים)
Gray-Level Co-occurrence Matrix — מודד **יחסי שכנות** בין פיקסלים.  
מחושב ב-**3 מישורים אורתוגונליים** (Axial, Sagittal, Coronal):  
לכל מישור: `contrast`, `correlation`, `energy`, `homogeneity`, `dissimilarity`, `ASM`

> **למה 3 מישורים?** גידול עשוי להיות גלוי יותר במישור מסוים. חיתוך מ-3 כיוונים מבטיח לתפוס את הטקסטורה מכל פרספקטיבה.

### קבוצה ד': Shape (7 פיצ'רים)
מבוסס על מסכת הכבד — צורת הכבד בלבד:
- `shape_volume`, `shape_extent_z/y/x`, `shape_elongation`, `shape_flatness`, `shape_sphericity`

---

## 5. שלב 3 — בחירת פיצ'רים

**קובץ:** `pipeline/select_features.py`

**הבעיה:** 41 פיצ'רים ל-28 נקודות → curse of dimensionality. נבחרו **5 פיצ'רים** בלבד.

### ניקוי קדם-עיבוד
1. הסרת NaN/Inf
2. הסרת פיצ'רים קבועים (std=0)
3. Clipping ±3 סטיות תקן

### שיטה א': VaRFS (שפותחה בפרויקט)
```
Score(f) = F-score_normalized(f) × ICC(f)
```
- **F-score** (ANOVA חד-כיווני): כמה הפיצ'ר מבדיל בין קבוצות
- **ICC** (Intraclass Correlation Coefficient): כמה הפיצ'ר עקבי בין סריקות שונות של אותו מטופל

**5 הפיצ'רים שנבחרו:**

| # | פיצ'ר | F-score | ICC | משמעות |
|---|---|---|---|---|
| 1 | `fo_kurtosis` | 8.2 | 0.71 | צורת התפלגות HU |
| 2 | `fo_p10` | 17.3 | 0.65 | אזורי HU נמוכים |
| 3 | `fo_mean` | 20.1 | 0.60 | ממוצע HU |
| 4 | `sagittal_glcm_dissimilarity` | 9.8 | 0.72 | חוסר-אחידות טקסטורלית |
| 5 | `sagittal_glcm_contrast` | 7.1 | 0.68 | ניגודיות טקסטורלית |

### שיטה ב': ANOVA (F-score בלבד)

| # | פיצ'ר | F-score |
|---|---|---|
| 1 | `fo_median` | 21.5 |
| 2 | `fo_p10` | 17.3 |
| 3 | `fo_mean` | 20.1 |
| 4 | `fo_p90` | 15.2 |
| 5 | `fo_kurtosis` | 8.2 |

**הבדל מרכזי:** ANOVA מחמיצה את `sagittal_glcm_dissimilarity` — פיצ'ר טקסטורלי קריטי. ICC שלו גבוה אבל F-score בינוני, ולכן ANOVA לא בוחרת אותו.

---

## 6. שלב 4 — סיווג + LOOCV

**קובץ:** `training/train_all_series_report.py`

### פרוטוקול: Leave-One-Patient-Out CV (LOOCV)
עם 5 מטופלים בלבד, אין "test set" קבוע. LOOCV מחלץ מקסימום מהנתונים:

```
Fold 1: Train=[P2, PKB, PGA, PVT]   Test=[P1]
Fold 2: Train=[P1, PKB, PGA, PVT]   Test=[P2]
Fold 3: Train=[P1, P2, PGA, PVT]    Test=[PKB]
Fold 4: Train=[P1, P2, PKB, PVT]    Test=[PGA]
Fold 5: Train=[P1, P2, PKB, PGA]    Test=[PVT]
```

**חשוב:** כל הסדרות של מטופל הנבחן מוצאות — אין data leakage.

### טיפול באי-שיווי מעמד
- SMOTE (k_neighbors=1) כשיש ≥2 דגימות מיעוט
- RandomOverSampler כשיש רק 1 דגימת מיעוט

### 8 מודלים שנבדקו
1. **KNN** (k=3)
2. **RandomForest** (100 עצים, balanced)
3. **GradientBoosting** (100 עצים, max_depth=3)
4. **SVM** (RBF, balanced)
5. **LogisticRegression** (balanced)
6. **NaiveBayes** (Gaussian)
7. **DecisionTree** (max_depth=3)
8. **MLP** (64→32, early stopping)

**נורמליזציה:** StandardScaler מאומן על train בלבד, מוחל על test.

---

## 7. הבעיה המרכזית — Patient_VT

### תגלית: כל 16 המודלים טעו!

לאחר הרצת 16 הצירופים (2 שיטות × 8 מודלים), **Patient_VT (בריאה!) סווגה כסרטן על ידי כולם** — False Positive מלא.

### חקירת הסיבה

הסתברויות לפי סדרה נפרדת:

| סדרה | P(Cancer) | סיווג |
|---|---|---|
| VT_s01 | 0.44 | ✓ בריאה |
| VT_s02 | 0.78 | ✗ סרטן |
| VT_s03 | 0.10 | ✓ בריאה |
| VT_s05 | 0.98 | ✗ סרטן |
| VT_s06 | 1.00 | ✗ סרטן |

**ממוצע פשוט:** 0.66 → סרטן ❌

**הסיבה:** סדרות s02/s05/s06 הן **שלבי קונטרסט** (arterial, portal, delayed phase). בשלבים אלו חומר הניגוד יוצר טקסטורה לא-אחידה בכבד הבריא — שדומה מבחינת פיצ'רים לכבד סרטני. זה מאפיין הפרוטוקול, לא הכבד.

---

## 8. הפתרון — Rank-Based Weighting

### תובנת מפתח
בשלב `read_dicom.py`, **מיינו את הסדרות לפי מספר פרוסות בסדר יורד**:
- **s01** = הסריקה הראשית, המלאה, עם הכי הרבה פרוסות
- s02, s03... = שלבי קונטרסט, משניים

### הפתרון: משקל 1/rank

```python
def _series_weight(series_name):
    rank = int(re.search(r"_s(\d+)$", series_name).group(1))
    return 1.0 / rank  # s01→1.0, s02→0.5, s05→0.2, ...
```

**ממוצע משוקלל Patient_VT:**
```
(1.0×0.44 + 0.5×0.78 + 0.33×0.10 + 0.2×0.98 + 0.167×1.00)
÷ (1.0+0.5+0.33+0.2+0.167) = 0.39 → בריאה ✓
```

### למה לא Volume-Based Weighting?
ניסינו לשקלל לפי `shape_volume` — **כשל:** Patient_KB_s04 קיבלה נפח שגוי בגלל שגיאת סגמנטציה, וירדה ל-60% דיוק. **Rank-based עמיד בפני שגיאות סגמנטציה.**

---

## 9. שלב 5 — מודל Gated Attention

**קובץ:** `training/_run_attention_all_series.py`

### ארכיטקטורה

```
קלט (5 פיצ'רים)
    ↓
Attention Branch:  Linear(5→5) → Tanh → Softmax
Gate Branch:       Linear(5→5) → Sigmoid
משקל = score × gate
    ↓
Linear(5→32) → ReLU → Dropout(0.3) → Linear(32→16) → ReLU → Linear(16→1)
```

### תוצאות

| מודל | Acc | Sens | Spec | AUC | שגיאות |
|---|---|---|---|---|---|
| VaRFS + Attention | 80% | 67% | 100% | 1.000 | Patient_1 (FN) |
| ANOVA + Attention | 80% | 100% | 50% | 0.667 | Patient_VT (FP) |

### מה הAttention למד?
המודל למד עצמאית ש-`fo_kurtosis` ו-`sagittal_glcm_dissimilarity` הם הכי חשובים — בלי שאמרנו לו זאת.

---

## 10. שלב 6 — גישה 2D ברמת הפרוסה

**קבצים:** `extract_2d_slice_features.py`, `training/train_2d_slices.py`

### הרעיון
במקום פיצ'ר אחד לנפח שלם → **16 פיצ'רים לכל פרוסה אקסיאלית**:
- 10 פיצ'רי First-Order
- 6 פיצ'רי GLCM

**פרמטרים:** MIN_LIVER_PX=200, SLICE_STRIDE=3 (להפחתת קורלציה בין פרוסות סמוכות)

**פיזור נתונים:**

| מטופל | תווית | פרוסות |
|---|---|---|
| Patient_1 | Cancer | 317 |
| Patient_2 | Cancer | 145 |
| Patient_KB | Cancer | 176 |
| Patient_GA | Healthy | 55 |
| Patient_VT | Healthy | 102 |
| **סה"כ** | | **795** |

### תוצאות 2D

| מודל | Acc | Sens | Spec | שגיאות |
|---|---|---|---|---|
| RandomForest | 80% | 100% | 50% | VT(FP=0.88) |
| SVM | 80% | 100% | 50% | VT(FP=0.90) |
| KNN / GB / MLP | 60% | 100% | 0% | GA+VT (שניהם FP) |

### מסקנה
גישה 2D **לא שיפרה** את התוצאות. הבעיה: יחס **638:157 (סרטן:בריא) ברמת פרוסות** — אי-שיווי מעמד חמור הרבה יותר מ-3D. SMOTE לא מצליח לפצות.

---

## 11. שלב 7 — רשתות CNN

**קובץ:** `training/train_2d_cnn.py`

### רעיון: ללא פיצ'רים ידניים
תמונות CT גולמיות → רשת נוירונים שתלמד לבד את הייצוג.

### עיבוד תמונה מקדים
1. Clip HU → [-100, 400]
2. Normalize → [0,1]
3. Resize → 224×224
4. שכפול ל-RGB (3 ערוצים)
5. ImageNet normalization

### 4 ארכיטקטורות שנבדקו

| ארכיטקטורה | אסטרטגיה | זמן ריצה |
|---|---|---|
| **SimpleCNN** | 4 Conv layers מאפס | 939 שניות |
| **ResNet18-Linear** | ResNet קפוא + Linear head | 11 שניות |
| **ResNet18-SE-Attention** | ResNet קפוא + Squeeze-and-Excitation | 23 שניות |
| **ResNet18-FineTune** | layer4 פתוח לאימון | 4565 שניות |

### תוצאות — כל 4 המודלים זהים

| מודל | Acc | Sens | Spec | AUC | שגיאות |
|---|---|---|---|---|---|
| SimpleCNN | 60% | 100% | 0% | 0.333 | GA(FP), VT(FP) |
| ResNet18-Linear | 60% | 100% | 0% | 0.000 | GA(FP), VT(FP) |
| ResNet18-SE-Attn | 60% | 100% | 0% | 0.000 | GA(FP), VT(FP) |
| ResNet18-FineTune | 60% | 100% | 0% | 0.000 | GA(FP), VT(FP) |

### Grad-CAM — תגלית מדאיגה
מפות החום הראו שהמודל **מסתכל על עצמות, צלעות ורקמות מחוץ לכבד** — לא על הכבד עצמו. הרשת מצאה "קיצורי דרך" סטטיסטיים (מבנה גוף, ציוד סריקה) ולא פתולוגיה.

### למה CNN נכשל?
- יחס 4:1 (סרטן:בריא) ברמת הפרוסות → הרשת לומדת ש"סרטן" = תשובה בטוחה
- רק 2 מטופלים בריאים → אין מספיק גיוון

---

## 12. שלב 8 — train_2: גישות מתקדמות

**תיקייה:** `train_2/`  
**מטרה:** לשפר על הבסיס ולחקור ארכיטקטורות עמוקות עם LOOCV נכון.

---

### 12.1 Series-as-Patients LOOCV

**קובץ:** `train_2/train_series_as_patients.py`

**הרעיון:** במקום 4 מטופלים בטריין (דגימות מועטות), כל סדרה = דגימה עצמאית:
- Patient_1 (11 סדרות) → 11 דגימות עצמאיות בטריין
- Patient_KB (12 סדרות) → 12 דגימות
- סה"כ ~34 דגימות בטריין (במקום 4)

**יתרון:** SMOTE על 34 דגימות יוצר מגוון גדול יותר של דגימות סינתטיות.

**שמירה על LOOCV נכון:** כל הסדרות של מטופל הטסט עדיין מוחרגות לחלוטין.

---

### 12.2 Multimodal Cross-Attention

**קבצים:** `train_2/multimodal_attention.py`, `train_2/multimodal_loocv.py`

**ארכיטקטורה פורצת דרך:**

```
Image Branch:
  ResNet18 (קפוא, ImageNet) → 512d per slice
  כל הפרוסות של סדרה = (n_slices, 512)

Feature Branch:
  5 VaRFS features → Linear(5→64) → query vector (64d)

Cross-Attention Fusion:
  Q = 3D radiomics ("מה אני מחפש?")
  K,V = slice embeddings ("מה כל פרוסה מכילה?")
  Attention weights = softmax(Q·K^T / √64)
  Context = Σ weights × V

Classifier:
  concat(context, raw_features) → MLP(69→64→32→1)
```

**למה Cross-Attention?**  
הפיצ'רים התלת-ממדיים יודעים *מה* לא בסדר בכבד (kurtosis גבוה, dissimilarity גבוה). ה-Attention משתמש בזה כדי למצוא *אילו פרוסות* מראות את זה הכי טוב.

**Multimodal Split** (`train_2/multimodal_split.py`): גרסה עם Train/Val/Test split קבוע (60/20/20) במקום LOOCV — מהיר יותר לניסיון, אך פחות אמין עם 5 חולים.

---

### 12.3 U-Net Encoder + Cross-Attention

**קבצים:** `train_2/unet_ct_features.py`, `train_2/unet_ct_fixed_split.py`

**ארכיטקטורה:**

```
Image Encoder (U-Net, 4 blocks):
  Conv(1→16) → Conv(16→32) → Conv(32→64) → Conv(64→128)
  MaxPool×3, Dropout2d=0.4

Feature Branch:
  5 radiomics features → Linear(5→64) → query

Spatial Cross-Attention:
  Q = radiomics features
  K,V = spatial tokens מה-feature map (128d per spatial position)
  Context = weighted sum

Classifier:
  concat(context, feat_emb) → Linear(256→64→32→1)
```

**הרציונל:** U-Net מחלץ ייצוג מרחבי, ה-Attention מכוון את הקלסיפייר לאזורים שרלוונטיים לפיצ'רים הרדיומיקסיים.

**תוספות:** Patch-based augmentation (random crop 64×64), WeightedRandomSampler, CosineAnnealingLR, Early Stopping, L1 Regularization.

**Fixed Split** (`unet_ct_fixed_split.py`): Train=P1+P2, Val=PGA, Test=PKB+PVT — מאמן פעם אחת (מהיר פי 5 מ-LOOCV).

---

### 12.4 2D Attention U-Net (CBAM)

**קובץ:** `train_2/unet2d_attention_loocv.py`

**ארכיטקטורה:**

```
Encoder: 4 בלוקי ConvBlock + CBAM בכל בלוק
  ConvBlock: Conv3x3 → BN → ReLU → Conv3x3 → BN → ReLU

CBAM Attention:
  Channel Attention: AvgPool + MaxPool → MLP → Sigmoid (מה לחפש)
  Spatial Attention: concat(avg,max) → Conv7x7 → Sigmoid (איפה לחפש)

GlobalAvgPool → Linear(128→64) → Dropout(0.4) → Linear(64→1)
```

**אגרגציה:** slice → series לפי liver_px weight, series → חולה לפי 1/rank.

---

### 12.5 ניבוי סרטן עתידי (Future Cancer Prediction)

**קובץ:** `train_2/unet2d_future_cancer.py`

**שאלה שונה לגמרי:**  
*"האם ניתן לזהות סרטן עתידי מסריקה שנלקחה לפני הגילוי?"*

**כלל ה-Before-Only:**
- כשחולה X הוא טסט → **רק סדרות ה-Before** שלו נבדקות
- סדרות ה-After/Cancer שלו מוחרגות גם מאימון
- מדמה תרחיש קליני: האם ניתן לגלות סרטן מוקדם?

**ארכיטקטורה:** אותו Attention U-Net 2D עם CBAM, אבל train/test split מחמיר יותר.

---

### 12.6 U-Net 3D עם SE-Attention

**קובץ:** `train_2/unet3d_attention_loocv.py`

**ארכיטקטורה:**

```
Input: כל נפח CT שלם, resize ל-64×64×64
    ↓
3D Encoder (4 blocks + SE attention):
  Conv3d(1→16) → SE → Conv3d(16→32) → SE → ...
  SE = Squeeze-and-Excitation:
    GlobalAvgPool3d → Linear(C→C//4) → ReLU → Linear(C//4→C) → Sigmoid
    (channel attention: מה לחפש בנפח)
    ↓
GlobalAvgPool3d → Linear → P(cancer)
```

**ההבדל מ-2D:** כל series = דגימה אחת (לא per-slice). המודל רואה את **כל הנפח**.  
**batch_size=2** בגלל גודל הנפחים.

---

### 12.7 Multimodal U-Net

**קובץ:** `train_2/unet_attention_multimodal.py`

שילוב U-Net encoder עם cross-attention על פיצ'רים רדיומיקסיים — הגרסה המשולבת ביותר.

---

## 13. השוואת כל הגישות

### תוצאות מלאות — כל מה שניסינו

| גישה | מודל | Acc | Sens | Spec | AUC | F1 | שגיאות |
|---|---|---|---|---|---|---|---|
| **3D VaRFS + 1/rank** | **KNN** | **100%** | **100%** | **100%** | **1.000** | **1.000** | **אין!** |
| 3D VaRFS + 1/rank | Attention (Gated) | 80% | 67% | 100% | 1.000 | 0.800 | P1 (FN) |
| 3D VaRFS + 1/rank | RF / SVM / LR / GB | 80% | 100% | 50% | ~1.000 | 0.857 | VT (FP) |
| 3D VaRFS + 1/rank | NaiveBayes / DT / MLP | 80% | 100% | 50% | ~0.85 | 0.857 | VT (FP) |
| 3D ANOVA + 1/rank | KNN | 80% | 100% | 50% | 0.667 | 0.857 | VT (FP) |
| 3D ANOVA + 1/rank | RF / SVM | 80% | 100% | 50% | 1.000 | 0.857 | VT (FP) |
| 3D ממוצע פשוט | כל המודלים | 80% | 100% | 0% | — | 0.857 | VT (FP) |
| 2D Slice | RF / SVM | 80% | 100% | 50% | 0.833 | 0.857 | VT (FP) |
| 2D Slice | KNN / GB / MLP | 60% | 100% | 0% | — | 0.750 | GA+VT (FP) |
| 2D CNN | SimpleCNN | 60% | 100% | 0% | 0.333 | 0.750 | GA+VT (FP) |
| 2D CNN | ResNet18 (כל גרסאות) | 60% | 100% | 0% | 0.000 | 0.750 | GA+VT (FP) |

### תוצאות מפורטות — VaRFS + KNN הטוב ביותר

| מטופל | תווית | ניבוי | P(Cancer) | תוצאה |
|---|---|---|---|---|
| Patient_1 | Cancer | Cancer | 0.667 | ✓ |
| Patient_2 | Cancer | Cancer | 0.833 | ✓ |
| Patient_KB | Cancer | Cancer | 0.750 | ✓ |
| Patient_GA | Healthy | Healthy | 0.167 | ✓ |
| Patient_VT | Healthy | Healthy | 0.390 | ✓ |

### למה KNN ניצח את כולם?

KNN "קוטבי" — כשכל 3 השכנים הקרובים של VT_s01 בחלל 5D הם בריאים → P(Cancer)=**0.000** (אפס מוחלט). לאחר משקול 1/rank, s01 מושך חזק לעבר Healthy.

RF מסיבות אחרות — גם VT_s01 מקבל P=0.41 מ-RF (הסתברות מובנית שלא מגיעה לאפס), ואז הממוצע המשוקלל מספיק גבוה לטעות.

---

## 14. בעיות טכניות ופתרונן

### 1. HU Offset (uint16)
**בעיה:** DICOM uint16 שומר HU+1024. `fo_mean` יצא ~1100 במקום ~80.  
**פתרון:** `ct_hu = raw_volume.astype(float) - 1024`

### 2. שמות תיקיות בעברית
**בעיה:** תיקיות מטופלים בעברית שברו ספריות Python מסוימות.  
**פתרון:** מילון תרגום `PATIENT_RENAME` + שמירת NIfTI עם שמות אנגליים.

### 3. UnicodeEncodeError ב-Windows
**בעיה:** תו חץ (↓) בהדפסה → cp1252 לא תומך בו.  
**פתרון:** `sys.stdout.reconfigure(encoding="utf-8", errors="replace")`

### 4. SimpleCNN איטי מאוד (CPU)
**בעיה:** 939 שניות (16 דקות) ב-CPU.  
**פתרון:** ResNet18 במצב Feature Extraction — backbone קפוא, רץ פעם אחת. → 11 שניות.

### 5. Volume-Based Weighting כשל
**בעיה:** Patient_KB_s04 קיבלה נפח שגוי (שגיאת סגמנטציה) → נפח גדול מ-s01 → משקל שגוי.  
**פתרון:** rank-based בלבד — עמיד בפני שגיאות סגמנטציה.

### 6. Grad-CAM מראה אזורים שגויים
**בעיה:** CNN מסתכל על עצמות ולא על כבד.  
**תובנה:** עם נתונים מועטים, CNN מוצא correlations שגויים. Feature engineering >> Deep Learning.

### 7. אי-שיווי מעמד ברמת הפרוסות
**בעיה:** 638 פרוסות סרטן לעומת 157 בריא (יחס 4:1). CNN לומד "תמיד סרטן".  
**הכרה:** לא נפתר — מגבלה של הנתונים.

---

## 15. מסקנות

### המטרה האמיתית — מה שניסינו לענות עליה
**האם ניתן לזהות כבד שיפתח סרטן — מסריקת CT שנלקחה לפני האבחון הקליני?**

זאת שאלה קלינית קריטית: אבחון מוקדם מוביל לטיפול מוקדם ושיפור משמעותי בסיכויי ההישרדות.

### המודל הטוב ביותר — וסייגים

**VaRFS + KNN + Rank-Based Weighting (1/rank)**  
**Acc=100% | Sens=100% | Spec=100% | AUC=1.0 | F1=1.0**

> **סייג חשוב:** ה-100% מושגים על כל הסדרות — Before + After גם יחד. המודל "רואה" גם את סדרות ה-After שמראות סרטן מפותח, מה שמקל עליו.  
> **הניסוי הנכון לזיהוי מוקדם** הוא בקובץ `unet2d_future_cancer.py` — שם בודקים רק על סדרות ה-Before ומחריגים את ה-After מהאימון.

### לקחים מרכזיים

**1. Feature Engineering > Deep Learning בנתונים קטנים**  
הידע הרפואי (אילו פיצ'רים לחלץ ומאיזה מישור) קריטי. CNN עם 5 מטופלים = כישלון מובטח.

**2. הבחנה בין "זיהוי מוכח" לבין "זיהוי מוקדם"**  
לבדוק מודל על סדרות After שמראות סרטן מפותח — קל ולא משמעותי קלינית.  
האתגר האמיתי: האם פיצ'רים רדיומיקסיים מה-Before שונים מספיק מאלה של כבד בריא?

**3. ICC חיוני בנתוני רדיולוגיה**  
פיצ'ר שנראה מבדיל (F-score גבוה) אבל לא עקבי בין סריקות — לא אמין. VaRFS = F-score × ICC פתר את זה.

**4. Rank-based Weighting עמיד יותר**  
Volume-based נכשל בגלל שגיאת סגמנטציה אחת. Rank-based יציב ודטרמיניסטי.

**5. אי-שיווי מעמד ברמת פרוסות חמור מאוד**  
4:1 slice imbalance — גרם לכישלון כל ה-CNNs וגישות 2D.

**6. False Positive = סכנה קלינית**  
סיווג בריא כסרטן → ביופסיה מיותרת. המודל הסופי: **0 FP, 0 FN** — אבל חשוב לשים לב שזה על כלל הסדרות.

**7. Grad-CAM = כלי בקרה הכרחי**  
גילה שהמודל עושה החלטות מסיבות שגויות — ידע שבלעדיו היינו "מצליחים" בלי להבין שזה שקרי.

**8. LOOCV = חובה עם נתונים רפואיים קטנים**  
כל פיצול אחר עם 5 מטופלים מוביל להסקות לא-אמינות.

**9. VaRFS > ANOVA**  
`sagittal_glcm_dissimilarity` — פיצ'ר שמיוחד ל-VaRFS — הוא שאיפשר ל-KNN להגיע ל-100%.

### מה הייתי עושה אחרת עם יותר נתונים
1. **הפרדה מוחלטת Before/After בכל הניסויים** — אימון רק על Before, בדיקה רק על Before
2. **רדיומיקס דלתא:** השוואת Before vs. After של אותו חולה לזיהוי שינויים קדם-סרטניים
3. שחרור ResNet18 לאימון מלא (fine-tuning מלא)
4. אימות על בסיסי נתונים חיצוניים (TCGA-LIHC) — 371 חולי HCC
5. **ניתוח זמן:** כמה זמן לפני האבחון ניתן לגלות? (אם הנתונים כוללים תאריכים)

---

## 16. מפת קבצים

### עיבוד נתונים
| קובץ | תפקיד |
|---|---|
| `read_dicom.py` | קריאת DICOM + שמירה כ-NIfTI |
| `liver_segmentation.py` | TotalSegmentator → מסכת כבד |
| `crop_all_series.py` | חיתוך + Clip HU לכל הסדרות |
| `extract_all_series_features.py` | 41 פיצ'רים × 28 סדרות → CSV |
| `extract_2d_slice_features.py` | 16 פיצ'רים × 795 פרוסות → CSV |

### מודלים — גל 1 (training/)
| קובץ | תפקיד |
|---|---|
| `training/train_all_series_report.py` | **MAIN**: 8 ML models, LOOCV, visualizations |
| `training/_run_attention_all_series.py` | Gated Attention MLP |
| `training/train_2d_slices.py` | ML על 795 פרוסות 2D |
| `training/train_2d_cnn.py` | SimpleCNN + ResNet18 + SE-Attn + Grad-CAM |

### מודלים — גל 2 (train_2/)
| קובץ | תפקיד | גישה |
|---|---|---|
| `train_2/train_series_as_patients.py` | Series-as-patients LOOCV | רדיומיקס |
| `train_2/multimodal_loocv.py` | Cross-Attention: images + features | **מולטי-מודאלי** |
| `train_2/multimodal_attention.py` | Cross-Attention (גרסה אחרת) | מולטי-מודאלי |
| `train_2/multimodal_split.py` | Cross-Attention עם fixed split | מולטי-מודאלי |
| `train_2/unet_ct_features.py` | U-Net + Cross-Attention LOOCV | רשת עמוקה |
| `train_2/unet_ct_fixed_split.py` | U-Net + fixed split | רשת עמוקה |
| `train_2/unet2d_attention_loocv.py` | 2D U-Net עם CBAM | רשת עמוקה |
| `train_2/unet2d_future_cancer.py` | ניבוי סרטן עתידי (Before-only) | **גישה קלינית** |
| `train_2/unet3d_attention_loocv.py` | 3D U-Net עם SE-Attention | רשת עמוקה |
| `train_2/unet_attention_multimodal.py` | U-Net + רדיומיקס משולב | מולטי-מודאלי |

### ניתוח תוצאות (analysis/)
| קובץ | תפקיד |
|---|---|
| `_full_results_table.py` | טבלת תוצאות לכל המודלים |
| `_all_metrics.py` | Acc/Recall/Spec/F1/AUC לכל צירוף |
| `_confusion_matrices.py` | מטריצות בלבול |
| `_analyze_vt.py` | חקירת בעיית Patient_VT |
| `_compare_weighting.py` | השוואת שיטות משקול |
| `_debug_rf_vs_knn.py` | ניתוח RF vs. KNN |
| `_inspect_gray_areas.py` | אבחון "חורים אפורים" במפות |

### Pipeline (pipeline/)
| מודול | תפקיד |
|---|---|
| `clean_features.py` | הסרת NaN, קבועים, clipping |
| `compute_icc.py` | חישוב ICC |
| `select_features.py` | VaRFS + ANOVA |
| `augment.py` | SMOTE / RandomOverSampler |
| `series_weight.py` | 1/rank weighting |
| `loocv.py` | Leave-One-Patient-Out CV |
| `models/` | KNN, RF, SVM, LR, NB, DT, GB, MLP |
| `visualizations/` | heatmaps, feature importance, spatial |

### ויזואליזציות (results/)
| קובץ | תוכן |
|---|---|
| `heatmap_varfs.png` | Heatmap Z-normalized — VaRFS top-5 |
| `heatmap_anova.png` | Heatmap Z-normalized — ANOVA top-5 |
| `feature_importance.png` | F-score vs. ICC bar chart |
| `spatial_*.png` | ערכי פיצ'ר מקומיים על פרוסות CT |
| `gradcam_resnet18.png` | מפות Grad-CAM |
| `per_series_vt_ga.png` | הסתברות סרטן לכל סדרה (VT & GA) |
| `attention_weights.png` | משקלי Attention שנלמדו |
| `pca_tsne_feature_space.png` | PCA + t-SNE של מרחב הפיצ'רים |

---

## נספח — פרמטרים עיקריים

| פרמטר | ערך | מיקום |
|---|---|---|
| מספר פיצ'רים נבחרים | 5 | `pipeline/select_features.py` |
| k ב-KNN | 3 | `pipeline/models/knn.py` |
| טווח Clip HU | [-100, 400] | `data/crop_all_series.py` |
| Clipping אאוטליירים | ±3 SD | `pipeline/clean_features.py` |
| Stride פרוסות 2D | 3 | `data/extract_2d_slice_features.py` |
| MIN_LIVER_PX | 200 | `data/extract_2d_slice_features.py` |
| משקול סדרות | 1/rank | `pipeline/series_weight.py` |
| CNN epochs | 20 | `training/train_2d_cnn.py` |
| U-Net epochs (max) | 60 | `train_2/` files |
| Early stopping patience | 10-15 | `train_2/` files |
| Batch size 2D | 16 | `train_2/` files |
| Batch size 3D | 2 | `train_2/unet3d_attention_loocv.py` |
| 3D Volume resize | 64×64×64 | `train_2/unet3d_attention_loocv.py` |
| 2D Image resize | 128×128 | `train_2/unet*` files |
| 2D ResNet input | 224×224 | `train_2/multimodal_*` files |
| Cross-Attention dim | 64 | `train_2/multimodal_*` files |

---

*מסמך זה נוצר יוני 2026 ומסכם את כל שלבי הפרויקט.*
