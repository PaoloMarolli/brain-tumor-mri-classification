# Brain Tumor MRI Classification

A PyTorch Deep Learning project for **4-class Brain Tumor MRI classification** built from scratch using a custom **5-Block VGG-Residual CNN**, achieving **89.67% Test Accuracy** and **0.8990 Macro-F1** on held-out scans and outperforming classical baselines (**AlexNet** and **GoogLeNet**).

**Authors:**
- **Paolo Marolli** (`5505077`) — [GitHub](https://github.com/PaoloMarolli)
- **Alessandro Castellani** (`5505183`)

**Companion Project:** [Chess Piece Classification & Material Advantage Estimation](https://github.com/PaoloMarolli/chess-piece-classification)

---

## 1. Problem & Dataset

Brain tumors are among the most aggressive neurological diseases, where rapid and accurate triage from Magnetic Resonance Imaging (MRI) is crucial for clinical treatment planning.

- **Source:** [Brain Tumor Classification (MRI) — Kaggle](https://www.kaggle.com/datasets/sartajbhuvaji/brain-tumor-classification-mri) (`3,264` raw MRI scans)
- **Shared Google Drive Archive:** [`archive_MRI.zip` in Progetto Deep Learning](https://drive.google.com/drive/folders/1dHaYljuDjCdI50VGcaHIfye_jtwQHEeB)
- **Target Classes (4):**
  - `glioma_tumor` — aggressive, infiltrative glial cell tumors
  - `meningioma_tumor` — slow-growing meningeal membrane tumors
  - `pituitary_tumor` — pituitary gland adenomas at the skull base
  - `no_tumor` — healthy brain scans without neoplastic lesions

---

## 2. Exploratory Analysis & Preprocessing Pipeline

Exploratory analysis revealed four main challenges in the raw MRI dataset:
1. **Exact Duplicates:** `237` duplicate scans (`~7.3%`) across folders, risking train/test leakage.
2. **Class Imbalance:** `no_tumor` represents only `11.63%` of unique scans (`352 / 3,027`).
3. **Extracranial Artifacts:** large black margins, text labels, and cursor artifacts around the skull.
4. **Heterogeneous Contrast, Resolution & Planes:** mixed Axial, Sagittal, and Coronal views.

### Preprocessing Steps
1. **MD5 Deduplication:** Removed `237` exact duplicate files, leaving **`3,027` unique MRI scans**.
2. **Brain Contour Isolation (`src/preprocessing.py`):** Converted images to grayscale, standardized intensity via `ImageOps.autocontrast`, applied Otsu binary thresholding (`cv2.THRESH_BINARY + cv2.THRESH_OTSU`), extracted the largest external contour bounding box to drop borders/labels, and resized every scan to **`1 × 224 × 224`**.
3. **Stratified Split (`random_state=67`):** Merged cleaned folders and created a stratified **70% / 15% / 15%** split (`2,118` train / `454` val / `455` test).
4. **Balanced Loss & Domain-Safe Augmentation:** Applied `RandomHorizontalFlip(p=0.5)` and `RandomRotation(degrees=10)` strictly on the training split, with inverse-frequency class weights computed on training targets only:

| Class | Train Count | Original % | Loss Weight | Weighted % |
| :--- | :---: | :---: | :---: | :---: |
| `glioma_tumor` | 631 | 29.80% | `0.839` | 25.00% |
| `meningioma_tumor` | 649 | 30.62% | `0.816` | 25.00% |
| `no_tumor` | 246 | 11.63% | `2.152` | 24.99% |
| `pituitary_tumor` | 592 | 27.95% | `0.894` | 24.99% |

<p align="center">
  <img src="assets/mri_raw_samples.png" alt="Raw MRI scans" width="48%" />
  <img src="assets/mri_cleaned_samples.png" alt="Cleaned MRI scans" width="48%" />
</p>
<p align="center"><em>Left: Raw MRI scans across scan angles and artifacts. Right: Autocontrast + Otsu contour-cropped 224×224 inputs.</em></p>

---

## 3. Model Architecture: 5-Block Custom VGG-Residual CNN

We built a lightweight CNN trained **100% from scratch** (`4,120,036` parameters) combining VGG-style double convolutions, `BatchNorm2d`, and `1×1` residual projection shortcuts (`VGGResidualBlock` in `src/models.py`):

```text
Input (B × 1 × 224 × 224)
  ├─ Block 1: VGGResidualBlock(  1 →  32, k=5) → [B,  32, 112, 112]
  ├─ Block 2: VGGResidualBlock( 32 →  64, k=5) → [B,  64,  56,  56]
  ├─ Block 3: VGGResidualBlock( 64 → 128, k=3) → [B, 128,  28,  28]
  ├─ Block 4: VGGResidualBlock(128 → 256, k=3) → [B, 256,  14,  14]
  ├─ Block 5: VGGResidualBlock(256 → 256, k=3) → [B, 256,   7,   7]
  └─ Flat Head: Flatten → Dropout(0.5) → Linear(12544, 128) → BN1d → ReLU → Dropout(0.3) → Linear(128, 4)
```

- **Why `5×5` → `3×3` kernels?** Larger `5×5` kernels in Blocks 1–2 capture global cranial/lesion contours; `3×3` kernels in deeper blocks capture fine texture.
- **Why `BatchNorm` + `1×1` Skip?** Stabilizes gradient flow and prevents dying ReLUs when training from scratch on ~2k training scans.
- **Why Flat Head over Global Average Pooling?** Preserving the `7×7` spatial grid (`88.5%` val vs. `63.0%` GAP at Epoch 30) retains spatial localization of small tumors.

---

## 4. Validation Tuning & Classical Benchmarks

All models were trained from scratch with Xavier uniform initialization, Adam optimizer, batch size `64`, and weighted `CrossEntropyLoss`:

### Head Selection & Hyperparameter Tuning (Epoch 30)

| Configuration | Train Loss | Train Acc | Val Acc | Selected |
| :--- | :---: | :---: | :---: | :---: |
| **Flat v1** (No Aug, `lr=1e-3`) | 0.043 | 98.7% | 88.5% | — |
| **Adaptive v1** (GAP, `lr=1e-3`) | 0.134 | 95.5% | 63.0% | — |
| **Flat v2** (+ Aug, `lr=1e-3`) | 0.167 | 93.9% | **87.2%** | **Yes** |
| **Flat v3** (+ Aug, `lr=5e-4`) | 0.089 | 96.6% | 88.3% | — |

### Classical CNN Benchmark (with Augmentation, Epoch 30)

| Model | Ep. 10 Val | Ep. 20 Val | Ep. 30 Train Loss | Ep. 30 Train Acc | Ep. 30 Val Acc |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Custom VGG-5 (Flat)** | **84.4%** | **85.9%** | **0.167** | **93.9%** | **87.2%** |
| **AlexNet** | 66.3% | 80.6% | 0.201 | 91.7% | 83.9% |
| **GoogLeNet** | 28.0% | 28.0% | 1.387 | 27.2% | 11.7% |

<p align="center">
  <img src="assets/mri_vgg5_training.svg" alt="VGG-5 MRI Training Curves" width="75%" />
</p>

---

## 5. Held-Out Test Set Results (`455` Scans)

- **Test Accuracy:** **`89.67%`**
- **Test Macro-F1:** **`0.8990`**

| Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| `glioma_tumor` | 0.981 | 0.779 | 0.869 | 136 |
| `meningioma_tumor` | 0.792 | 0.957 | 0.866 | 139 |
| `no_tumor` | 0.862 | 0.943 | 0.901 | 53 |
| `pituitary_tumor` | 0.983 | 0.937 | 0.960 | 127 |
| **Macro Avg / Total** | **0.905** | **0.904** | **0.899** | **455** |

<p align="center">
  <img src="assets/mri_confusion_matrix.svg" alt="MRI Test Set Confusion Matrix" width="65%" />
</p>

### Clinical Error Analysis
- **False Negatives (`8 / 402` tumors → `1.99%` FNR):** `3` Glioma, `4` Meningioma, and `1` Pituitary scan were predicted as `no_tumor`. Threshold calibration can flag borderline `no_tumor` probabilities for radiologist review.
- **Dominant Inter-Tumor Error (`26 / 47` total mistakes):** `26` Glioma scans were misclassified as Meningioma due to overlapping 2D tumor morphology across mixed scan planes, whereas the reverse (`Meningioma → Glioma`) happened only once.
- **Minority Class Sensitivity:** Weighting `no_tumor` (`2.152`) yielded **94.3% recall** (`50 / 53` healthy scans) with only `3` false alarms.

---

## 6. Repository Structure & Usage

```text
brain-tumor-mri-classification/
├── assets/                                  # Extracted plots & sample visualizations
├── notebooks/
│   └── Brain_Tumor_MRI_Classification.ipynb # Complete Colab notebook with saved outputs
├── src/
│   ├── __init__.py
│   ├── preprocessing.py                     # MD5 dedup, Otsu contour cleaning, splits & loaders
│   ├── models.py                            # VGGResidualBlock, VGG-5, AlexNet, GoogLeNet
│   ├── engine.py                            # Pure PyTorch training & evaluation loop
│   └── train.py                             # CLI entry point
├── requirements.txt
└── README.md
```

### Option A: Google Colab Notebook
Open [`notebooks/Brain_Tumor_MRI_Classification.ipynb`](notebooks/Brain_Tumor_MRI_Classification.ipynb) in Google Colab (T4 GPU recommended). Add a shortcut to the [shared Drive folder](https://drive.google.com/drive/folders/1dHaYljuDjCdI50VGcaHIfye_jtwQHEeB) in your `My Drive` as `Progetto Deep Learning` to run end-to-end without editing paths.

### Option B: Local CLI Execution
```bash
pip install -r requirements.txt

# Extract archive_MRI.zip into ./dataset_mri/archive_MRI, then run:
python -m src.train \
  --data-dir dataset_mri/archive_MRI \
  --cleaned-dir mri_cleaned \
  --model vgg5_flat \
  --epochs 30 \
  --lr 0.001 \
  --dedup
```
