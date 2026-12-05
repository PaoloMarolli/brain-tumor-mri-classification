# Brain Tumor MRI Classification

4-class Brain Tumor MRI classification (`glioma_tumor`, `meningioma_tumor`, `no_tumor`, `pituitary_tumor`) in PyTorch using a custom 5-block VGG-Residual CNN trained from scratch and benchmarked against AlexNet and GoogLeNet. Full EDA, preprocessing, experiments, plots, and error analysis are contained in the notebook.

**Authors:** Paolo Marolli, Alessandro Castellani

## Dataset

- **Kaggle:** [Brain Tumor Classification (MRI)](https://www.kaggle.com/datasets/sartajbhuvaji/brain-tumor-classification-mri)
- **Google Drive:** [`archive_MRI.zip` in Progetto Deep Learning](https://drive.google.com/drive/folders/1dHaYljuDjCdI50VGcaHIfye_jtwQHEeB)

## Structure

- `notebooks/Brain_Tumor_MRI_Classification.ipynb` — standalone Colab notebook with saved outputs
- `src/` — modular PyTorch code (`preprocessing.py`, `models.py`, `engine.py`, `train.py`)

## Usage

**Colab:** Open `notebooks/Brain_Tumor_MRI_Classification.ipynb` and add a shortcut to the shared Drive folder in `My Drive` named `Progetto Deep Learning`.

**CLI:**
```bash
pip install -r requirements.txt
python -m src.train --data-dir dataset_mri/archive_MRI --dedup
```
