# Brain Tumor MRI Classification

4-class Brain Tumor MRI classification (`glioma_tumor`, `meningioma_tumor`, `no_tumor`, `pituitary_tumor`) in PyTorch using a custom 5-block VGG-Residual CNN trained from scratch and benchmarked against AlexNet and GoogLeNet. Full EDA, preprocessing, experiments, plots, and error analysis are contained in the notebook.

**Authors:** Paolo Marolli, Alessandro Castellani

## Dataset

Downloaded automatically from [Kaggle](https://www.kaggle.com/datasets/sartajbhuvaji/brain-tumor-classification-mri) via `kagglehub` (no API key required).

## Structure

- `notebooks/Brain_Tumor_MRI_Classification.ipynb` — standalone notebook with saved outputs
- `src/` — modular PyTorch code (`preprocessing.py`, `models.py`, `engine.py`, `train.py`)

## Usage

**Notebook:** Open `notebooks/Brain_Tumor_MRI_Classification.ipynb` directly in VS Code or JupyterLab and run all cells.

**CLI:**
```bash
pip install -r requirements.txt
python -m src.train --dedup
```
