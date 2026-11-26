# Sentinel-2 Land Intelligence Platform

### AI-Powered Land Cover Classification Using Satellite Imagery

![Python](https://img.shields.io/badge/Python-3.13-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep_Learning-EE4C2C)
![Streamlit](https://img.shields.io/badge/Streamlit-Web_Application-FF4B4B)
![Sentinel-2](https://img.shields.io/badge/Sentinel--2-Remote_Sensing-green)
![Version](https://img.shields.io/badge/Version-2.0-cyan)

## Project Overview

Sentinel-2 Land Intelligence is an AI-powered platform for
classifying land cover using satellite imagery.

The project combines deep learning, remote sensing, transfer
learning, explainable AI, and interactive data analytics.

It supports both European EuroSAT imagery and a custom
Egyptian Sentinel-2 dataset.

Developed as a graduation project for the Digital Egypt
Pioneers Initiative (DEPI), Group NHA-5-305.

## Live Demo

Public deployment is currently being prepared.

## Key Features

- Egyptian land cover classification.
- EuroSAT RGB classification.
- EuroSAT multispectral classification.
- Automatic model selection.
- RGB and 13-band satellite imagery support.
- ResNet50 and EfficientNet-B0 architectures.
- Transfer learning experiments.
- Class imbalance experiments.
- Grad-CAM explainability.
- Interactive analytics dashboard.
- Confusion matrices and learning curves.
- Top-three predictions.
- CSV prediction export.
- CPU-based inference.
- SHA-256 checkpoint integrity verification.

## Datasets

### EuroSAT

| Property | Value |
|---|---|
| Unique image patches | 27,000 |
| Classes | 10 |
| Original image size | 64 x 64 |
| Satellite | Sentinel-2 |
| RGB channels | 3 |
| Multispectral channels | 13 |
| Training samples | 18,900 |
| Validation samples | 4,050 |
| Test samples | 4,050 |

The RGB and multispectral datasets represent paired
observations of the same image patches.

### Egyptian Sentinel-2 Dataset

| Property | Value |
|---|---|
| Original images | 8,319 |
| Selected images | 7,817 |
| Classes | 4 |
| Training samples | 5,503 |
| Validation samples | 1,169 |
| Test samples | 1,145 |
| Unique satellite scenes | 23 |

#### Egyptian Class Distribution

| Class | Images |
|---|---:|
| Agricultural Land | 888 |
| Built-up Area | 347 |
| Desert | 5,929 |
| Water Bodies | 653 |
| Total | 7,817 |

Scene-based splitting was used to reduce spatial data
leakage between training, validation, and test sets.

## Data Preparation

- Dataset quality assessment.
- Image and metadata validation.
- Duplicate detection.
- Class mapping.
- Scene-based Egyptian dataset splitting.
- Image resizing and normalization.
- Training data augmentation.
- Class imbalance assessment.
- Weighted-loss experiments.

## Model Architectures

The experimental pipeline includes nine trained deep
learning models and one majority-class baseline.

| Experiment | Architecture | Initialization |
|---|---|---|
| U1 | ResNet50 RGB | ImageNet |
| U2 | EfficientNet-B0 RGB | ImageNet |
| U3 | ResNet50 Multispectral | ImageNet-based |
| E0 | Majority-class baseline | Training frequencies |
| E1 | ResNet50 | ImageNet |
| E2 | ResNet50 | EuroSAT U1 |
| E3 | EfficientNet-B0 | ImageNet |
| E4 | EfficientNet-B0 | EuroSAT U2 |
| E5_INET | Weighted ResNet50 | ImageNet |
| E5_EURO | Weighted ResNet50 | EuroSAT U1 |

## Experimental Results

### Selected Deployment Models

Full held-out test set evaluation:

| Model | Dataset | Test Samples | Accuracy | Macro F1 |
|---|---|---:|---:|---:|
| E1 | Egyptian RGB | 1,145 | 99.74% | 99.34% |
| U1 | EuroSAT RGB | 4,050 | 98.22% | 98.16% |
| U3 | EuroSAT Multispectral | 4,050 | 98.84% | 98.80% |

The Egyptian deployment model E1 was selected using
validation Macro F1.

Detailed experimental results are available in the
results directory.

## System Architecture

```mermaid
flowchart TD
    A[Satellite Image] --> B[Input Validation]
    B --> C[Classification System and Image Modality]
    C --> D[E1 Egyptian RGB]
    C --> E[U1 EuroSAT RGB]
    C --> F[U3 EuroSAT Multispectral]
    D --> G[Prediction Engine]
    E --> G
    F --> G
    G --> H[Classification Result]
    G --> I[Top Three Predictions]
    G --> J[Grad-CAM]
    G --> K[CSV Export]
```

## Automatic Model Selection

| Classification System | Input | Model |
|---|---|---|
| Egyptian Land Cover | RGB | E1 |
| EuroSAT Land Cover | RGB | U1 |
| EuroSAT Land Cover | Multispectral | U3 |

Users do not need to manually select a neural network.

## Web Application

The application contains three main pages:

### Classification

Upload satellite imagery, inspect predictions, view
model scores, generate Grad-CAM explanations, and
export classification results.

### Analytics Dashboard

Explore dataset distributions, experimental results,
confusion matrices, learning curves, transfer learning,
and class weighting comparisons.

### About

Review the project background, methodology, technologies,
dataset information, and scientific limitations.

## System Verification

| Verification | Result |
|---|---|
| Original checkpoint integrity | 9/9 passed |
| Original CPU checkpoint loading | 9/9 passed |
| Automated website tests | 7/7 passed |
| Selected held-out image files | 80/80 correctly classified |
| Matched EuroSAT RGB/MS pairs | 30 |
| Selected-pair prediction agreement | 100% |

The 80-image verification is a system integration test
using selected existing held-out samples. It does not
replace the full scientific test set evaluation.

## Technology Stack

- Python
- PyTorch
- Torchvision
- Streamlit
- Plotly
- NumPy
- Pandas
- Pillow
- Rasterio
- Google Colab
- Jupyter Notebook
- Git and GitHub

## Local Installation

Python 3.13 is recommended for the verified deployment
configuration.

```bash
git clone https://github.com/eng-mohamedfathy/Sentinel2-Land-Intelligence.git
cd Sentinel2-Land-Intelligence
python -m venv .venv
```

Activate the virtual environment on Windows:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install the application dependencies:

```bash
python -m pip install -r website/requirements.txt
```

Run the application from the repository root:

```bash
python -m streamlit run website/app.py
```

Open the local address displayed by Streamlit.

## Project Structure

```text
Sentinel2-Land-Intelligence/
|
|-- .streamlit/
|-- documentation/
|-- Final_Verification/
|-- inference/
|-- models/
|   |-- E1/
|   |-- U1/
|   |-- U3/
|-- notebooks/
|-- results/
|-- website/
|   |-- assets/
|   |-- services/
|   |-- tests/
|   |-- views/
|   |-- app.py
|   |-- requirements.txt
|-- README.md
|-- requirements.txt
|-- .gitignore
```

The public deployment includes three selected model
checkpoints. The other six trained checkpoints are
retained in the complete research archive.

## Training and Reproducibility

See:

- [Training Guide](documentation/TRAINING_GUIDE.md)
- [Experiment Plan](documentation/EXPERIMENT_PLAN.md)
- [Training Notebooks](notebooks/)
- [Evaluation Results](results/)
- [Final System Verification](Final_Verification/)

The complete Egyptian training dataset and training
resume checkpoints are not included in the deployment
repository.

## Scientific Limitations

- Egyptian reference labels were generated automatically
  and lack comprehensive human verification.
- The Egyptian dataset has substantial class imbalance.
- Minority classes have limited held-out test support.
- Model scores are not calibrated probabilities of correctness.
- Geographic and temporal generalization require further study.
- Selected-image demonstrations do not constitute independent
  external validation.
- Multispectral inputs require verified band ordering and scaling.

## Dataset References

- EuroSAT: https://github.com/phelber/EuroSAT
- EuroSAT Multispectral: https://zenodo.org/records/7711810
- Copernicus Sentinel-2: https://dataspace.copernicus.eu/

## Project Information

**Project:** Land Type Classification Using Sentinel-2 Satellite Imagery

**Program:** Digital Egypt Pioneers Initiative (DEPI)

**Group:** NHA-5-305

**Supervisor:** Eng. Eslam Elready

**Version:** 2.0

---

Developed for educational and research purposes.
