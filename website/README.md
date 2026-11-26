# Sentinel-2 Land Intelligence Platform

A local Streamlit application for satellite patch classification and evaluation
review. Classification is the landing page. The Analytics Dashboard contains
data, performance and research sections. About provides project attribution and
scientific limitations.

## Install and start on Windows

1. Extract the ZIP into the existing project root so it places `app.py` at
   `<project>/website/app.py`. The project root should already contain `.venv/`,
   `models/`, `inference/`, `results/` and `test_samples/`.
2. In the VS Code PowerShell terminal, run these commands from the project root.

   ```powershell
   .\.venv\Scripts\python.exe -m pip install -r website\requirements.txt
   .\website\run_website.bat
   ```

   The PowerShell launcher is `.\website\run_website.ps1`. Use the BAT launcher
   if local script execution policy restricts PowerShell scripts. Both launchers
   check dependencies and use the existing virtual environment. Streamlit and
   Plotly are the website additions.

3. Open the local URL printed by Streamlit, normally
   [http://127.0.0.1:8501](http://127.0.0.1:8501).

To start the app manually, run from the project root.

```powershell
Set-Location .\website
..\.venv\Scripts\python.exe -m streamlit run app.py
```

Starting from `website/` also reads its `.streamlit/config.toml`. Python
3.11+ and the original project packages are expected. The app was tested on
CPU and is designed to use the existing Windows Python 3.13 project environment.

## Classify an image

Choose **Egyptian Land Cover** or **EuroSAT Land Cover**. Select an uploaded
image or a labeled project sample, then press **Analyze Image**. The result
shows a preview, class, Model Score, top three and downloadable CSV. Expand
**Advanced Details** to request an explanation using Grad-CAM.

| Classification system | Input | Automatically selected model |
|---|---|---|
| Egyptian Land Cover | Rendered RGB | E1 · ResNet50 ImageNet |
| EuroSAT Land Cover | Rendered RGB | U1 · ResNet50 RGB |
| EuroSAT Land Cover | Compatible 13-band TIFF | U3 · ResNet50 Multispectral |

E1 follows the project's validation Macro F1 selection. The classification
system is chosen by the user because a rendered image alone does not reliably
establish its geographic origin.

### Supported input

- PNG, JPEG and TIFF containing a single rendered 8-bit RGB image with
  three channels. Maximum width and height are 4,096 pixels each.
- A EuroSAT-compatible 13-band unsigned 16-bit TIFF with raw digital
  values, verifiable Sentinel-2 band names or confirmed original
  EuroSAT order, and maximum width and height of 1,024 pixels each.
  Users confirm that the TIFF uses the required raw digital encoding.
  Explicit TIFF scale/offset metadata must be consistent with the
  unchanged raw DN preprocessing. The website does not rescale band values
  for inference.
- The upload limit is 20 MB. Multispectral previews use red B04,
  green B03 and blue B02 with a display-only percentile stretch.
- Labeled samples are discovered by original class folder name under
  `test_samples/`. For example, `test_samples/WaterBodies/example.png`.
  Unlabeled files and absent classes are skipped.

## Project resources

Keep the original module at `inference/sentinel2_inference.py`. Each
checkpoint below must have its matching `.pth.sha256.json` sidecar with
a `sha256` field. The application uses the original loader and inference
functions, checks model identity, and caches at most one active model.

| Folder under `models/` | Deployment checkpoint |
|---|---|
| U1 | best_resnet50_eurosat.pth |
| U2 | best_efficientnet_b0_eurosat_two_blocks.pth |
| U3 | best_resnet50_eurosat_multispectral.pth |
| E1 | egypt_resnet50_imagenet.pth |
| E2 | egypt_resnet50_eurosat_finetuned.pth |
| E3 | egypt_efficientnet_imagenet.pth |
| E4 | egypt_efficientnet_eurosat_finetuned.pth |
| E5_INET | egypt_resnet50_imagenet_weighted.pth |
| E5_EURO | egypt_resnet50_eurosat_weighted.pth |

The dashboard reads recognized exports directly under `results/` or
`results/v2_001/`. It recognizes the EuroSAT and Egyptian split and comparison
CSVs, the Egyptian validation and controlled-comparison CSVs, and each
experiment's `test_predictions.csv`, `classification_report.json` and
`training_history.csv`. Exact full confusion matrices are drawn from the
prediction export or from the notebook when its complete error counts are
available. Without the full export for other models, the dashboard shows
the executed notebook's most frequent errors. Optional patch locations are
plotted when `egyptian_optimized_metadata.csv` has the approved rows and
numeric geographic coordinates.

`assets/notebook_evidence.json` is an attributed, compact set of displayed
V2 evidence extracted from the two supplied executed notebooks. It makes
the verified results available when local export files are missing. Local
exports validated against the run take precedence. Historical baseline
figures are labeled separately. The header image is a display crop of
the River example from the V2 notebook's EuroSAT training-patch figure.

## Source layout

- `app.py` defines navigation.
- `views/` contains Classification, Analytics, About and chart styling.
- `services/` handles project paths, validation, model loading, inference,
  explainability and read-only analytics.
- `assets/` contains styles, the illustrative image and attributed notebook evidence.
- `tests/` contains automated tests and real-model integration checks.

## Test your local installation

From the project root, run:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s website/tests -v
.\.venv\Scripts\python.exe website/tests/check_local_models.py --grad-cam
```

The integration script checks all nine models and runs a prediction on the
first labeled Egyptian project sample when available. Supply
`--egypt-rgb <path>`, `--eurosat-rgb <path>` or `--eurosat-ms <path>`
to use particular files. For the multispectral check, add
`--confirm-eurosat-dn` after verifying its source, band ordering and encoding.
The script prints skipped sample-dependent checks explicitly.

## Troubleshooting and scientific limits

- If the launcher cannot find the virtual environment, check that
  `website/` and `.venv/` are siblings inside the project root.
- If a trained model fails to load, check the expected filename and its
  original sidecar, then run the integration script.
- If a supported TIFF is rejected, check its content type, band count,
  band names, dtype and scaling metadata.
- The Egyptian dataset has substantial class imbalance. Its reference labels
  were generated automatically and geographic and temporal generalization
  require independent evaluation. Reported test scores apply to the evaluated
  splits. Model scores are uncalibrated, and Grad-CAM illustrates spatial
  attribution for one prediction.
