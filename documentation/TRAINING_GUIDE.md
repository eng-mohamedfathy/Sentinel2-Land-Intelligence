# Sentinel-2 land-cover classification

Open **Land_Type_Classification_Final_V2.ipynb** in Google Colab and select a GPU runtime. The notebook covers EuroSAT reproduction, Egyptian data audit and scene-based splitting, supervised transfer learning, held-out evaluation, Grad-CAM, and checkpoint-only deployment.

## Inputs

Place these supplied files in Google Drive, or change the paths in Phase 01.

| File | Default path under My Drive |
|---|---|
| Egyptian ZIP | Graduation_Project/Egyptian_Sentinel2_Dataset.zip |
| Approved scene split | Graduation_Project/Egyptian_Analysis/egyptian_optimized_metadata.csv |

The uploaded ZIP may have a numeric suffix. Rename it to match the configured path or enter its actual filename. The official EuroSAT RGB archive and ImageNet initialization weights download automatically. EuroSAT multispectral downloads from Zenodo, or can be supplied using `EUROSAT_MS_ZIP`. The multispectral download is approximately 2 GB and requires additional VM storage for extraction. Installing dependencies explicitly is generally unnecessary in Colab. For local Jupyter with Python 3.11 or newer, install matching PyTorch/Torchvision wheels for your platform, install the other entries in requirements.txt, and set writable local paths.

## Run from scratch or resume

1. Open the notebook, review Phase 01, and use **Restart session and run all**. Authorize Google Drive when prompted.
2. Keep the default automatic checkpoint behavior when the original model files are unavailable. EuroSAT runs train from ImageNet, save their validation-selected weights, and supply those weights to the configured Egyptian transfer comparisons.
3. After interruption, reconnect with a GPU, keep the same `RUN_ID` and training settings, and run from the beginning. Completed checkpoints reload and incomplete experiments resume from their last successfully saved epoch. A step interrupted within an epoch is repeated.
4. To use an available original file, set its experiment entry in `EXTERNAL_CHECKPOINTS`, select `load` in `CHECKPOINT_MODES`, and optionally set `EXPECTED_EXTERNAL_SHA256`. Transfer runs require a valid EuroSAT parent. Compatible legacy checkpoints without a split digest are explicitly identified as user-attested.
5. Choose a new `RUN_ID` before changing model settings for a fresh experiment. Use one Colab session per run ID. Keep `RUN_HELD_OUT_TEST=False` while tuning configurations.

The default executes U1, U2, U3, E0–E4 and two E5 weighted-loss arms. To stage the work, use `RUN_EGYPT=False` with selected `EUROSAT_RUNS` first, then restore the Egyptian selections with the same run ID. An Egyptian transfer selection automatically includes its required RGB parent. Optional IDs include U2_LEGACY, E5_SAMPLE_INET and E5_SAMPLE_EURO. The experiment plan lists all settings.

## Generated files

```text
Graduation_Project/
  Sentinel2_V2/
    runs/<RUN_ID>/
      eurosat_split.csv
      egypt_split.csv
      egypt_spatial_distances.csv
      eurosat_test_comparison.csv
      egypt_test_comparison.csv
      sentinel2_inference.py
      run_manifest.json
      <experiment>/
        resume_latest.pth
        <model>.pth
        <model>.pth.sha256.json
        training_history.csv
        test_predictions.csv
        test_metrics.json
        classification_report.json
        model_manifest.json
```

Reserve several GB of Drive space for training snapshots, deployment weights and temporary checkpoint writes. Epoch-level resume state contains optimizer and RNG data and is larger than the deployment checkpoint. Test files are generated when held-out evaluation is enabled. Historical source scores are shown in Phase 06. The final tables come from weights evaluated in the active run.

## Independent inference

Keep the exported module alongside an inference checkpoint and its SHA-256 sidecar. A website can load the model once and select RGB or TIFF preprocessing from the checkpoint contract.

```python
from sentinel2_inference import load_deployment_model, predict_file

model, metadata = load_deployment_model("best_resnet50_eurosat.pth")
result = predict_file(model, metadata, "sample.png")
print(result["prediction"], result["model_score"], result["top3"])
```

The optional local RGB preview requires Gradio and can be enabled with `LAUNCH_GRADIO_PREVIEW=True`.

An unnamed 13-band TIFF requires verified EuroSAT band order and value scaling. Use `assume_eurosat_tiff_order=True` only once the source is verified. Egyptian four-class models use RGB.
