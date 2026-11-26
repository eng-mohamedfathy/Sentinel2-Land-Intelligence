from pathlib import Path
import sys
import gc
import torch

PROJECT_ROOT = Path(__file__).resolve().parent

MODELS_DIR = PROJECT_ROOT / "models"
INFERENCE_DIR = PROJECT_ROOT / "inference"

sys.path.insert(0, str(INFERENCE_DIR))

from sentinel2_inference import load_deployment_model

model_files = sorted(MODELS_DIR.rglob("*.pth"))

passed = 0
failed = 0

print("Device: CPU")
print("=" * 60)

for model_path in model_files:

    try:
        model, metadata = load_deployment_model(
            str(model_path)
        )

        print(f"{model_path.parent.name}: LOADED SUCCESSFULLY")

        passed += 1

        del model, metadata

    except Exception as error:

        print(f"{model_path.parent.name}: FAILED")
        print(str(error))

        failed += 1

    gc.collect()

print("=" * 60)
print(f"Total models: {len(model_files)}")
print(f"Passed: {passed}")
print(f"Failed: {failed}")

if len(model_files) == 9 and passed == 9:
    print("LOCAL MODEL LOADING: PASSED")
else:
    print("LOCAL MODEL LOADING: FAILED")