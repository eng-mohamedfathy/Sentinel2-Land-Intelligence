from pathlib import Path
import sys
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

PROJECT_ROOT = Path(__file__).resolve().parent

MODELS_DIR = PROJECT_ROOT / "models"
INFERENCE_DIR = PROJECT_ROOT / "inference"
TEST_DIR = PROJECT_ROOT / "test_samples"

sys.path.insert(0, str(INFERENCE_DIR))

from sentinel2_inference import load_deployment_model, predict_file

model_path = MODELS_DIR / "E1" / "egypt_resnet50_imagenet.pth"

model, metadata = load_deployment_model(str(model_path))

print("Egyptian ResNet50 loaded successfully.")
print("=" * 80)

results = []

image_files = sorted(TEST_DIR.rglob("*.png"))

assert len(image_files) == 20, "Expected 20 test images."

for image_path in image_files:

    true_class = image_path.parent.name

    result = predict_file(
        model,
        metadata,
        str(image_path)
    )

    predicted_class = result["prediction"]

    correct = true_class == predicted_class

    results.append({
        "image": image_path.name,
        "true_class": true_class,
        "predicted_class": predicted_class,
        "model_score": round(result["model_score"] * 100, 2),
        "correct": correct
    })

    print(
        f"{true_class:20} | "
        f"{predicted_class:20} | "
        f"{result['model_score']:.2%} | "
        f"{'CORRECT' if correct else 'INCORRECT'}"
    )

results_df = pd.DataFrame(results)

accuracy = accuracy_score(
    results_df["true_class"],
    results_df["predicted_class"]
)

macro_f1 = f1_score(
    results_df["true_class"],
    results_df["predicted_class"],
    average="macro"
)

print("=" * 80)
print(f"Total images: {len(results_df)}")
print(f"Correct predictions: {results_df['correct'].sum()}")
print(f"Incorrect predictions: {(~results_df['correct']).sum()}")
print(f"Accuracy: {accuracy:.2%}")
print(f"Macro F1: {macro_f1:.2%}")