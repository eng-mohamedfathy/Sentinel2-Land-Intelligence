from pathlib import Path
from datetime import datetime
import sys
import gc
import hashlib
import pandas as pd
import torch

from sklearn.metrics import accuracy_score, f1_score

PROJECT_ROOT = Path(__file__).resolve().parent
MODELS_DIR = PROJECT_ROOT / "models"
IMAGES_DIR = PROJECT_ROOT / "Website_Test_Images"

sys.path.insert(0, str(PROJECT_ROOT / "inference"))

from sentinel2_inference import load_deployment_model, predict_file

TEST_CONFIG = {
    "Egyptian_RGB": {
        "model": "E1",
        "checkpoint": "egypt_resnet50_imagenet.pth",
        "expected_count": 20,
        "multispectral": False
    },
    "EuroSAT_RGB": {
        "model": "U1",
        "checkpoint": "best_resnet50_eurosat.pth",
        "expected_count": 30,
        "multispectral": False
    },
    "EuroSAT_Multispectral": {
        "model": "U3",
        "checkpoint": "best_resnet50_eurosat_multispectral.pth",
        "expected_count": 30,
        "multispectral": True
    }
}

metadata = pd.read_csv(IMAGES_DIR / "sample_metadata.csv")

assert len(metadata) == 80
assert not metadata["file_path"].duplicated().any()
assert metadata["split"].eq("test").all()

records = []
summary = []

print("=" * 80)
print("SENTINEL-2 FINAL SYSTEM TEST")
print("Device: CPU")
print("=" * 80)

for dataset_name, config in TEST_CONFIG.items():

    checkpoint_path = (
        MODELS_DIR
        / config["model"]
        / config["checkpoint"]
    )

    model, model_metadata = load_deployment_model(
        str(checkpoint_path)
    )

    model.eval()

    samples = metadata[
        metadata["dataset"] == dataset_name
    ]

    assert len(samples) == config["expected_count"]

    dataset_records = []

    print(f"\nDataset: {dataset_name}")
    print(f"Model: {config['model']}")
    print("-" * 80)

    for row in samples.itertuples(index=False):

        image_path = IMAGES_DIR / row.file_path

        with image_path.open("rb") as file:
            actual_hash = hashlib.file_digest(
                file, "sha256"
            ).hexdigest()

        assert actual_hash == row.sha256, (
            f"Image integrity mismatch: {image_path}"
        )

        result = predict_file(
            model,
            model_metadata,
            str(image_path),
            assume_eurosat_tiff_order=config["multispectral"]
        )

        true_class = row.class_name
        predicted_class = result["prediction"]
        model_score = float(result["model_score"])

        correct = true_class == predicted_class

        record = {
            "dataset": dataset_name,
            "model": config["model"],
            "sample_id": row.sample_id,
            "file_path": row.file_path,
            "true_class": true_class,
            "predicted_class": predicted_class,
            "model_score": model_score,
            "inference_ms": result["inference_ms"],
            "correct": correct
        }

        dataset_records.append(record)
        records.append(record)

        status = "CORRECT" if correct else "INCORRECT"

        print(
            f"{true_class:22} | "
            f"{predicted_class:22} | "
            f"{model_score:.2%} | {status}"
        )

    frame = pd.DataFrame(dataset_records)

    accuracy = accuracy_score(
        frame["true_class"],
        frame["predicted_class"]
    )

    macro_f1 = f1_score(
        frame["true_class"],
        frame["predicted_class"],
        labels=model_metadata["class_names"],
        average="macro",
        zero_division=0
    )

    summary.append({
        "dataset": dataset_name,
        "model": config["model"],
        "images": len(frame),
        "correct": int(frame["correct"].sum()),
        "incorrect": int((~frame["correct"]).sum()),
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "median_inference_ms": frame["inference_ms"].median()
    })

    del model
    del model_metadata

    gc.collect()

results_df = pd.DataFrame(records)
summary_df = pd.DataFrame(summary)

assert len(results_df) == 80

rgb_results = results_df[
    results_df["dataset"] == "EuroSAT_RGB"
]

ms_results = results_df[
    results_df["dataset"] == "EuroSAT_Multispectral"
]

agreement_df = rgb_results[
    ["sample_id", "true_class", "predicted_class", "model_score"]
].merge(
    ms_results[
        ["sample_id", "true_class", "predicted_class", "model_score"]
    ],
    on="sample_id",
    validate="one_to_one",
    suffixes=("_rgb", "_ms")
)

assert len(agreement_df) == 30

assert (
    agreement_df["true_class_rgb"]
    == agreement_df["true_class_ms"]
).all()

agreement_df["prediction_agreement"] = (
    agreement_df["predicted_class_rgb"]
    == agreement_df["predicted_class_ms"]
)

agreement = agreement_df["prediction_agreement"].mean()

timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")

REPORT_DIR = (
    PROJECT_ROOT
    / "Final_Verification"
    / timestamp
)

REPORT_DIR.mkdir(parents=True, exist_ok=False)

results_df.to_csv(
    REPORT_DIR / "final_predictions.csv",
    index=False,
    mode="x"
)

summary_df.to_csv(
    REPORT_DIR / "final_test_summary.csv",
    index=False,
    mode="x"
)

agreement_df.to_csv(
    REPORT_DIR / "rgb_multispectral_agreement.csv",
    index=False,
    mode="x"
)

print("\n" + "=" * 80)
print("FINAL TEST SUMMARY")
print("=" * 80)

print(summary_df.to_string(index=False))

print("\nTotal images processed:", len(results_df))
print("Matched EuroSAT pairs:", len(agreement_df))
print(f"RGB-MS prediction agreement: {agreement:.2%}")

print("\nReports saved to:")
print(REPORT_DIR)

print("\nFINAL SYSTEM INFERENCE TEST: COMPLETED")