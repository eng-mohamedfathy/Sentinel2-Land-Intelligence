"""Read V2 run exports without changing any project files."""

import json
from dataclasses import dataclass

import numpy as np
import pandas as pd
import streamlit as st

from services.model_service import stat_key
from services.project import EGYPT_CLASSES, EURO_CLASSES, MODELS, RESULTS_DIR, WEBSITE

METRICS = {
    "test_accuracy": "Accuracy", "balanced_accuracy": "Balanced Accuracy",
    "macro_precision": "Macro Precision", "macro_recall": "Macro Recall", "macro_f1": "Macro F1",
}
METRIC_COLUMNS = ("experiment", "test_samples", *METRICS)
RESOURCE_COLUMNS = ("checkpoint_mib", "inference_median_ms", "training_seconds")
SELECTION_COLUMNS = ("experiment", "validation_macro_f1", "validation_loss")
COMPARISON_COLUMNS = ("comparison", "reference", "variant", "delta_test_macro_f1_pp",
                      "delta_AgriculturalLand_recall_pp", "delta_BuiltUp_recall_pp", "delta_WaterBodies_recall_pp")
HISTORY_COLUMNS = ("epoch", "train_loss", "val_loss", "val_macro_f1")
RUN = "v2_001"

@dataclass
class Artifact:
    frame: pd.DataFrame
    source: str
    notice: str = ""

@st.cache_data(show_spinner=False)
def notebook_evidence():
    return json.loads((WEBSITE / "assets/notebook_evidence.json").read_text(encoding="utf-8"))

@st.cache_data(show_spinner=False, max_entries=48)
def read_table(path, fingerprint):
    if path.suffix == ".json":
        return json.loads(path.read_text(encoding="utf-8"))
    return pd.read_csv(path)

def local_artifact(name, root):
    for folder in (root, root / RUN):
        candidate = folder / name
        if candidate.is_file() and candidate.resolve().is_relative_to(root.resolve()):
            return candidate
    return None

def load_artifact(name, fallback, validator, root):
    location = local_artifact(name, root)
    if location is None:
        return Artifact(fallback, "Executed notebook" if not fallback.empty else "Unavailable")
    try:
        return Artifact(validator(read_table(location, stat_key(location))), "Local V2 export")
    except (OSError, TypeError, ValueError, KeyError, OverflowError):
        return Artifact(fallback, "Executed notebook" if not fallback.empty else "Unavailable",
                        f"Could not verify {name}. Check that the file belongs to the completed V2 run.")

def numeric_columns(frame, required):
    frame = frame.copy()
    for column in required:
        frame[column] = pd.to_numeric(frame[column], errors="raise")
    if not np.isfinite(frame[list(required)].to_numpy(dtype=float)).all():
        raise ValueError("Missing or nonfinite numeric entries.")
    return frame

def between(frame, fields, minimum, maximum):
    if not frame[list(fields)].apply(lambda column: column.between(minimum, maximum)).all().all():
        raise ValueError("A value is outside the expected range.")
    return frame

def match_reference(file, fallback, keys, metrics):
    if file.empty or file.duplicated(list(keys)).any():
        raise ValueError("Missing or duplicate experiment rows.")
    merged = file.merge(fallback, on=list(keys), suffixes=("", "_source"), validate="one_to_one")
    if len(merged) != len(fallback) or len(merged) != len(file):
        raise ValueError("Export IDs differ from the V2 reference.")
    for metric in metrics:
        if not np.allclose(merged[metric], merged[f"{metric}_source"], rtol=0, atol=0.000001):
            raise ValueError(f"{metric} does not match the verified V2 run.")
    return file

def comparison_metrics(dataset, root=RESULTS_DIR):
    key = "egypt" if dataset == "Egyptian" else "eurosat"
    ids = ["E0", *(key for key in MODELS if key.startswith("E"))] if dataset == "Egyptian" else ["U1", "U2", "U3"]
    fallback = pd.DataFrame(notebook_evidence()["metrics"]).query("experiment in @ids").reset_index(drop=True)
    fields = METRIC_COLUMNS[1:]

    def validate(frame):
        frame = between(numeric_columns(frame, fields), METRICS, 0, 1)
        match_reference(frame, fallback, ("experiment",), fields)
        for name in RESOURCE_COLUMNS:
            frame[name] = pd.to_numeric(frame[name], errors="raise") if name in frame else np.nan
            if frame[name].lt(0).any() or np.isinf(frame[name]).any():
                raise ValueError(f"Invalid measurement: {name}")
        return frame[[*METRIC_COLUMNS, *RESOURCE_COLUMNS]].set_index("experiment").loc[ids].reset_index()

    return load_artifact(f"{key}_test_comparison.csv", fallback, validate, root)

def research_table(section, root=RESULTS_DIR):
    is_selection = section == "selection"
    name, fields = ("egypt_validation_selection.csv", SELECTION_COLUMNS) if is_selection else (
        "egypt_controlled_comparisons.csv", COMPARISON_COLUMNS)
    fallback = pd.DataFrame(notebook_evidence()[section])
    index_size = 1 if is_selection else 3

    def validate(frame):
        frame = numeric_columns(frame[list(fields)], fields[index_size:])
        return match_reference(frame, fallback, fields[:index_size], fields[index_size:])

    return load_artifact(name, fallback, validate, root)

def per_class(experiment, root=RESULTS_DIR):
    fallback = pd.DataFrame(notebook_evidence()["per_class"][experiment])
    fields = ("precision", "recall", "f1-score", "support")

    def validate(data):
        frame = pd.DataFrame.from_dict({c: data[c] for c in fallback["class"]}, orient="index")
        frame = frame.rename_axis("class").reset_index()
        frame = numeric_columns(frame, fields)
        return match_reference(frame, fallback, ("class",), fields)
    return load_artifact(f"{experiment}/classification_report.json", fallback, validate, root)

def learning_history(experiment, root=RESULTS_DIR):
    fallback = pd.DataFrame(notebook_evidence()["history"].get(experiment, []))

    def validate(frame):
        frame = numeric_columns(frame[list(HISTORY_COLUMNS)], HISTORY_COLUMNS).sort_values("epoch")
        if frame.empty or list(frame.epoch) != list(range(1, len(frame) + 1)) or frame[["train_loss", "val_loss"]].lt(0).any().any():
            raise ValueError("Training epochs or losses are invalid.")
        between(frame, ["val_macro_f1"], 0, 1)
        if not fallback.empty:
            overlap = frame.merge(fallback, on="epoch", suffixes=("", "_rounded"))
            if len(overlap) != len(fallback) or any(
                not np.allclose(overlap[c], overlap[f"{c}_rounded"], atol=0.000051, rtol=0)
                for c in HISTORY_COLUMNS[1:]
            ):
                raise ValueError("Training history differs from the notebook trace.")
        return frame
    return load_artifact(f"{experiment}/training_history.csv", fallback, validate, root)

def confusion_matrix(experiment, root=RESULTS_DIR):
    report = pd.DataFrame(notebook_evidence()["per_class"][experiment]).set_index("class")
    names = list(report.index)
    support = report.support.to_numpy(dtype=int)
    fallback = exact_matrix_from_notebook(experiment, names, support, report.recall)
    total = sum(support)

    def validate(frame):
        frame = frame[["sample_id", "true_label", "predicted_label"]]
        if len(frame) != total or frame.sample_id.isna().any() or not frame.sample_id.is_unique:
            raise ValueError("Unexpected prediction sample count or duplicate sample IDs.")
        array = numeric_columns(frame, ("true_label", "predicted_label"))[["true_label", "predicted_label"]].to_numpy()
        if (array < 0).any() or (array >= len(names)).any() or (array != array.astype(int)).any():
            raise ValueError("Invalid prediction label indices.")
        matrix = np.zeros((len(names), len(names)), dtype=int)
        np.add.at(matrix, tuple(array.T.astype(int)), 1)
        if not np.array_equal(matrix.sum(1), support) or not np.allclose(matrix.diagonal() / support, report.recall, atol=0.000001):
            raise ValueError("Saved predictions do not agree with the verified class support and recall.")
        predicted = matrix.sum(0)
        precision = np.divide(matrix.diagonal(), predicted, out=np.zeros(len(names)), where=predicted > 0)
        if not np.allclose(precision, report.precision, atol=0.000001):
            raise ValueError("Saved predictions do not agree with the per-class precision.")
        return pd.DataFrame(matrix, index=names, columns=names)

    return load_artifact(f"{experiment}/test_predictions.csv", fallback, validate, root)

def exact_matrix_from_notebook(experiment, names, support, recall):
    diagonal = np.rint(support * recall.to_numpy()).astype(int)
    matrix = np.diag(diagonal)
    if experiment == "E0":
        matrix[:, names.index("Desert")] = support
        return pd.DataFrame(matrix, index=names, columns=names)
    errors = notebook_evidence()["errors"].get(experiment, [])
    for row in errors:
        matrix[names.index(row["True class"]), names.index(row["Predicted class"])] += row["Count"]
    # The notebook prints up to eight error pairs. Accept only complete tables.
    if np.array_equal(matrix.sum(axis=1), support):
        return pd.DataFrame(matrix, index=names, columns=names)
    return pd.DataFrame()

def dataset_split(dataset, root=RESULTS_DIR):
    classes = EGYPT_CLASSES if dataset == "Egyptian" else EURO_CLASSES
    fallback = pd.DataFrame.from_dict(notebook_evidence()["splits"][dataset], orient="index")
    mode = "egypt" if dataset == "Egyptian" else "eurosat"

    def validate(frame):
        if not frame.sample_id.is_unique or frame.sample_id.isna().any():
            raise ValueError("Duplicate or missing sample identifiers.")
        mapping = dict(enumerate(classes))
        labels = frame.label.map(mapping)
        if labels.isna().any() or set(frame["split"]) != set(fallback.index):
            raise ValueError("Unknown class ID or split.")
        counts = pd.crosstab(frame["split"], labels).loc[fallback.index, list(classes)]
        if not np.array_equal(counts, fallback[list(classes)]):
            raise ValueError("Unexpected V2 dataset totals.")
        if dataset == "Egyptian":
            if frame.scene_id.isna().any() or frame.groupby("scene_id")["split"].nunique().gt(1).any():
                raise ValueError("Missing scene or scene overlap across splits.")
            scenes = frame.groupby("split").scene_id.nunique().reindex(fallback.index)
            if not np.array_equal(scenes, fallback.scenes):
                raise ValueError("Unexpected V2 scene totals.")
            counts = counts.assign(total=counts.sum(axis=1), scenes=scenes)
        return counts

    return load_artifact(f"{mode}_split.csv", fallback, validate, root)

def egypt_coordinates(root=RESULTS_DIR):
    def validate(frame):
        if "optimized_split" in frame:
            frame = frame[frame.optimized_split.isin(["train", "validation", "test"])]
        fields = ["longitude", "latitude"]
        frame = numeric_columns(frame[["egyptian_class", *fields]], fields)
        between(frame, ["longitude"], -180, 180)
        between(frame, ["latitude"], -90, 90)
        if len(frame) != 7817 or set(frame.egyptian_class) != set(EGYPT_CLASSES):
            raise ValueError("Coordinate metadata does not cover the V2 selected patches.")
        return frame
    return load_artifact("egyptian_optimized_metadata.csv", pd.DataFrame(), validate, root)
