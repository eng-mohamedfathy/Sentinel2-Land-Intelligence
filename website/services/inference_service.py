import csv
import io
import math
from contextlib import contextmanager
from dataclasses import dataclass

import numpy as np
from PIL import Image

from services.inputs import ImageInputError, rgb_image, tiff_file
from services.model_service import load_model, route_model
from services.project import MS, PROJECT_ROOT, label_name

@dataclass(frozen=True)
class Prediction:
    class_name: str
    score: float
    top: tuple
    inference_ms: float

@dataclass(frozen=True)
class Analysis:
    experiment: str
    checkpoint_identity: str
    prediction: Prediction
    preview: Image.Image
    input_size: int
    normalization: str

def validated_prediction(raw, classes):
    top = tuple((item["class_name"], float(item["score"])) for item in raw["top3"])
    winner, score, time = raw["prediction"], float(raw["model_score"]), float(raw["inference_ms"])
    if (len(top) != 3 or len({name for name, _ in top}) != 3
            or top[0] != (winner, score) or not math.isfinite(time) or time < 0
            or any(name not in classes or not 0 <= value <= 1 for name, value in top)
            or any(a[1] < b[1] for a, b in zip(top, top[1:])) or sum(value for _, value in top) > 1.000001):
        raise ValueError("The original inference module returned invalid scores.")
    return Prediction(winner, score, top, time)

@contextmanager
def inference_input(payload, info, confirmed):
    if info.modality == MS:
        if not confirmed:
            raise ImageInputError("Confirm the 13-band source and raw digital value encoding before analysis.")
        with tiff_file(payload) as path:
            yield path
    else:
        yield rgb_image(payload, info.format)

def multispectral_preview(loaded, source, unnamed):
    order = loaded.metadata["band_order"]
    data, valid = loaded.module.read_ms(source, order, allow_unnamed=unnamed)
    rgb_indices = [order.index(name) for name in ("B04", "B03", "B02")]
    rgb, mask = data[rgb_indices], valid[rgb_indices]
    if not mask.any():
        raise ImageInputError("The red, green and blue bands contain no valid preview pixels.")
    low, high = np.percentile(rgb[mask], [2, 98])
    stretched = np.clip((rgb - low) / max(high - low, 1.0), 0, 1)
    pixels = np.where(mask, stretched, 0).transpose(1, 2, 0)
    return Image.fromarray(np.round(pixels * 255).astype(np.uint8))

def analyze(system, info, payload, confirmed=False, root=PROJECT_ROOT):
    spec = route_model(system, info.modality)
    with inference_input(payload, info, confirmed) as source:
        loaded = load_model(spec, root)
        unnamed = info.modality == MS and not info.band_names_present
        with loaded.lock:
            output = loaded.module.predict_file(
                loaded.model, loaded.metadata, source, assume_eurosat_tiff_order=unnamed
            )
            preview = multispectral_preview(loaded, source, unnamed) if info.modality == MS else source
        prediction = validated_prediction(output, spec.classes)
    normalization = "Checkpoint-specific per-band normalization" if info.modality == MS else "ImageNet RGB normalization"
    return Analysis(spec.experiment, loaded.identity, prediction, preview, loaded.metadata["image_size"], normalization)

def prediction_csv(analysis, info, system):
    out = io.StringIO(newline="")
    writer = csv.writer(out)
    writer.writerow(["classification_system", "input_file", "format", "width", "height",
                     "channels", "model", "predicted_class", "class_label", "model_score",
                     "inference_ms", "rank", "class", "rank_score"])
    name = info.filename
    if name.lstrip().startswith(("=", "+", "-", "@")) or name.startswith(("\t", "\r", "\n")):
        name = "'" + name
    winner = analysis.prediction
    for rank, (class_name, score) in enumerate(winner.top, start=1):
        writer.writerow([system, name, info.format, info.width, info.height, info.channels,
                         analysis.experiment, winner.class_name, label_name(winner.class_name),
                         repr(winner.score), repr(winner.inference_ms), rank, class_name, repr(score)])
    return out.getvalue().encode("utf-8-sig")
