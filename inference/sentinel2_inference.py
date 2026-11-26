"""Independent Sentinel-2 inference with compatible EuroSAT checkpoint fields."""

import hashlib
import json
import re
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F
from torchvision import models, transforms

ARCH_CHANNELS = {"resnet50": 3, "efficientnet_b0": 3, "resnet50_multispectral": 13}

def replace_head(model, architecture, classes):
    if architecture == "efficientnet_b0":
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, classes)
    else:
        model.fc = nn.Linear(model.fc.in_features, classes)

def create_model(architecture, classes, imagenet=False):
    if architecture not in ARCH_CHANNELS:
        raise ValueError(f"Unsupported architecture: {architecture}")
    if architecture == "efficientnet_b0":
        model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT if imagenet else None)
    else:
        weights = models.ResNet50_Weights.IMAGENET1K_V2 if imagenet else None
        model = models.resnet50(weights=weights)
        if architecture == "resnet50_multispectral":
            old = model.conv1
            model.conv1 = nn.Conv2d(13, old.out_channels, old.kernel_size, old.stride,
                                    old.padding, bias=False)
            if imagenet:
                with torch.no_grad():
                    mean = old.weight.mean(dim=1, keepdim=True)
                    model.conv1.weight.copy_(mean.repeat(1, 13, 1, 1) * (3.0 / 13.0))
    replace_head(model, architecture, classes)
    return model

def checkpoint_digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

def checkpoint_metadata(path, expected_sha256=None):
    path = Path(path)
    sidecar = path.with_name(path.name + ".sha256.json")
    if sidecar.is_file():
        digest = json.loads(sidecar.read_text())["sha256"]
        if expected_sha256 and digest != expected_sha256:
            raise ValueError("Checkpoint sidecar and supplied SHA-256 differ.")
        expected_sha256 = digest
    if expected_sha256 and checkpoint_digest(path) != expected_sha256:
        raise ValueError(f"Checkpoint SHA-256 does not match: {path.name}")
    saved = torch.load(path, map_location="cpu", weights_only=True)
    required = {"model_state_dict", "class_names", "architecture", "input_channels", "image_size"}
    if not required.issubset(saved):
        raise ValueError(f"Missing checkpoint fields: {sorted(required - set(saved))}")
    classes = list(saved["class_names"])
    if len(classes) not in (4, 10) or len(set(classes)) != len(classes):
        raise ValueError("Expected four unique Egyptian classes or ten unique EuroSAT classes.")
    if saved.get("class_to_idx", dict(zip(classes, range(len(classes))))) != dict(zip(classes, range(len(classes)))):
        raise ValueError("Checkpoint class mapping differs from its class order.")
    channels = int(saved["input_channels"])
    if channels != ARCH_CHANNELS.get(saved["architecture"]) or int(saved["image_size"]) < 1:
        raise ValueError("Checkpoint channel count or input size is incompatible.")
    if channels == 13 and (len(saved.get("band_order", ())) != 13 or len(set(saved["band_order"])) != 13):
        raise ValueError("Multispectral checkpoint has incomplete band metadata.")
    normalization(saved)
    return saved

def normalization(saved):
    channels = int(saved["input_channels"])
    mean_key, std_key = ("imagenet_mean", "imagenet_std") if channels == 3 else (
        "normalization_mean", "normalization_std"
    )
    mean, std = np.asarray(saved.get(mean_key), dtype=np.float32), np.asarray(saved.get(std_key), dtype=np.float32)
    if mean.shape != (channels,) or std.shape != (channels,) or (
        not np.isfinite(mean).all() or not np.isfinite(std).all() or (std <= 0).any()
    ):
        raise ValueError("Missing or invalid checkpoint normalization parameters.")
    return mean, std

def load_deployment_model(checkpoint_path, map_device="cpu", expected_sha256=None):
    saved = checkpoint_metadata(checkpoint_path, expected_sha256)
    model = create_model(saved["architecture"], len(saved["class_names"]))
    model.load_state_dict(saved["model_state_dict"], strict=True)
    return model.to(map_device).eval(), saved

def rgb_transform(size, mean, std, augment=False):
    pipeline = [transforms.Resize((size, size))]
    if augment:
        pipeline.extend([transforms.RandomHorizontalFlip(), transforms.RandomVerticalFlip(),
                         transforms.RandomRotation(15)])
    pipeline.extend([transforms.ToTensor(), transforms.Normalize(mean, std)])
    return transforms.Compose(pipeline)

def deployment_rgb_tensor(image, saved):
    if int(saved["input_channels"]) != 3:
        raise ValueError("RGB input requires a three-channel checkpoint.")
    if isinstance(image, Image.Image):
        source = image.convert("RGB")
    else:
        with Image.open(image) as opened:
            if opened.format == "TIFF" and opened.mode != "RGB":
                raise ValueError("Use a rendered RGB image with the RGB checkpoint.")
            source = opened.convert("RGB")
    mean, std = normalization(saved)
    return rgb_transform(int(saved["image_size"]), mean, std)(source).unsqueeze(0)

def read_ms(path, band_order, allow_unnamed=False):
    import rasterio

    with rasterio.open(path) as src:
        if src.count != len(band_order):
            raise ValueError(f"Expected {len(band_order)} bands, got {src.count}: {path}")
        data = src.read(out_dtype="float32")
        masks = src.read_masks()
        nodata = list(src.nodatavals)
        descriptions = src.descriptions

    described = [re.search(r"\bB(?:0[1-9]|1[0-2]|8A)\b", (desc or "").upper()) for desc in descriptions]
    if all(described):
        names = [item.group() for item in described]
        if set(names) != set(band_order):
            raise ValueError(f"Band descriptions differ from the expected bands: {names}")
        indices = [names.index(band) for band in band_order]
        data, masks, nodata = data[indices], masks[indices], [nodata[i] for i in indices]
    elif any(descriptions) or not allow_unnamed:
        raise ValueError("TIFF band descriptions are unverified. Confirm the official order explicitly.")

    valid = np.isfinite(data) & (masks > 0)
    for i, value in enumerate(nodata):
        if value is not None and np.isfinite(value):
            valid[i] &= data[i] != value
    valid &= ~np.all(data == 0, axis=0)[None]
    return data, valid

def ms_tensor(data, valid, mean, std, size):
    mean = np.asarray(mean, dtype=np.float32)[:, None, None]
    std = np.asarray(std, dtype=np.float32)[:, None, None]
    normalized = (np.where(valid, data, mean) - mean) / std
    tensor = torch.from_numpy(np.ascontiguousarray(normalized, dtype=np.float32)).unsqueeze(0)
    return F.interpolate(tensor, size=(size, size), mode="bilinear", align_corners=False)

def deployment_ms_tensor(tiff_path, saved, allow_unnamed=True):
    if int(saved["input_channels"]) != 13:
        raise ValueError("Multispectral input requires a 13-channel checkpoint.")
    mean, std = normalization(saved)
    data, valid = read_ms(tiff_path, saved["band_order"], allow_unnamed)
    if not valid.any():
        raise ValueError("The TIFF contains no valid pixels.")
    return ms_tensor(data, valid, mean, std, int(saved["image_size"]))

def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)

def deployment_predict(model, saved, input_tensor, top_k=3):
    channels, size = int(saved["input_channels"]), int(saved["image_size"])
    if tuple(input_tensor.shape) != (1, channels, size, size) or not torch.isfinite(input_tensor).all():
        raise ValueError(f"Expected one finite tensor shaped (1, {channels}, {size}, {size}).")
    if top_k < 1:
        raise ValueError("top_k must be positive.")
    device = next(model.parameters()).device
    inputs = input_tensor.to(device)
    synchronize(device)
    start = time.perf_counter()
    with torch.inference_mode():
        logits = model(inputs)
    synchronize(device)
    latency = 1000 * (time.perf_counter() - start)
    scores = logits.softmax(dim=1)[0].cpu()
    if not torch.isfinite(scores).all():
        raise ValueError("Model produced nonfinite scores.")
    values, indices = scores.topk(min(top_k, len(saved["class_names"])))
    items = [{"class_name": saved["class_names"][i], "score": s}
             for s, i in zip(values.tolist(), indices.tolist())]
    return {"prediction": items[0]["class_name"], "model_score": items[0]["score"],
            "top3": items, "inference_ms": latency}

def predict_file(model, saved, image, assume_eurosat_tiff_order=False):
    tensor = (deployment_rgb_tensor(image, saved) if saved["input_channels"] == 3
              else deployment_ms_tensor(image, saved, allow_unnamed=assume_eurosat_tiff_order))
    return deployment_predict(model, saved, tensor)
