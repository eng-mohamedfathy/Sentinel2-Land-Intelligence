"""Use the deployed ResNet layer and original input transforms for Grad-CAM."""

import numpy as np
from PIL import Image

from services.inference_service import inference_input
from services.model_service import ModelError, load_model
from services.project import MODELS, MS, PROJECT_ROOT

def gradient_map(model, tensor, target):
    import torch
    from torch.nn.functional import interpolate

    activations = []
    hook = model.layer4[-1].register_forward_hook(lambda _module, _input, output: activations.append(output))
    try:
        with torch.enable_grad():
            inputs = tensor.detach().requires_grad_(True)
            logit = model(inputs)[0, target]
            feature = activations[0]
            gradient, = torch.autograd.grad(logit, feature)
            weights = gradient.mean(dim=(-2, -1), keepdim=True)
            cam = (weights * feature).sum(1, keepdim=True).relu()
            cam = interpolate(cam, size=tensor.shape[-2:], mode="bilinear", align_corners=False)
        values = cam[0, 0].detach().cpu().numpy()
        extent = float(np.ptp(values))
        if not np.isfinite(values).all() or extent <= 1e-8:
            return None
        return (values - values.min()) / extent
    finally:
        hook.remove()

def explain(analysis, info, payload, confirmed=False, root=PROJECT_ROOT):
    spec = MODELS[analysis.experiment]
    with inference_input(payload, info, confirmed) as source:
        loaded = load_model(spec, root)
        if loaded.identity != analysis.checkpoint_identity:
            raise ModelError("The model changed. Analyze the image again to generate its explanation.")
        with loaded.lock:
            if info.modality == MS:
                tensor = loaded.module.deployment_ms_tensor(
                    source, loaded.metadata, allow_unnamed=not info.band_names_present
                )
            else:
                tensor = loaded.module.deployment_rgb_tensor(source, loaded.metadata)
            values = gradient_map(loaded.model, tensor, spec.classes.index(analysis.prediction.class_name))
    if values is None:
        return None
    preview = analysis.preview
    mask = Image.fromarray(np.round(values * 255).astype(np.uint8)).resize(preview.size, Image.Resampling.BILINEAR)
    magnitude = np.asarray(mask, dtype=np.float32) / 255
    alpha = (0.65 * magnitude)[..., None]
    warm = np.stack([np.full_like(magnitude, 255), 70 + 145 * magnitude, 40 + 30 * magnitude], axis=-1)
    blended = np.round(np.asarray(preview, dtype=np.float32) * (1 - alpha) + warm * alpha)
    return Image.fromarray(blended.astype(np.uint8))
