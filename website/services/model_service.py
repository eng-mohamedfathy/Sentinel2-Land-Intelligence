"""Load only named local deployment checkpoints through the original adapter."""

import importlib.util
import json
import logging
import re
from dataclasses import dataclass
from hashlib import file_digest
from threading import RLock

import streamlit as st

from services.project import BAND_ORDER, MODELS, PROJECT_ROOT, ROUTES

LOGGER = logging.getLogger(__name__)

class ModelError(RuntimeError):
    pass

@dataclass
class LoadedModel:
    model: object
    metadata: dict
    module: object
    lock: RLock
    identity: str

def route_model(system, modality):
    experiment = ROUTES.get((system, modality))
    if experiment is None:
        raise ModelError("Egyptian Land Cover supports RGB imagery. Use a rendered RGB patch for this system.")
    return MODELS[experiment]

def stat_key(path):
    status = path.stat()
    return (status.st_size, status.st_mtime_ns, status.st_ctime_ns)

def project_artifacts(spec, root):
    project = root.resolve()
    model_path = spec.path(project)
    sidecar = model_path.with_name(model_path.name + ".sha256.json")
    module_path = project / "inference" / "sentinel2_inference.py"
    for item in (model_path, sidecar, module_path):
        if not item.is_file() or not item.resolve().is_relative_to(project):
            raise ModelError(f"Missing project file: {item.relative_to(project).as_posix()}.")
    return model_path, sidecar, module_path

@st.cache_resource(max_entries=1, show_spinner=False)
def cached_model(experiment, root, checkpoint_key, sidecar_key, module_key):
    spec = MODELS[experiment]
    model_path, sidecar, module_path = project_artifacts(spec, root)
    try:
        import torch

        torch.set_num_threads(min(torch.get_num_threads(), 4))
        expected = json.loads(sidecar.read_text(encoding="utf-8"))["sha256"]
        if not re.fullmatch(r"[a-f0-9]{64}", expected):
            raise ValueError("Malformed SHA-256 digest.")
        # The original loader verifies this digest, then loads with weights_only=True.
        module_spec = importlib.util.spec_from_file_location("_project_sentinel2_inference", module_path)
        if module_spec is None or module_spec.loader is None:
            raise ValueError("Inference module cannot be imported.")
        module = importlib.util.module_from_spec(module_spec)
        code = compile(module_path.read_bytes(), str(module_path), "exec")
        exec(code, module.__dict__)
        if not callable(getattr(module, "predict_file", None)):
            raise ValueError("The inference module has no predict_file function.")
        model, metadata = module.load_deployment_model(model_path, map_device="cpu", expected_sha256=expected)
        if (metadata.get("experiment") != experiment or metadata.get("architecture") != spec.architecture
                or metadata.get("dataset") != spec.dataset or metadata.get("input_channels") != spec.channels
                or tuple(metadata.get("class_names", ())) != spec.classes):
            raise ValueError("Checkpoint identity, architecture or class ordering differs from the V2 release.")
        if spec.channels == 13 and tuple(metadata.get("band_order", ())) != BAND_ORDER:
            raise ValueError("Checkpoint does not declare the verified EuroSAT band ordering.")
        # Keep the inference metadata while releasing the duplicate CPU state dict.
        metadata = {name: value for name, value in metadata.items() if name != "model_state_dict"}
        with module_path.open("rb") as source:
            module_digest = file_digest(source, "sha256").hexdigest()
        return LoadedModel(model, metadata, module, RLock(), f"{expected}:{module_digest}")
    except Exception as error:
        LOGGER.exception("Could not load project checkpoint %s", experiment)
        raise ModelError(
            f"The {experiment} model could not be loaded. Check the checkpoint, its SHA-256 sidecar "
            "and the original inference module, then run the local integration tests."
        ) from error

def load_model(spec, root=PROJECT_ROOT):
    paths = project_artifacts(spec, root)
    return cached_model(spec.experiment, root.resolve(), *(stat_key(item) for item in paths))
