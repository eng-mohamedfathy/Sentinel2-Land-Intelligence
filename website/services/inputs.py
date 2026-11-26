"""Validate imagery before calling the trusted project's deployment module."""

import io
import re
import tempfile
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, UnidentifiedImageError

from services.project import BAND_ORDER, EGYPT, EGYPT_CLASSES, EURO_CLASSES, MS, RGB

MAX_UPLOAD_MIB = 20
MAX_UPLOAD_BYTES = MAX_UPLOAD_MIB * 1024**2
EXTENSIONS = {"png": "PNG", "jpg": "JPEG", "jpeg": "JPEG", "tif": "TIFF", "tiff": "TIFF"}
TIFF_HEADERS = (b"II*\x00", b"MM\x00*", b"II+\x00", b"MM\x00+")
BAND_PATTERN = re.compile(r"\bB(?:0[1-9]|1[0-2]|8A)\b")

class ImageInputError(ValueError):
    pass

@dataclass(frozen=True)
class ImageInfo:
    filename: str
    format: str
    width: int
    height: int
    channels: int
    modality: str
    band_names_present: bool = False

@dataclass(frozen=True)
class Sample:
    name: str
    path: Path
    label: str

@contextmanager
def tiff_file(payload):
    # A private directory and fixed filename keep paths independent of uploads.
    with tempfile.TemporaryDirectory(prefix="sentinel2_") as folder:
        path = Path(folder) / "input.tif"
        path.write_bytes(payload)
        yield path

def image_size(width, height, modality):
    edge = 1024 if modality == MS else 4096
    if not 0 < width <= edge or not 0 < height <= edge:
        raise ImageInputError(f"Upload a patch no larger than {edge} × {edge} pixels for this input type.")

def inspect_tiff(payload):
    import rasterio
    from rasterio.errors import RasterioIOError

    try:
        with tiff_file(payload) as path, rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_PAM_ENABLED="NO"):
            with rasterio.open(path, driver="GTiff") as source:
                width, height = source.width, source.height
                if source.count == 3:
                    image_size(width, height, RGB)
                    interpretation = tuple(value.name for value in source.colorinterp)
                    if source.dtypes != ("uint8",) * 3 or interpretation != ("red", "green", "blue"):
                        raise ImageInputError("Use a rendered 8-bit RGB TIFF with red, green and blue channels.")
                    return width, height, RGB, False
                if source.count != 13:
                    raise ImageInputError(
                        f"This TIFF has {source.count} bands. Upload a rendered RGB image or a compatible 13-band TIFF."
                    )
                image_size(width, height, MS)
                if source.dtypes != ("uint16",) * 13:
                    raise ImageInputError("The 13-band model expects unsigned 16-bit EuroSAT-style digital values.")
                if any(offset != 0 for offset in source.offsets) or any(
                    not np.isclose(scale, 1.0, atol=0.0) and not np.isclose(scale, 0.0001, atol=0.0)
                    for scale in source.scales
                ) or len(set(source.scales)) != 1:
                    raise ImageInputError("The TIFF has an incompatible scale or offset for the EuroSAT model.")
                descriptions = source.descriptions
                named = [BAND_PATTERN.findall((description or "").upper()) for description in descriptions]
                if any(descriptions) and (
                    any(len(names) != 1 for names in named) or {names[0] for names in named} != set(BAND_ORDER)
                ):
                    raise ImageInputError("Band descriptions must identify all 13 Sentinel-2 bands exactly once.")
                return width, height, MS, all(named)
    except (RasterioIOError, OSError, ValueError) as error:
        if isinstance(error, ImageInputError):
            raise
        raise ImageInputError("This TIFF could not be read. Check that the file is complete and valid.") from error

def rgb_image(payload, expected_format):
    try:
        with Image.open(io.BytesIO(payload)) as image:
            if image.format != expected_format:
                raise ImageInputError("The file contents do not match its extension.")
            image_size(*image.size, RGB)
            if image.mode != "RGB" or getattr(image, "n_frames", 1) != 1:
                raise ImageInputError("Upload a single image with three RGB channels.")
            image.load()
            return image.copy()
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError, ValueError) as error:
        if isinstance(error, ImageInputError):
            raise
        raise ImageInputError("This image could not be read. Check that the file is complete and valid.") from error

def inspect_image(filename, payload):
    if not payload or len(payload) > MAX_UPLOAD_BYTES:
        raise ImageInputError(f"Choose a non-empty image up to {MAX_UPLOAD_MIB} MB.")
    name = Path(filename.replace("\\", "/")).name
    fmt = EXTENSIONS.get(name.rsplit(".", 1)[-1].lower()) if "." in name else None
    if fmt is None:
        raise ImageInputError("Upload a PNG, JPEG or TIFF image.")
    modality, named = RGB, False
    if fmt == "TIFF":
        if payload[:4] not in TIFF_HEADERS:
            raise ImageInputError("The file contents do not match a TIFF file.")
        width, height, modality, named = inspect_tiff(payload)
    if modality == RGB:
        image = rgb_image(payload, fmt)
        width, height = image.size
    return ImageInfo(name, fmt, width, height, 3 if modality == RGB else 13, modality, named)

def find_samples(directory, system):
    classes = EGYPT_CLASSES if system == EGYPT else EURO_CLASSES
    root = directory.resolve()
    samples = []
    for path in sorted(directory.rglob("*")):
        if (path.parent.name in classes and path.is_file() and path.resolve().is_relative_to(root)
                and path.suffix[1:].lower() in EXTENSIONS and path.stat().st_size <= MAX_UPLOAD_BYTES):
            samples.append(Sample(path.name, path, path.parent.name))
    return samples
