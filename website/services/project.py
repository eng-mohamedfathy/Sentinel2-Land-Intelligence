from dataclasses import dataclass
from pathlib import Path

WEBSITE = Path(__file__).resolve().parents[1]
PROJECT_ROOT = WEBSITE.parent
RESULTS_DIR = PROJECT_ROOT / "results"
INFERENCE_FILE = PROJECT_ROOT / "inference" / "sentinel2_inference.py"
SAMPLES_DIR = PROJECT_ROOT / "test_samples"
EGYPT = "Egyptian Land Cover"
EURO = "EuroSAT Land Cover"
RGB = "RGB"
MS = "Multispectral"
EGYPT_CLASSES = ("AgriculturalLand", "BuiltUp", "Desert", "WaterBodies")
EURO_CLASSES = (
    "AnnualCrop", "Forest", "HerbaceousVegetation", "Highway", "Industrial",
    "Pasture", "PermanentCrop", "Residential", "River", "SeaLake",
)
BAND_ORDER = ("B01", "B02", "B03", "B04", "B05", "B06", "B07", "B08",
              "B09", "B10", "B11", "B12", "B8A")
CLASS_INFO = {
    "AgriculturalLand": ("Agricultural Land", "Land used for growing crops or maintaining agricultural fields.", "#71D29E"),
    "BuiltUp": ("Built-up Area", "Developed land dominated by buildings, roads or other built surfaces.", "#C4A3FB"),
    "Desert": ("Desert", "Dry land dominated by exposed sand, rock or soil with sparse vegetation.", "#F5BA75"),
    "WaterBodies": ("Water Bodies", "Land cover dominated by open water such as lakes, reservoirs or rivers.", "#6ABFF8"),
    "AnnualCrop": ("Annual Crop", "Fields cropped on a seasonal or annual cycle.", "#71D29E"),
    "Forest": ("Forest", "Land dominated by tree canopy.", "#66B888"),
    "HerbaceousVegetation": ("Herbaceous Vegetation", "Land covered mainly by non-woody plants.", "#A6DF92"),
    "Highway": ("Highway", "A major roadway and its immediate surroundings.", "#C4A3FB"),
    "Industrial": ("Industrial Area", "Land dominated by industrial buildings or infrastructure.", "#A99AF4"),
    "Pasture": ("Pasture", "Grass-covered land typically used for grazing.", "#CDCF75"),
    "PermanentCrop": ("Permanent Crop", "Land with long-lived crops such as orchards or vineyards.", "#42C8B8"),
    "Residential": ("Residential Area", "Land dominated by housing and nearby streets.", "#E8A6DB"),
    "River": ("River", "A flowing inland waterway and its immediate surroundings.", "#61D4F1"),
    "SeaLake": ("Sea or Lake", "An expanse of open water classified within the EuroSAT sea/lake category.", "#84ADF8"),
}

@dataclass(frozen=True)
class ModelSpec:
    experiment: str
    dataset: str
    architecture: str
    title: str
    filename: str
    initialization: str = "ImageNet"
    weighted: bool = False

    @property
    def system(self):
        return EGYPT if self.dataset.startswith("Egyptian") else EURO

    @property
    def classes(self):
        return EGYPT_CLASSES if self.system == EGYPT else EURO_CLASSES

    @property
    def channels(self):
        return 13 if self.architecture == "resnet50_multispectral" else 3

    def path(self, root=PROJECT_ROOT):
        return root / "models" / self.experiment / self.filename

MODELS = {spec.experiment: spec for spec in (
    ModelSpec("U1", "EuroSAT RGB", "resnet50", "ResNet50 RGB", "best_resnet50_eurosat.pth"),
    ModelSpec("U2", "EuroSAT RGB", "efficientnet_b0", "EfficientNet-B0 RGB", "best_efficientnet_b0_eurosat_two_blocks.pth"),
    ModelSpec("U3", "EuroSAT Multispectral", "resnet50_multispectral", "ResNet50 Multispectral", "best_resnet50_eurosat_multispectral.pth"),
    ModelSpec("E1", "Egyptian Sentinel-2 RGB", "resnet50", "ResNet50", "egypt_resnet50_imagenet.pth"),
    ModelSpec("E2", "Egyptian Sentinel-2 RGB", "resnet50", "ResNet50", "egypt_resnet50_eurosat_finetuned.pth", "EuroSAT U1"),
    ModelSpec("E3", "Egyptian Sentinel-2 RGB", "efficientnet_b0", "EfficientNet-B0", "egypt_efficientnet_imagenet.pth"),
    ModelSpec("E4", "Egyptian Sentinel-2 RGB", "efficientnet_b0", "EfficientNet-B0", "egypt_efficientnet_eurosat_finetuned.pth", "EuroSAT U2"),
    ModelSpec("E5_INET", "Egyptian Sentinel-2 RGB", "resnet50", "ResNet50", "egypt_resnet50_imagenet_weighted.pth", weighted=True),
    ModelSpec("E5_EURO", "Egyptian Sentinel-2 RGB", "resnet50", "ResNet50", "egypt_resnet50_eurosat_weighted.pth", "EuroSAT U1", True),
)}
ROUTES = {(EGYPT, RGB): "E1", (EURO, RGB): "U1", (EURO, MS): "U3"}

def label_name(class_name):
    return CLASS_INFO[class_name][0]
