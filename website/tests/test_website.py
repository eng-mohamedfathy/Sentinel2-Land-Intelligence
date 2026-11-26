"""Run with python -m unittest discover -s website/tests -v from the project root."""

import csv
import io
import tempfile
import unittest
from pathlib import Path
from sys import path as sys_path

sys_path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from PIL import Image
from rasterio.io import MemoryFile
from rasterio.transform import from_origin
from streamlit.testing.v1 import AppTest

from services.analytics_service import comparison_metrics, confusion_matrix, dataset_split, learning_history, notebook_evidence
from services.inference_service import Analysis, prediction_csv, validated_prediction
from services.inputs import ImageInputError, find_samples, inspect_image
from services.model_service import ModelError, project_artifacts, route_model
from services.project import BAND_ORDER, EGYPT, EGYPT_CLASSES, EURO, MS, RGB, WEBSITE

def rgb_bytes(mode="RGB", fmt="PNG"):
    buffer = io.BytesIO()
    Image.new(mode, (12, 18)).save(buffer, format=fmt)
    return buffer.getvalue()

def tiff_bytes(bands, descriptions=(), dtype="uint16", scale=None):
    with MemoryFile() as memory:
        with memory.open(driver="GTiff", width=10, height=11, count=bands, dtype=dtype,
                         transform=from_origin(20, 30, 1, 1)) as raster:
            raster.write(np.ones((bands, 11, 10), dtype=dtype))
            for index, description in enumerate(descriptions, 1):
                raster.set_band_description(index, description)
            if scale is not None:
                raster.scales = [scale] * bands
        return memory.read()

class InputsAndRoutes(unittest.TestCase):
    def test_automatic_routes(self):
        self.assertEqual(route_model(EGYPT, RGB).experiment, "E1")
        self.assertEqual(route_model(EURO, RGB).experiment, "U1")
        self.assertEqual(route_model(EURO, MS).experiment, "U3")
        with self.assertRaises(ModelError):
            route_model(EGYPT, MS)

    def test_rgb_formats_and_invalid_input(self):
        for ext, fmt in (("png", "PNG"), ("jpg", "JPEG"), ("tif", "TIFF")):
            with self.subTest(ext=ext):
                value = inspect_image(f"patch.{ext}", rgb_bytes(fmt=fmt))
                self.assertEqual((value.width, value.height, value.channels), (12, 18, 3))
        for name, payload in (("data.png", b""), ("data.png", b"broken"), ("data.gif", rgb_bytes()),
                              ("fake.jpg", rgb_bytes()), ("alpha.png", rgb_bytes("RGBA")),
                              ("data.png", bytes(21 * 1024**2))):
            with self.assertRaises(ImageInputError, msg=name):
                inspect_image(name, payload)

    def test_multispectral_validation(self):
        self.assertFalse(inspect_image("raw.tiff", tiff_bytes(13)).band_names_present)
        self.assertTrue(inspect_image("named.tiff", tiff_bytes(13, BAND_ORDER[::-1])).band_names_present)
        for raster in (tiff_bytes(12), tiff_bytes(13, BAND_ORDER[:-1]),
                       tiff_bytes(13, BAND_ORDER[:-1] + ("B01",)),
                       tiff_bytes(13, dtype="float32"), tiff_bytes(13, scale=0.01)):
            with self.assertRaises(ImageInputError):
                inspect_image("invalid.tif", raster)

    def test_project_paths_and_samples(self):
        with tempfile.TemporaryDirectory(prefix="sentinel2 with spaces ") as tmp:
            root = Path(tmp)
            spec = route_model(EGYPT, RGB)
            with self.assertRaisesRegex(ModelError, "models/E1"):
                project_artifacts(spec, root)
            self.assertEqual(spec.path(root), root / "models" / "E1" / spec.filename)
            sample_dir = root / "test_samples" / "AgriculturalLand"
            sample_dir.mkdir(parents=True)
            (sample_dir / "a.png").write_bytes(rgb_bytes())
            self.assertEqual(find_samples(root / "test_samples", EGYPT)[0].label, "AgriculturalLand")
            self.assertEqual(find_samples(root / "test_samples", EURO), [])

    def test_csv_and_model_score_validation(self):
        raw = dict(prediction="Desert", model_score=0.8, inference_ms=12,
                   top3=[dict(class_name=name, score=score)
                         for name, score in [("Desert", .8), ("BuiltUp", .15), ("WaterBodies", .03)]])
        prediction = validated_prediction(raw, EGYPT_CLASSES)
        output = Analysis("E1", "test", prediction, Image.new("RGB", (2, 2)), 224, "RGB")
        info = inspect_image("=sample.png", rgb_bytes())
        rows = list(csv.DictReader(io.StringIO(prediction_csv(output, info, EGYPT).decode("utf-8-sig"))))
        self.assertEqual(len(rows), 3)
        self.assertEqual((rows[0]["model"], rows[0]["model_score"], rows[0]["input_file"]), ("E1", "0.8", "'=sample.png"))
        raw["top3"][0]["score"] = float("nan")
        with self.assertRaises(ValueError):
            validated_prediction(raw, EGYPT_CLASSES)

class AnalyticsAndPages(unittest.TestCase):
    def test_fallback_and_validated_local_metrics(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            eg = comparison_metrics("Egyptian", root)
            euro = comparison_metrics("EuroSAT", root)
            self.assertEqual(eg.source, "Executed notebook")
            self.assertEqual(set(eg.frame.experiment), {"E0", "E1", "E2", "E3", "E4", "E5_INET", "E5_EURO"})
            self.assertEqual(set(euro.frame.experiment), {"U1", "U2", "U3"})
            self.assertAlmostEqual(eg.frame.set_index("experiment").at["E1", "test_accuracy"], .997380)
            np.testing.assert_array_equal(dataset_split("Egyptian", root).frame.total, [5503, 1169, 1145])
            self.assertEqual(int(confusion_matrix("E1", root).frame.to_numpy().sum()), 1145)
            self.assertTrue(learning_history("U1", root).frame.empty)
            self.assertEqual(len(notebook_evidence()["historic"]), 4)
            euro.frame.to_csv(root / "eurosat_test_comparison.csv", index=False)
            self.assertEqual(comparison_metrics("EuroSAT", root).source, "Local V2 export")
            (root / "eurosat_test_comparison.csv").write_text("fake,results\n1,2\n", encoding="utf-8")
            invalid = comparison_metrics("EuroSAT", root)
            self.assertEqual(invalid.source, "Executed notebook")
            self.assertTrue(invalid.notice)

    def test_three_pages(self):
        app = AppTest.from_file(str(WEBSITE / "app.py"), default_timeout=20).run()
        self.assertFalse(app.exception)
        self.assertEqual(app.get("segmented_control")[0].options, ["Classification", "Analytics Dashboard", "About"])
        self.assertEqual(app.radio(key="chosen_system").value, EGYPT)
        self.assertTrue(app.button(key="analyze_image").proto.disabled)
        app.get("segmented_control")[0].set_value("Analytics Dashboard").run()
        self.assertFalse(app.exception)
        self.assertEqual(app.title[0].value, "Analytics Dashboard")
        self.assertEqual([tab.label for tab in app.tabs], ["Dataset Analysis", "Model Performance", "Research Experiments"])
        self.assertTrue(app.get("plotly_chart"))
        app.get("segmented_control")[0].set_value("About").run()
        self.assertFalse(app.exception)
        self.assertEqual(app.title[0].value, "About the project")

if __name__ == "__main__":
    unittest.main()
