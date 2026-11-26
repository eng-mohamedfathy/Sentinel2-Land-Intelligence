"""Run against the real local project after extracting the website package."""

import argparse
import gc
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from services.explainability import explain
from services.inference_service import analyze, prediction_csv
from services.inputs import find_samples, inspect_image
from services.model_service import cached_model, load_model
from services.project import EGYPT, EURO, MODELS, MS, RGB, ROUTES, SAMPLES_DIR

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--egypt-rgb", type=Path)
    parser.add_argument("--eurosat-rgb", type=Path)
    parser.add_argument("--eurosat-ms", type=Path)
    parser.add_argument("--confirm-eurosat-dn", action="store_true")
    parser.add_argument("--grad-cam", action="store_true")
    args = parser.parse_args()
    if args.eurosat_ms and not args.confirm_eurosat_dn:
        parser.error("Set --confirm-eurosat-dn only when the bands, order and original DN encoding are verified.")

    import torch
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    failures = 0
    for spec in MODELS.values():
        try:
            loaded = load_model(spec)
            print(f"PASS {spec.experiment}: SHA-256, CPU load, identity, class mapping and metadata")
            del loaded
        except Exception as error:
            print(f"FAIL {spec.experiment}: {error}")
            failures += 1
        finally:
            cached_model.clear()
            gc.collect()
    egypt = find_samples(SAMPLES_DIR, EGYPT)
    cases = [
        (EGYPT, RGB, args.egypt_rgb or (egypt[0].path if egypt else None), False),
        (EURO, RGB, args.eurosat_rgb, False),
        (EURO, MS, args.eurosat_ms, args.confirm_eurosat_dn),
    ]
    for system, expected, path, confirmed in cases:
        experiment = ROUTES[(system, expected)]
        if path is None:
            print(f"SKIP {experiment} prediction: no real sample supplied.")
            continue
        try:
            data = path.read_bytes()
            info = inspect_image(path.name, data)
            if info.modality != expected:
                raise ValueError(f"Expected {expected}, received {info.modality}.")
            report = analyze(system, info, data, confirmed)
            if report.experiment != experiment or report.prediction.class_name not in MODELS[experiment].classes:
                raise ValueError("Unexpected model or invalid prediction class.")
            if not prediction_csv(report, info, system).startswith(b"\xef\xbb\xbfclassification_system"):
                raise ValueError("CSV output is invalid.")
            if args.grad_cam:
                overlay = explain(report, info, data, confirmed)
                print("Grad-CAM returned an overlay." if overlay is not None else "Grad-CAM has no positive spatial contrast.")
            print(f"PASS {experiment} prediction: {report.prediction.class_name} ({report.prediction.score:.2%})")
        except Exception as error:
            print(f"FAIL {experiment} prediction: {error}")
            failures += 1
    return 1 if failures else 0

if __name__ == "__main__":
    raise SystemExit(main())
