from pathlib import Path
import hashlib
import json

PROJECT_ROOT = Path(__file__).resolve().parent
MODELS_DIR = PROJECT_ROOT / "models"

model_files = sorted(MODELS_DIR.rglob("*.pth"))

passed = 0
failed = 0

for model_path in model_files:

    hash_path = Path(str(model_path) + ".sha256.json")

    if not hash_path.exists():
        print(f"{model_path.parent.name}: HASH FILE MISSING")
        failed += 1
        continue

    with hash_path.open("r", encoding="utf-8") as file:
        expected_hash = json.load(file)["sha256"]

    sha256 = hashlib.sha256()

    with model_path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            sha256.update(chunk)

    actual_hash = sha256.hexdigest()

    if actual_hash == expected_hash:
        print(f"{model_path.parent.name}: PASSED")
        passed += 1
    else:
        print(f"{model_path.parent.name}: FAILED")
        failed += 1

print("=" * 60)
print(f"Total models: {len(model_files)}")
print(f"Passed: {passed}")
print(f"Failed: {failed}")

if len(model_files) == 9 and passed == 9 and failed == 0:
    print("LOCAL MODEL INTEGRITY: PASSED")
else:
    print("LOCAL MODEL INTEGRITY: FAILED")