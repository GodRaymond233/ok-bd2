"""Prepare the framework and OCR files for PyAppify update repositories."""

import argparse
import shutil
import sys
import tempfile
from contextlib import chdir
from importlib.metadata import distribution
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.compat.backups import regular_tree  # noqa: E402
from src.compat.dependency_guard import OCR_BUNDLE_DIR, OCR_MODEL_DIR, OCR_MODEL_FILES  # noqa: E402
from src.compat.windows_hwnd import OK_SCRIPT_VERSION_FILE  # noqa: E402


def inline_core_requirements(root, tag):
    from ok.update.inline_ok_requirements import remove_ok_requirements

    root = root.resolve()
    ok_script_version = distribution("ok-script").version
    ocr_dist = distribution("onnxocr-ppocrv6")
    ocr_target = root / OCR_BUNDLE_DIR / "onnxocr"
    ocr_license = next(path for path in ocr_dist.files
                       if path.parts[-2:] == ("licenses", "LICENSE"))
    regular_tree(ocr_target.parent)
    with tempfile.TemporaryDirectory(dir=root) as staging:
        package = Path(staging) / "onnxocr"
        exclusions = shutil.ignore_patterns("__pycache__", "fonts", "ppocrv5", "ocr_images_pdfs.py")
        shutil.copytree(ocr_dist.locate_file("onnxocr"), package, ignore=exclusions)
        shutil.copyfile(ocr_license.locate(), package / "LICENSE")
        validate_ocr_bundle(package)
        ocr_target.parent.mkdir(exist_ok=True)
        previous = Path(staging) / "previous"
        if ocr_target.exists():
            ocr_target.rename(previous)
        try:
            package.rename(ocr_target)
        except OSError:
            if previous.exists():
                previous.rename(ocr_target)
            raise
    with chdir(root):
        remove_ok_requirements(root, tag, {
            "onnxocr-ppocrv6": ocr_target.relative_to(root).as_posix(),
        })
    (root / "ok" / OK_SCRIPT_VERSION_FILE).write_text(
        f"{ok_script_version}\n", encoding="utf-8", newline="\n"
    )
    # partial-sync-repo splits on LF and uses the remaining bytes as the path.
    deploy = root / "deploy.txt"
    entries = [line.strip() for line in deploy.read_text("utf-8").splitlines() if line.strip()]
    deploy.write_text("\n".join(entries) + "\n", encoding="utf-8", newline="\n")


def validate_ocr_bundle(package):
    required = ("__init__.py", "LICENSE", *(OCR_MODEL_DIR / name for name in (
        *OCR_MODEL_FILES, "manifest.json", "det/inference.yml", "rec/inference.yml")))
    for name in required:
        if not (package / name).is_file():
            raise ValueError(f"Missing OCR bundle file: {name}")
    for name in ("fonts", "models/ppocrv5", "ocr_images_pdfs.py"):
        if (package / name).exists():
            raise ValueError(f"Unexpected OCR bundle entry: {name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag")
    inline_core_requirements(ROOT, parser.parse_args().tag)
