"""Validate the GenD-based experiment environment and optional HF inference."""

from __future__ import annotations

import argparse
import importlib
import json
import os
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
GEND_ROOT = PROJECT_ROOT / "ref" / "GenD"
NUMBA_CACHE_DIR = PROJECT_ROOT / "outputs" / "cache" / "numba"
NUMBA_CACHE_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("NUMBA_CACHE_DIR", str(NUMBA_CACHE_DIR))

EXPECTED_VERSIONS = {
    "torch": "2.8.0",
    "torchvision": "0.23.0",
    "transformers": "4.56.2",
}

IMPORTS = {
    "torch": "torch",
    "torchvision": "torchvision",
    "transformers": "transformers",
    "opencv": "cv2",
    "onnxruntime": "onnxruntime",
    "pandas": "pandas",
    "pyyaml": "yaml",
    "scikit_learn": "sklearn",
    "pillow": "PIL",
    "scikit_image": "skimage",
    "lpips": "lpips",
    "umap": "umap",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/metadata/environment_report.json"),
        help="Path for the JSON environment report.",
    )
    parser.add_argument(
        "--check-gend-model",
        action="store_true",
        help="Download/load the HF GenD model and run one-image inference.",
    )
    parser.add_argument(
        "--image",
        type=Path,
        help="Preprocessed face crop used by --check-gend-model.",
    )
    parser.add_argument(
        "--model-id",
        default="yermandy/GenD_CLIP_L_14",
        help="Hugging Face model identifier.",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Use only files already present in the Hugging Face cache.",
    )
    return parser.parse_args()


def import_report(module_name: str) -> tuple[dict[str, Any], Any | None]:
    try:
        module = importlib.import_module(module_name)
        return (
            {
                "available": True,
                "version": getattr(module, "__version__", "unknown"),
            },
            module,
        )
    except Exception as exc:
        return (
            {
                "available": False,
                "error": f"{type(exc).__name__}: {exc}",
            },
            None,
        )


def check_gend_import() -> tuple[dict[str, Any], type | None]:
    sys.path.insert(0, str(GEND_ROOT))
    try:
        from src.hf.modeling_gend import GenD

        return (
            {
                "available": True,
                "source": str(GEND_ROOT / "src" / "hf" / "modeling_gend.py"),
            },
            GenD,
        )
    except Exception as exc:
        return (
            {
                "available": False,
                "error": f"{type(exc).__name__}: {exc}",
            },
            None,
        )


def run_model_smoke_test(
    gend_class: type | None,
    model_id: str,
    image_path: Path | None,
) -> dict[str, Any]:
    if gend_class is None:
        return {"status": "fail", "error": "GenD class import failed."}
    if image_path is None:
        return {"status": "fail", "error": "--image is required."}

    resolved_image = image_path.expanduser().resolve()
    if not resolved_image.is_file():
        return {
            "status": "fail",
            "error": f"Image does not exist: {resolved_image}",
        }

    try:
        import torch
        from PIL import Image

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = gend_class.from_pretrained(model_id).eval().to(device)
        with Image.open(resolved_image) as image:
            tensor = model.feature_extractor.preprocess(image.convert("RGB"))
        batch = tensor.unsqueeze(0).to(device)

        with torch.inference_mode():
            features = model.feature_extractor(batch)
            logits = model.model(features)
            probabilities = logits.softmax(dim=-1)
            normalized_features = torch.nn.functional.normalize(features, dim=1)

        return {
            "status": "pass",
            "model_id": model_id,
            "image": str(resolved_image),
            "device": str(device),
            "input_shape": list(batch.shape),
            "feature_shape": list(features.shape),
            "logits_shape": list(logits.shape),
            "logits": logits.detach().cpu().tolist(),
            "probabilities": probabilities.detach().cpu().tolist(),
            "normalized_embedding_norm": normalized_features.norm(dim=1)
            .detach()
            .cpu()
            .tolist(),
        }
    except Exception as exc:
        return {
            "status": "fail",
            "model_id": model_id,
            "image": str(resolved_image),
            "error": f"{type(exc).__name__}: {exc}",
        }


def main() -> int:
    args = parse_args()
    if args.offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"

    dependencies: dict[str, Any] = {}
    modules: dict[str, Any] = {}
    for label, module_name in IMPORTS.items():
        dependencies[label], modules[label] = import_report(module_name)

    version_checks = {
        name: {
            "expected": expected,
            "actual": dependencies[name].get("version"),
            "matches": str(dependencies[name].get("version", "")).startswith(
                expected
            ),
        }
        for name, expected in EXPECTED_VERSIONS.items()
    }

    torch_info: dict[str, Any] = {}
    torch = modules["torch"]
    if torch is not None:
        cuda_available = torch.cuda.is_available()
        torch_info = {
            "cuda_available": cuda_available,
            "torch_cuda_version": torch.version.cuda,
            "cudnn_version": torch.backends.cudnn.version(),
            "device_count": torch.cuda.device_count(),
            "devices": [
                {
                    "index": index,
                    "name": torch.cuda.get_device_name(index),
                    "capability": list(torch.cuda.get_device_capability(index)),
                    "total_memory_bytes": torch.cuda.get_device_properties(
                        index
                    ).total_memory,
                }
                for index in range(torch.cuda.device_count())
            ]
            if cuda_available
            else [],
        }

    gend_import, gend_class = check_gend_import()
    python_matches = sys.version_info[:2] == (3, 12)
    import_checks_pass = all(
        item["available"] for item in dependencies.values()
    )
    versions_match = all(item["matches"] for item in version_checks.values())
    cuda_pass = bool(torch_info.get("cuda_available"))
    base_pass = (
        python_matches
        and import_checks_pass
        and versions_match
        and cuda_pass
        and gend_import["available"]
    )

    model_smoke_test: dict[str, Any] = {"status": "not_requested"}
    if args.check_gend_model:
        model_smoke_test = run_model_smoke_test(
            gend_class,
            args.model_id,
            args.image,
        )

    overall_pass = base_pass and (
        not args.check_gend_model or model_smoke_test["status"] == "pass"
    )
    report = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "python": {
            "version": sys.version,
            "executable": sys.executable,
            "platform": platform.platform(),
            "expected_major_minor": "3.12",
            "matches": python_matches,
        },
        "gend_reference": {
            "root": str(GEND_ROOT),
            "commit": "387a42266dd385fbe8f7626c5d3aa03eea3bfaab",
            "import": gend_import,
        },
        "dependencies": dependencies,
        "version_checks": version_checks,
        "torch": torch_info,
        "model_smoke_test": model_smoke_test,
        "offline_mode": args.offline,
        "status": "pass" if overall_pass else "fail",
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, indent=2, ensure_ascii=True))
    return 0 if overall_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
