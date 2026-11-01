#!/usr/bin/env python3
"""Parameter and FLOP counts for the three ICCE RGB models (synthetic input only).

Builds each frozen architecture with ``pretrained=False`` (counts do not depend on
weights), runs one batch-1 float32 CPU forward on a zero tensor at the evaluation
resolution, and records:

* total parameters (all modules used at inference; DeepLab has no auxiliary head);
* FLOPs from ``torch.utils.flop_counter.FlopCounterMode`` (convolution, matmul,
  addmm, bmm, attention; FLOPs = 2 x MACs; elementwise, normalization and
  interpolation operations are not counted);
* a Conv2d/Linear-only MAC cross-check using the existing leakage_72 counter.

No corpus frame, checkpoint, GPU, training or performance output is read.

Run from /ssd1/choi/nia_develop in conda nia:
    PYTHONDONTWRITEBYTECODE=1 python icce_2027/revision_analysis_20261019/model_complexity.py
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import platform
import sys

import torch
from torch.utils.flop_counter import FlopCounterMode

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

from leakage_72.src.efficiency import count_conv_linear_macs  # noqa: E402
from leakage_72.src.models import build_model as build_deeplab  # noqa: E402
from icce_2027.model_extension_72.models import build_model as build_extension  # noqa: E402
import torchvision  # noqa: E402
import transformers  # noqa: E402

HEIGHT, WIDTH = 480, 640
REFERENCE_PROFILE = ROOT / "leakage_72/evidence/cuda_efficiency_profile.json"
MODELS = (
    ("deeplabv3_resnet50", "DeepLabV3–ResNet50", lambda: build_deeplab("rgb", None, pretrained=False)),
    ("segformer_b0", "SegFormer-B0", lambda: build_extension("segformer_b0", pretrained=False)),
    ("unet_resnet50", "U-Net–ResNet50", lambda: build_extension("unet_resnet50", pretrained=False)),
)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def measure(name: str, label: str, factory) -> dict:
    torch.manual_seed(0)
    model, _ = factory()
    model.eval()
    rgb = torch.zeros(1, 3, HEIGHT, WIDTH)
    counter = FlopCounterMode(display=False)
    with torch.no_grad(), counter:
        output = model(rgb)
    if tuple(output.shape) != (1, 3, HEIGHT, WIDTH):
        raise AssertionError(f"{name}: unexpected output shape {tuple(output.shape)}")
    by_operator = {str(op): int(n) for op, n in counter.get_flop_counts().get("Global", {}).items()}
    flops = int(counter.get_total_flops())
    if flops != sum(by_operator.values()):
        raise AssertionError(f"{name}: operator breakdown does not sum to total")
    conv_linear_macs = count_conv_linear_macs(model, input_mode="rgb", metadata_dimension=None,
                                              height=HEIGHT, width=WIDTH, device=torch.device("cpu"))
    params = sum(p.numel() for p in model.parameters())
    return {
        "model": name, "label": label,
        "parameters": params, "parameters_millions": round(params / 1e6, 2),
        "flops": flops, "gflops": round(flops / 1e9, 1),
        "flops_by_operator": by_operator,
        "conv_linear_only_flops_crosscheck": 2 * conv_linear_macs,
        "non_conv_linear_flop_share": round(1 - 2 * conv_linear_macs / flops, 4),
    }


def main() -> None:
    if os.environ.get("CONDA_DEFAULT_ENV") != "nia":
        raise SystemExit("Activate conda nia before running this script")
    torch.set_num_threads(8)
    results = [measure(*spec) for spec in MODELS]
    reference = json.loads(REFERENCE_PROFILE.read_text())
    deeplab_reference = next(r for r in reference["results"]
                             if r["architecture"] == "DeepLabV3-ResNet50" and r["input_mode"] == "rgb")
    deeplab = results[0]
    if deeplab["conv_linear_only_flops_crosscheck"] != deeplab_reference["flops_per_sample"]:
        raise AssertionError("DeepLab Conv2d/Linear FLOPs differ from the Gate G CUDA profile")
    record = {
        "scope": "Architecture complexity at the 640x480 evaluation resolution; synthetic zero input; "
                 "no data, checkpoint, training, inference on corpus, or performance output.",
        "input_shape": [1, 3, HEIGHT, WIDTH], "batch_size": 1, "dtype": "float32", "device": "cpu",
        "flop_convention": "FLOPs = 2 x multiply-accumulates; torch.utils.flop_counter.FlopCounterMode "
                           "(convolution, mm/addmm/bmm, attention). Elementwise, normalization, softmax "
                           "and interpolation operations are excluded.",
        "parameter_scope": "All parameters of the inference model; DeepLab auxiliary head disabled in training and here.",
        "results": results,
        "crosscheck": {
            "reference_profile": str(REFERENCE_PROFILE.relative_to(ROOT)),
            "reference_profile_sha256": sha256(REFERENCE_PROFILE),
            "deeplab_reference_conv_linear_flops": deeplab_reference["flops_per_sample"],
            "deeplab_conv_linear_flops_match": True,
        },
        "execution": {"python": sys.version.split()[0], "torch": torch.__version__,
                      "torchvision": torchvision.__version__, "transformers": transformers.__version__,
                      "platform": platform.platform()},
        "script": str(Path(__file__).resolve().relative_to(ROOT)), "script_sha256": sha256(Path(__file__)),
    }
    out = HERE / "model_complexity.json"
    out.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for r in results:
        print(f"{r['label']:22s} params {r['parameters_millions']:6.2f} M   {r['gflops']:7.1f} GFLOPs   "
              f"non-conv/linear share {r['non_conv_linear_flop_share']:.2%}")
    print(f"wrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
