"""A4 (T4): parameters, FLOPs, and H100 latency for the eight Table VII rows.

Definitions follow ``IEEE Access/01_POSTHOC_ANALYSIS_PLAN.md`` section 6 and the
section 9 changes of 2026-12-01 and 2026-12-02: all eight rows are measured in
one session, FLOPs use ``torch.utils.flop_counter.FlopCounterMode`` (attention
included), META5 uses the 13-dimensional metadata vector of the real runs,
weights are randomly initialised (``pretrained=False``), and inputs are zero
tensors. No corpus frame, checkpoint, or performance output is read.

Parts
-----
flops    CPU, float32, one forward per row. Writes t4_flops.json / t4_flops.csv.
latency  one physical GPU; batch 1, BF16 autocast, 100 warm-up and 1,000 timed
         forwards with CUDA synchronisation before and after each. Session 1
         (t4_latency.json/.csv) is kept but not used in the manuscript. Later
         sessions write t4_latency_session<N>.json/.csv and never overwrite.
         Start condition: 1-min load average <= 0.5 x logical CPUs.
         Acceptance: p95/p50 <= 1.10 on every row. Load averages are recorded
         before, after each row, and after the session.

Run from /ssd1/choi/nia_develop with conda nia; for latency the integer in
CUDA_VISIBLE_DEVICES must equal --physical-gpu.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
from torch.utils.flop_counter import FlopCounterMode

ROOT = Path("/ssd1/choi/nia_develop")
sys.path.insert(0, str(ROOT))

from leakage_72.src.efficiency import count_conv_linear_macs  # noqa: E402
from experiment_extension_v2.src.models import build_model as build_core  # noqa: E402
from icce_2027.model_extension_72.models import build_model as build_follow_up  # noqa: E402

PLAN = ROOT / "IEEE Access/01_POSTHOC_ANALYSIS_PLAN.md"
PLAN_SHA256 = "f8fd4e105e4716b924c313073d65f3a5148967e51e0796a834a468becccd430f"
OUT = ROOT / "IEEE Access/analysis/posthoc"
HEIGHT, WIDTH = 480, 640
META_DIM = 13
WARMUP, MEASURED = 100, 1000
SEED = 20260821
START_LOAD_FRACTION = 0.5     # plan section 9 (2026-12-02): start only if load1 <= 0.5 x logical CPUs
ACCEPT_P95_OVER_P50 = 1.10    # plan section 9 (2026-12-02): every row must satisfy p95/p50 <= 1.10

# label, family, input mode, builder, expected parameter count (from run provenance / prior profiles)
SPECS: list[tuple[str, str, str, Callable[[], Any], int]] = [
    ("DeepLabV3-ResNet50", "deeplabv3_resnet50", "rgb",
     lambda: build_core("deeplabv3_resnet50", "rgb", None, pretrained=False), 39_634_243),
    ("DeepLabV3-ResNet50", "deeplabv3_resnet50", "rgb_meta5",
     lambda: build_core("deeplabv3_resnet50", "rgb_meta5", META_DIM, pretrained=False), 40_180_931),
    ("DeepLabV3-ResNet50", "deeplabv3_resnet50", "rgb_global_ir",
     lambda: build_core("deeplabv3_resnet50", "rgb_global_ir", None, pretrained=False), 40_171_987),
    ("SegFormer-MiT-B3", "segformer_mit_b3", "rgb",
     lambda: build_core("segformer_mit_b3", "rgb", None, pretrained=False), 47_224_771),
    ("SegFormer-MiT-B3", "segformer_mit_b3", "rgb_meta5",
     lambda: build_core("segformer_mit_b3", "rgb_meta5", META_DIM, pretrained=False), 47_441_219),
    ("SegFormer-MiT-B3", "segformer_mit_b3", "rgb_global_ir",
     lambda: build_core("segformer_mit_b3", "rgb_global_ir", None, pretrained=False), 47_432_275),
    ("SegFormer-B0", "segformer_b0", "rgb",
     lambda: build_follow_up("segformer_b0", pretrained=False), 3_714_915),
    ("U-Net-ResNet50", "unet_resnet50", "rgb",
     lambda: build_follow_up("unet_resnet50", pretrained=False), 32_521_395),
]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def preflight() -> None:
    if os.environ.get("CONDA_DEFAULT_ENV") != "nia":
        sys.exit("STOP: activate conda nia first")
    if sha256(PLAN) != PLAN_SHA256:
        sys.exit("STOP: plan hash differs from the frozen value")


def inputs(mode: str, device: torch.device) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    rgb = torch.zeros(1, 3, HEIGHT, WIDTH, device=device)
    context: dict[str, torch.Tensor] = {}
    if mode == "rgb_meta5":
        context["metadata"] = torch.zeros(1, META_DIM, device=device)
    elif mode == "rgb_global_ir":
        context["ir"] = torch.zeros(1, 3, HEIGHT, WIDTH, device=device)
    return rgb, context


def build(spec: tuple[str, str, str, Callable[[], Any], int]) -> torch.nn.Module:
    label, _family, mode, factory, expected = spec
    torch.manual_seed(SEED)
    model, _ = factory()
    params = sum(p.numel() for p in model.parameters())
    if params != expected:
        sys.exit(f"STOP: {label} {mode} has {params} parameters, expected {expected}")
    return model.eval()


def environment() -> dict[str, Any]:
    import torchvision
    import transformers
    return {
        "python": platform.python_version(), "torch": torch.__version__,
        "torch_build_cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
        "torchvision": torchvision.__version__, "transformers": transformers.__version__,
        "numpy": np.__version__, "platform": platform.platform(),
    }


def write_outputs(stem: str, record: dict[str, Any], rows: list[dict[str, Any]], overwrite: bool) -> None:
    json_path, csv_path = OUT / f"{stem}.json", OUT / f"{stem}.csv"
    if not overwrite and (json_path.exists() or csv_path.exists()):
        sys.exit(f"STOP: {json_path.name} or {csv_path.name} exists; outputs are append-only")
    json_path.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n")
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {json_path.relative_to(ROOT)} and {csv_path.name}")


# ----------------------------------------------------------------------------- flops

def part_flops() -> None:
    torch.set_num_threads(8)
    device = torch.device("cpu")
    rows = []
    for spec in SPECS:
        label, family, mode, _, _ = spec
        model = build(spec)
        rgb, context = inputs(mode, device)
        counter = FlopCounterMode(display=False)
        with torch.no_grad(), counter:
            output = model(rgb, **context)
        if tuple(output.shape) != (1, 3, HEIGHT, WIDTH):
            sys.exit(f"STOP: {label} {mode} output shape {tuple(output.shape)}")
        total = int(counter.get_total_flops())
        by_op = {str(op): int(n) for op, n in counter.get_flop_counts().get("Global", {}).items()}
        conv_linear = 2 * count_conv_linear_macs(
            model, input_mode=mode, metadata_dimension=META_DIM if mode == "rgb_meta5" else None,
            height=HEIGHT, width=WIDTH, device=device)
        rows.append({
            "model_bundle": label, "input": mode,
            "parameters": sum(p.numel() for p in model.parameters()),
            "flops_flopcounter": total, "gflops_flopcounter": round(total / 1e9, 1),
            "flops_conv_linear_only": conv_linear,
            "non_conv_linear_share": round(1 - conv_linear / total, 4),
            "flops_by_operator": json.dumps(by_op, sort_keys=True),
        })
        print(f"{label:20s} {mode:14s} params {rows[-1]['parameters']/1e6:6.2f} M  "
              f"FlopCounter {total/1e9:7.1f} G  Conv/Linear-only {conv_linear/1e9:7.1f} G")
        del model
    record = {
        "plan": str(PLAN.relative_to(ROOT)), "plan_sha256": PLAN_SHA256,
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "convention": "FLOPs = 2 x multiply-accumulates; FlopCounterMode counts convolution, "
                      "mm/addmm/bmm and attention; elementwise, normalisation, softmax and "
                      "interpolation are excluded.",
        "input": {"shape": [1, 3, HEIGHT, WIDTH], "dtype": "float32", "device": "cpu",
                  "values": "zeros", "metadata_dimension_meta5": META_DIM, "pretrained": False},
        "environment": environment(),
        "script": str(Path(__file__).resolve().relative_to(ROOT)), "script_sha256": sha256(Path(__file__)),
        "rows": rows,
    }
    write_outputs("t4_flops", record, rows, overwrite=True)


# ----------------------------------------------------------------------------- latency

def nvidia_smi(args: list[str]) -> str:
    return subprocess.run(["nvidia-smi", *args], check=True, capture_output=True, text=True).stdout.strip()


def load_average() -> dict[str, float]:
    one, five, fifteen = os.getloadavg()
    return {"load1": round(one, 2), "load5": round(five, 2), "load15": round(fifteen, 2),
            "utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}


def part_latency(physical_gpu: int, session: int) -> None:
    if session < 2:
        sys.exit("STOP: session 1 is t4_latency.json/.csv and is kept as is; use --session 2 or later")
    stem = f"t4_latency_session{session}"
    if (OUT / f"{stem}.json").exists() or (OUT / f"{stem}.csv").exists():
        sys.exit(f"STOP: {stem} exists; outputs are append-only")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != str(physical_gpu):
        sys.exit("STOP: CUDA_VISIBLE_DEVICES must equal --physical-gpu")
    logical_cpus = os.cpu_count() or 1
    load_before = load_average()
    if load_before["load1"] > START_LOAD_FRACTION * logical_cpus:
        sys.exit(f"STOP: 1-min load average {load_before['load1']} exceeds "
                 f"{START_LOAD_FRACTION} x {logical_cpus} logical CPUs; measure when the host is quieter")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        sys.exit("STOP: exactly one visible CUDA device is required")
    gpu = nvidia_smi(["-i", str(physical_gpu), "--query-gpu=index,uuid,name,driver_version,"
                      "memory.used,utilization.gpu,clocks.sm,clocks.max.sm,power.draw",
                      "--format=csv,noheader"])
    uuid = gpu.split(",")[1].strip()
    apps = [line for line in nvidia_smi(["--query-compute-apps=gpu_uuid,pid,used_memory",
                                         "--format=csv,noheader"]).splitlines() if uuid in line]
    if apps:
        sys.exit(f"STOP: GPU {physical_gpu} has running compute processes: {apps}")
    device = torch.device("cuda:0")
    torch.backends.cudnn.benchmark = False
    rows = []
    load_rows: list[dict[str, Any]] = []
    started_utc = datetime.now(timezone.utc).isoformat(timespec="seconds")
    for spec in SPECS:
        label, family, mode, _, _ = spec
        model = build(spec).to(device)
        rgb, context = inputs(mode, device)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        timings: list[float] = []
        with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            for _ in range(WARMUP):
                output = model(rgb, **context)
            torch.cuda.synchronize(device)
            for _ in range(MEASURED):
                torch.cuda.synchronize(device)
                t0 = time.perf_counter_ns()
                output = model(rgb, **context)
                torch.cuda.synchronize(device)
                timings.append((time.perf_counter_ns() - t0) / 1e6)
        if tuple(output.shape) != (1, 3, HEIGHT, WIDTH) or not torch.isfinite(output).all():
            sys.exit(f"STOP: {label} {mode} output contract failed")
        values = np.asarray(timings, dtype=np.float64)
        p50, p95 = float(np.quantile(values, 0.50)), float(np.quantile(values, 0.95))
        rows.append({
            "model_bundle": label, "input": mode,
            "parameters": sum(p.numel() for p in model.parameters()),
            "latency_p50_ms": round(p50, 6),
            "latency_p95_ms": round(p95, 6),
            "latency_mean_ms": round(float(values.mean()), 6),
            "throughput_fps": round(1000.0 / float(values.mean()), 6),
            "peak_VRAM_bytes": int(torch.cuda.max_memory_allocated(device)),
            "p95_over_p50": round(p95 / p50, 4),
            "row_accepted": p95 / p50 <= ACCEPT_P95_OVER_P50,
            "device": torch.cuda.get_device_name(device), "precision": "bfloat16",
            "measurement_scope": "synthetic_batch1_model_forward",
            "evidence_source": f"ieee_access_posthoc_A4_session{session}",
        })
        load_rows.append({"after_row": f"{label}|{mode}", **load_average()})
        print(f"{label:20s} {mode:14s} p50 {rows[-1]['latency_p50_ms']:8.3f} ms  "
              f"p95 {rows[-1]['latency_p95_ms']:8.3f} ms  p95/p50 {rows[-1]['p95_over_p50']:5.3f}  "
              f"peak {rows[-1]['peak_VRAM_bytes']/2**20:7.1f} MiB  load1 {load_rows[-1]['load1']}")
        del model, output
        torch.cuda.empty_cache()
    record = {
        "plan": str(PLAN.relative_to(ROOT)), "plan_sha256": PLAN_SHA256,
        "started_utc": started_utc,
        "finished_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "protocol": {"batch_size": 1, "input_shape": [1, 3, HEIGHT, WIDTH], "values": "zeros",
                     "metadata_dimension_meta5": META_DIM, "pretrained": False,
                     "precision": "bfloat16 autocast", "warmup_iterations": WARMUP,
                     "measured_iterations": MEASURED, "cudnn_benchmark": False,
                     "synchronisation": "torch.cuda.synchronize before and after every timed forward",
                     "order": [f"{s[0]}|{s[2]}" for s in SPECS]},
        "session": session,
        "physical_gpu": physical_gpu, "cuda_visible_devices": os.environ["CUDA_VISIBLE_DEVICES"],
        "nvidia_smi_before": gpu, "compute_processes_before": "none",
        "host": {"logical_cpus": logical_cpus, "start_condition": f"load1 <= {START_LOAD_FRACTION} x logical_cpus",
                 "load_before": load_before, "load_after_each_row": load_rows, "load_after": load_average()},
        "acceptance": {"criterion": f"p95/p50 <= {ACCEPT_P95_OVER_P50} on every row",
                       "rows_accepted": sum(bool(r["row_accepted"]) for r in rows), "rows": len(rows),
                       "session_accepted": all(bool(r["row_accepted"]) for r in rows)},
        "environment": environment(),
        "script": str(Path(__file__).resolve().relative_to(ROOT)), "script_sha256": sha256(Path(__file__)),
        "rows": rows,
    }
    write_outputs(stem, record, rows, overwrite=False)
    verdict = "ACCEPTED" if record["acceptance"]["session_accepted"] else "NOT ACCEPTED"
    print(f"session {session}: {verdict} ({record['acceptance']['rows_accepted']}/{len(rows)} rows "
          f"with p95/p50 <= {ACCEPT_P95_OVER_P50})")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--part", choices=("flops", "latency"), required=True)
    parser.add_argument("--physical-gpu", type=int)
    parser.add_argument("--session", type=int)
    args = parser.parse_args()
    preflight()
    if args.part == "flops":
        part_flops()
    else:
        if args.physical_gpu is None or args.session is None:
            sys.exit("STOP: --physical-gpu and --session are required for latency")
        part_latency(args.physical_gpu, args.session)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
