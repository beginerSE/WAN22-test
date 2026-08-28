#!/usr/bin/env python3
"""Convert official Wan S2V BF16 DiT shards to raw E4M3 FP8, one shard at a time."""

from __future__ import annotations

import argparse
import gc
import json
import logging
import os
from collections import Counter
from glob import glob
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from checkpoint_utils import checkpoint_dtype_counts, validate_raw_fp8_dit_checkpoint


log = logging.getLogger("wan-s2v-fp8-converter")


def _output_is_valid(path: Path) -> bool:
    try:
        validate_raw_fp8_dit_checkpoint([path])
        return path.stat().st_size > 0
    except (OSError, RuntimeError):
        return False


def convert_shard(source: Path, destination: Path) -> dict[str, object]:
    if destination.exists() and _output_is_valid(destination):
        counts = checkpoint_dtype_counts(destination)
        log.info("already converted; skipping %s", destination)
        return {
            "source": source.name,
            "destination": destination.name,
            "status": "skipped",
            "bytes": destination.stat().st_size,
            "dtypes": dict(counts),
        }

    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_name(destination.name + ".partial")
    partial.unlink(missing_ok=True)
    tensors: dict[str, torch.Tensor] = {}
    source_counts: Counter[str] = Counter()
    log.info("converting %s -> %s", source, destination)
    try:
        with safe_open(source, framework="pt", device="cpu") as checkpoint:
            metadata = checkpoint.metadata()
            keys = list(checkpoint.keys())
            for index, name in enumerate(keys, start=1):
                tensor = checkpoint.get_tensor(name)
                source_counts[str(tensor.dtype)] += 1
                if tensor.is_floating_point():
                    tensor = tensor.to(torch.float8_e4m3fn)
                else:
                    tensor = tensor.clone()
                tensors[name] = tensor.contiguous()
                if index == 1 or index % 100 == 0 or index == len(keys):
                    log.info(
                        "converted tensor %d/%d shard=%s rss_gib=%s",
                        index,
                        len(keys),
                        source.name,
                        _process_rss_gib(),
                    )
        save_file(tensors, partial, metadata=metadata)
        if destination.exists():
            destination.unlink()
        os.replace(partial, destination)
        validate_raw_fp8_dit_checkpoint([destination])
        return {
            "source": source.name,
            "destination": destination.name,
            "status": "converted",
            "bytes": destination.stat().st_size,
            "source_dtypes": dict(source_counts),
            "dtypes": dict(checkpoint_dtype_counts(destination)),
        }
    except BaseException:
        partial.unlink(missing_ok=True)
        raise
    finally:
        tensors.clear()
        gc.collect()


def _process_rss_gib() -> float | None:
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                return round(int(line.split()[1]) / (1024 ** 2), 2)
    except (FileNotFoundError, OSError, ValueError, IndexError):
        return None
    return None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument(
        "--pattern",
        default="diffusion_pytorch_model*.safetensors",
        help="Pattern relative to --model-dir for the official BF16 DiT shards.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="Destination directory (default: MODEL_DIR/raw-fp8).",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
    model_dir = args.model_dir.resolve()
    output_dir = (args.output_dir or (model_dir / "raw-fp8")).resolve()
    sources = [
        Path(path)
        for path in sorted(glob(str(model_dir / args.pattern)))
        if output_dir not in Path(path).resolve().parents
    ]
    if not sources:
        raise SystemExit(f"No source shards matched {model_dir / args.pattern}")
    if any(source.parent == output_dir for source in sources):
        raise SystemExit("Input pattern must not select files in the output directory")

    results = [
        convert_shard(source, output_dir / source.name)
        for source in sources
    ]
    manifest = {
        "format": "wan-s2v-raw-fp8-e4m3fn-v1",
        "source_pattern": args.pattern,
        "shards": results,
    }
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    log.info("conversion complete manifest=%s", manifest_path)


if __name__ == "__main__":
    main()