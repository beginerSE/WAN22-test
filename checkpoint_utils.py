"""Small safetensors-header helpers that never materialize tensor payloads."""

from __future__ import annotations

import json
import struct
from collections import Counter
from pathlib import Path
from typing import Any, Iterable


FLOAT_DTYPES = {
    "F64",
    "F32",
    "F16",
    "BF16",
    "F8_E4M3",
    "F8_E5M2",
}
NON_FLOAT_DTYPES = {
    "BOOL",
    "U8",
    "I8",
    "U16",
    "I16",
    "U32",
    "I32",
    "U64",
    "I64",
}
RAW_FP8_DTYPE = "F8_E4M3"
MAX_HEADER_BYTES = 64 * 1024 * 1024


def read_safetensors_header(path: Path) -> dict[str, Any]:
    with path.open("rb") as checkpoint:
        prefix = checkpoint.read(8)
        if len(prefix) != 8:
            raise RuntimeError(f"invalid safetensors file (missing header length): {path}")
        header_size = struct.unpack("<Q", prefix)[0]
        if header_size <= 0 or header_size > MAX_HEADER_BYTES:
            raise RuntimeError(
                f"invalid safetensors header size {header_size} bytes: {path}"
            )
        encoded = checkpoint.read(header_size)
    if len(encoded) != header_size:
        raise RuntimeError(f"truncated safetensors header: {path}")
    try:
        header = json.loads(encoded)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise RuntimeError(f"invalid safetensors JSON header: {path}") from error
    if not isinstance(header, dict):
        raise RuntimeError(f"invalid safetensors header object: {path}")
    return header


def checkpoint_dtype_counts(path: Path) -> Counter[str]:
    header = read_safetensors_header(path)
    return Counter(
        value.get("dtype")
        for name, value in header.items()
        if name != "__metadata__" and isinstance(value, dict)
    )


def validate_raw_fp8_dit_checkpoint(paths: Iterable[Path]) -> dict[str, int]:
    path_list = list(paths)
    if not path_list:
        raise RuntimeError("no DiT checkpoint files were provided")
    totals: Counter[str] = Counter()
    tensor_count = 0
    for path in path_list:
        header = read_safetensors_header(path)
        tensor_entries = {
            name: value
            for name, value in header.items()
            if name != "__metadata__" and isinstance(value, dict)
        }
        if not tensor_entries:
            raise RuntimeError(f"safetensors checkpoint contains no tensors: {path}")
        scaled_keys = [name for name in tensor_entries if name.endswith(".scale_weight")]
        if scaled_keys:
            raise RuntimeError(
                "ComfyUI scaled-FP8 checkpoints are not compatible with CPU FP8 "
                f"storage plus BF16 CUDA compute; found {scaled_keys[0]!r} in {path}. "
                "Use convert_dit_to_raw_fp8.py on the official BF16 checkpoint."
            )
        counts = Counter(value.get("dtype") for value in tensor_entries.values())
        unsupported_dtypes = {
            str(dtype): count
            for dtype, count in counts.items()
            if dtype not in FLOAT_DTYPES and dtype not in NON_FLOAT_DTYPES
        }
        if unsupported_dtypes:
            detail = ", ".join(
                f"{dtype}={count}" for dtype, count in sorted(unsupported_dtypes.items())
            )
            raise RuntimeError(f"unsupported safetensors dtype(s) ({detail}): {path}")
        unsupported_floats = {
            dtype: count
            for dtype, count in counts.items()
            if dtype in FLOAT_DTYPES and dtype != RAW_FP8_DTYPE
        }
        if unsupported_floats:
            detail = ", ".join(
                f"{dtype}={count}" for dtype, count in sorted(unsupported_floats.items())
            )
            raise RuntimeError(
                f"DiT checkpoint is not preconverted raw FP8 ({detail}): {path}. "
                "Run convert_dit_to_raw_fp8.py before deploying Cloud Run."
            )
        file_size = path.stat().st_size
        # Validate against the original header length because JSON re-encoding
        # can differ from the source whitespace.
        with path.open("rb") as checkpoint:
            header_size = struct.unpack("<Q", checkpoint.read(8))[0]
        payload_bytes = file_size - 8 - header_size
        for name, value in tensor_entries.items():
            offsets = value.get("data_offsets")
            if (
                not isinstance(offsets, list)
                or len(offsets) != 2
                or not all(isinstance(offset, int) for offset in offsets)
                or offsets[0] < 0
                or offsets[1] < offsets[0]
                or offsets[1] > payload_bytes
            ):
                raise RuntimeError(
                    f"invalid or truncated tensor payload for {name!r}: {path}"
                )
        totals.update(counts)
        tensor_count += len(tensor_entries)
    if totals[RAW_FP8_DTYPE] <= 0:
        raise RuntimeError(
            f"DiT checkpoint contains no {RAW_FP8_DTYPE} tensors: {path_list[0]}"
        )
    return {
        "files": len(path_list),
        "tensors": tensor_count,
        "fp8_tensors": totals[RAW_FP8_DTYPE],
    }