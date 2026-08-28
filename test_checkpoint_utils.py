import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from checkpoint_utils import validate_raw_fp8_dit_checkpoint

try:
    import torch
    from safetensors.torch import save_file
except ImportError:
    torch = None
    save_file = None


def write_header(path: Path, tensors: dict[str, dict[str, object]]) -> None:
    encoded = json.dumps(tensors, separators=(",", ":")).encode()
    padding = b" " * ((8 - len(encoded) % 8) % 8)
    encoded += padding
    payload_size = max(
        (
            value["data_offsets"][1]
            for value in tensors.values()
            if isinstance(value, dict) and "data_offsets" in value
        ),
        default=0,
    )
    path.write_bytes(
        struct.pack("<Q", len(encoded)) + encoded + (b"\0" * payload_size)
    )


class CheckpointValidationTests(unittest.TestCase):
    def test_accepts_raw_fp8_checkpoint(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "model.safetensors"
            write_header(
                path,
                {
                    "blocks.0.weight": {
                        "dtype": "F8_E4M3",
                        "shape": [2, 2],
                        "data_offsets": [0, 4],
                    },
                    "index": {
                        "dtype": "I64",
                        "shape": [1],
                        "data_offsets": [4, 12],
                    },
                },
            )
            result = validate_raw_fp8_dit_checkpoint([path])
            self.assertEqual(result["files"], 1)
            self.assertEqual(result["tensors"], 2)
            self.assertEqual(result["fp8_tensors"], 1)

    def test_rejects_unconverted_bfloat16_checkpoint(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "model.safetensors"
            write_header(
                path,
                {
                    "blocks.0.weight": {
                        "dtype": "BF16",
                        "shape": [2, 2],
                        "data_offsets": [0, 8],
                    }
                },
            )
            with self.assertRaisesRegex(RuntimeError, "not preconverted raw FP8"):
                validate_raw_fp8_dit_checkpoint([path])

    def test_rejects_comfyui_scaled_fp8_checkpoint(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "model.safetensors"
            write_header(
                path,
                {
                    "blocks.0.weight": {
                        "dtype": "F8_E4M3",
                        "shape": [2, 2],
                        "data_offsets": [0, 4],
                    },
                    "blocks.0.scale_weight": {
                        "dtype": "BF16",
                        "shape": [1],
                        "data_offsets": [4, 6],
                    },
                },
            )
            with self.assertRaisesRegex(RuntimeError, "scaled-FP8"):
                validate_raw_fp8_dit_checkpoint([path])

    def test_rejects_truncated_tensor_payload(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "model.safetensors"
            write_header(
                path,
                {
                    "blocks.0.weight": {
                        "dtype": "F8_E4M3",
                        "shape": [2, 2],
                        "data_offsets": [0, 4],
                    }
                },
            )
            path.write_bytes(path.read_bytes()[:-1])
            with self.assertRaisesRegex(RuntimeError, "truncated tensor payload"):
                validate_raw_fp8_dit_checkpoint([path])

    def test_rejects_unknown_dtype(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "model.safetensors"
            write_header(
                path,
                {
                    "blocks.0.weight": {
                        "dtype": "F8_E4M3FN_UNKNOWN",
                        "shape": [2, 2],
                        "data_offsets": [0, 4],
                    }
                },
            )
            with self.assertRaisesRegex(RuntimeError, "unsupported safetensors dtype"):
                validate_raw_fp8_dit_checkpoint([path])

    @unittest.skipUnless(torch is not None and save_file is not None, "torch+safetensors required")
    def test_real_safetensors_uses_expected_e4m3_header_dtype(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "model.safetensors"
            save_file(
                {"blocks.0.weight": torch.ones((2, 2), dtype=torch.float8_e4m3fn)},
                path,
            )
            result = validate_raw_fp8_dit_checkpoint([path])
            self.assertEqual(result["fp8_tensors"], 1)


if __name__ == "__main__":
    unittest.main()