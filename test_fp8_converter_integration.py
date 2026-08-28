import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

try:
    import torch
    from safetensors.torch import save_file

    from convert_dit_to_raw_fp8 import convert_shard
    from diffsynth.core.loader.model import load_model
except ImportError:
    torch = None
    save_file = None
    convert_shard = None
    load_model = None


@unittest.skipUnless(
    all(value is not None for value in (torch, save_file, convert_shard, load_model)),
    "pinned torch+safetensors+diffsynth environment required",
)
class RawFp8DiffSynthIntegrationTests(unittest.TestCase):
    def test_converted_checkpoint_loads_as_cpu_fp8_through_diffsynth(self):
        class TinyModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = torch.nn.Linear(2, 2)

        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            source = root / "source.safetensors"
            destination = root / "raw-fp8.safetensors"
            save_file(
                {
                    "linear.weight": torch.tensor(
                        [[0.25, -0.5], [1.0, -2.0]],
                        dtype=torch.bfloat16,
                    ),
                    "linear.bias": torch.tensor(
                        [0.125, -0.125],
                        dtype=torch.bfloat16,
                    ),
                },
                source,
            )
            convert_shard(source, destination)
            model = load_model(
                TinyModel,
                str(destination),
                torch_dtype=torch.float8_e4m3fn,
                device="cpu",
                use_disk_map=True,
            )
            self.assertEqual(model.linear.weight.device.type, "cpu")
            self.assertEqual(model.linear.weight.dtype, torch.float8_e4m3fn)
            self.assertEqual(model.linear.bias.dtype, torch.float8_e4m3fn)
            self.assertEqual(
                model.linear.weight.float().tolist(),
                [[0.25, -0.5], [1.0, -2.0]],
            )


if __name__ == "__main__":
    unittest.main()