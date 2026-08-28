import importlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

sys.path.insert(0, str(Path(__file__).parent))


class FakeTorch:
    bfloat16 = "bfloat16"
    float8_e4m3fn = "float8_e4m3fn"


class InferenceConfigurationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        os.environ.setdefault("VRAM_MODE", "cpu_fp8")
        cls.inference = importlib.import_module("inference")

    def test_cpu_fp8_is_host_storage_only_and_cuda_computes_bfloat16(self):
        config = self.inference._build_vram_config(FakeTorch, "cpu_fp8")
        self.assertEqual(config["offload_device"], "cpu")
        self.assertEqual(config["offload_dtype"], FakeTorch.float8_e4m3fn)
        self.assertEqual(config["onload_device"], "cpu")
        self.assertEqual(config["onload_dtype"], FakeTorch.float8_e4m3fn)
        self.assertEqual(config["preparing_device"], "cuda")
        self.assertEqual(config["preparing_dtype"], FakeTorch.bfloat16)
        self.assertEqual(config["computation_device"], "cuda")
        self.assertEqual(config["computation_dtype"], FakeTorch.bfloat16)

    def test_disk_offload_requires_explicit_local_ssd_confirmation(self):
        with mock.patch.object(self.inference, "DISK_OFFLOAD_LOCAL_SSD", False):
            with self.assertRaisesRegex(RuntimeError, "fast local SSD"):
                self.inference._build_vram_config(FakeTorch, "disk")

    def test_disk_offload_uses_no_cpu_fp8_when_explicitly_enabled(self):
        with mock.patch.object(self.inference, "DISK_OFFLOAD_LOCAL_SSD", True):
            config = self.inference._build_vram_config(FakeTorch, "disk")
        self.assertEqual(config["offload_device"], "disk")
        self.assertEqual(config["offload_dtype"], "disk")
        self.assertEqual(config["computation_dtype"], FakeTorch.bfloat16)

    def test_dependency_versions_are_exactly_pinned_at_runtime(self):
        required = self.inference.EXPECTED_VERSIONS
        self.inference._validate_runtime_versions(
            required["torch"] + "+cu124",
            required["diffsynth"],
            required["transformers"],
        )
        with self.assertRaisesRegex(RuntimeError, "unsupported inference dependency versions"):
            self.inference._validate_runtime_versions(
                "2.5.1+cu124",
                "2.1.4",
                "4.49.0",
            )

    def test_progress_iterator_emits_postprocess_boundary_after_denoising(self):
        events = []

        def report(stage, percent, step=None, total=None):
            events.append((stage, percent, step, total))

        self.assertEqual(
            list(self.inference._progress_iterator([1, 2], report)),
            [1, 2],
        )
        self.assertEqual(events[-1], ("postprocessing_video", 91, 2, 2))

    def test_audio_is_trimmed_to_the_requested_video_window(self):
        samples = list(range(160_000))
        limited, was_trimmed = self.inference._limit_audio_to_video_duration(
            samples,
            sample_rate=16_000,
            num_frames=120,
        )
        self.assertTrue(was_trimmed)
        self.assertEqual(len(limited), 120_000)

    def test_short_audio_is_not_padded_or_copied(self):
        samples = [0] * 16_000
        limited, was_trimmed = self.inference._limit_audio_to_video_duration(
            samples,
            sample_rate=16_000,
            num_frames=40,
        )
        self.assertFalse(was_trimmed)
        self.assertIs(limited, samples)

    def test_mux_failure_is_not_silently_ignored(self):
        with mock.patch.object(
            self.inference.subprocess,
            "run",
            return_value=SimpleNamespace(returncode=1, stderr="decoder failed", stdout=""),
        ):
            with self.assertRaisesRegex(RuntimeError, "ffmpeg audio mux failed"):
                self.inference._mux_audio_checked(
                    silent_video_path=Path("silent.mp4"),
                    audio_path=Path("audio.wav"),
                    final_path=Path("result.mp4"),
                )

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "ffmpeg required")
    def test_mux_preserves_all_video_frames_when_audio_is_shorter(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            silent = root / "silent.mp4"
            audio = root / "audio.wav"
            final = root / "result.mp4"
            subprocess.run(
                [
                    "ffmpeg", "-hide_banner", "-loglevel", "error",
                    "-f", "lavfi", "-i", "color=c=black:s=64x64:r=16:d=2.5",
                    "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(silent),
                ],
                check=True,
            )
            subprocess.run(
                [
                    "ffmpeg", "-hide_banner", "-loglevel", "error",
                    "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=16000:duration=1",
                    str(audio),
                ],
                check=True,
            )

            self.inference._mux_audio_checked(
                silent_video_path=silent,
                audio_path=audio,
                final_path=final,
            )
            self.inference._validate_output_mp4(final, expected_frames=40)

            probe = subprocess.run(
                [
                    "ffprobe", "-v", "error", "-count_frames",
                    "-select_streams", "v:0",
                    "-show_entries", "stream=nb_read_frames",
                    "-of", "json", str(final),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            self.assertEqual(
                int(json.loads(probe.stdout)["streams"][0]["nb_read_frames"]),
                40,
            )


if __name__ == "__main__":
    unittest.main()