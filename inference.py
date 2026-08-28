"""
Wan 2.2 S2V (Speech-to-Video) 推論エンジン
==========================================

DiffSynth-Studio の WanVideoPipeline を使って Wan2.2-S2V-14B を実行します。
モデルはサーバー起動時に一度だけロードし、常駐させます。

Cloud Run L4ではモデルをCPU RAM上にFP8で保持し、GPU上ではBF16に変換して
計算します。GCS FUSEをレイヤーごとのdisk offload先には使用しません。
"""

from __future__ import annotations

import os
import json
import logging
import subprocess
import threading
import time
from contextlib import contextmanager
from importlib import metadata
from glob import glob
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Optional, TypeVar

from checkpoint_utils import validate_raw_fp8_dit_checkpoint

MODEL_ID = os.environ.get("MODEL_ID", "Wan-AI/Wan2.2-S2V-14B")
MODEL_DIR = os.environ.get("MODEL_DIR", "")
VRAM_MODE = os.environ.get("VRAM_MODE", "cpu_fp8").strip().lower()
VRAM_PREPARE_THRESHOLD_GIB = float(os.environ.get("VRAM_PREPARE_THRESHOLD_GIB", "6"))
DISK_OFFLOAD_LOCAL_SSD = os.environ.get("DISK_OFFLOAD_LOCAL_SSD", "0") == "1"
CPU_FP8_REQUIRE_PRECONVERTED = os.environ.get("CPU_FP8_REQUIRE_PRECONVERTED", "0") == "1"
WAN_DIT_PATTERN = os.environ.get(
    "WAN_DIT_PATTERN",
    "diffusion_pytorch_model*.safetensors",
)
MODEL_LOAD_RESOURCE_LOG_INTERVAL_SEC = float(
    os.environ.get("MODEL_LOAD_RESOURCE_LOG_INTERVAL_SEC", "15")
)
NUM_STEPS = int(os.environ.get("NUM_STEPS", "40"))
EXPECTED_VERSIONS = {
    "torch": "2.5.1",
    "diffsynth": "2.1.5",
    "transformers": "4.49.0",
}
SUPPORTED_VRAM_MODES = {"cpu_fp8", "disk", "none"}

# アプリ契約: num_frames は 16fps 換算
FPS = 16
T = TypeVar("T")
log = logging.getLogger("wan-s2v-inference")
REQUIRED_MODEL_PATTERNS = (
    "diffusion_pytorch_model*.safetensors",
    "models_t5_umt5-xxl-enc-bf16.pth",
    "wav2vec2-large-xlsr-53-english/model.safetensors",
    "Wan2.1_VAE.pth",
)

# 解像度: S2V は入力画像のアスペクト比に追従させる。面積の上限を解像度別に定義
RESOLUTION_AREA = {
    "480p": 480 * 832,
    "720p": 720 * 1280,
}


def _fit_size(width: int, height: int, max_area: int) -> tuple[int, int]:
    """アスペクト比を保ちつつ max_area 以下・16 の倍数に丸める。"""
    scale = min(1.0, (max_area / (width * height)) ** 0.5)
    w = max(16, int(width * scale) // 16 * 16)
    h = max(16, int(height * scale) // 16 * 16)
    return w, h


def _runtime_version(value: str) -> str:
    return value.split("+", 1)[0]


def _validate_runtime_versions(torch_version: str, diffsynth_version: str, transformers_version: str) -> None:
    actual = {
        "torch": torch_version,
        "diffsynth": diffsynth_version,
        "transformers": transformers_version,
    }
    mismatches = [
        f"{name}={actual[name]} (required {required})"
        for name, required in EXPECTED_VERSIONS.items()
        if _runtime_version(actual[name]) != required
    ]
    if mismatches:
        raise RuntimeError(
            "unsupported inference dependency versions: "
            + ", ".join(mismatches)
            + "; rebuild from the pinned requirements and Docker base image"
        )


def _build_vram_config(torch: Any, mode: str) -> dict[str, Any]:
    if mode == "none":
        return {}
    if mode == "disk":
        if not DISK_OFFLOAD_LOCAL_SSD:
            raise RuntimeError(
                "VRAM_MODE=disk requires DISK_OFFLOAD_LOCAL_SSD=1 and a fast local SSD; "
                "never use GCS FUSE as DiffSynth's per-layer disk offload store"
            )
        return {
            "offload_dtype": "disk",
            "offload_device": "disk",
            "onload_dtype": torch.bfloat16,
            "onload_device": "cpu",
            "preparing_dtype": torch.bfloat16,
            "preparing_device": "cuda",
            "computation_dtype": torch.bfloat16,
            "computation_device": "cuda",
        }
    if mode != "cpu_fp8":
        raise RuntimeError(
            f"unsupported VRAM_MODE={mode!r}; expected one of {sorted(SUPPORTED_VRAM_MODES)}"
        )
    # The model is stored in host RAM as FP8, but every layer is converted to
    # BF16 before it reaches CUDA. This intentionally avoids FP8 CUDA kernels.
    return {
        "offload_dtype": torch.float8_e4m3fn,
        "offload_device": "cpu",
        "onload_dtype": torch.float8_e4m3fn,
        "onload_device": "cpu",
        "preparing_dtype": torch.bfloat16,
        "preparing_device": "cuda",
        "computation_dtype": torch.bfloat16,
        "computation_device": "cuda",
    }


def _cgroup_memory_limit_gib() -> Optional[float]:
    for path in (Path("/sys/fs/cgroup/memory.max"), Path("/sys/fs/cgroup/memory/memory.limit_in_bytes")):
        try:
            value = path.read_text().strip()
            if value != "max":
                size = int(value)
                if size < (1 << 60):
                    return round(size / (1024 ** 3), 2)
        except (FileNotFoundError, OSError, ValueError):
            continue
    return None


def _process_rss_gib() -> Optional[float]:
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                return round(int(line.split()[1]) / (1024 ** 2), 2)
    except (FileNotFoundError, OSError, ValueError, IndexError):
        pass
    return None


def _cgroup_memory_snapshot() -> dict[str, Optional[float] | int]:
    snapshot: dict[str, Optional[float] | int] = {
        "current_gib": None,
        "anon_gib": None,
        "file_gib": None,
        "shmem_gib": None,
        "oom": 0,
        "oom_kill": 0,
    }
    try:
        current = int(Path("/sys/fs/cgroup/memory.current").read_text().strip())
        snapshot["current_gib"] = round(current / (1024 ** 3), 2)
    except (FileNotFoundError, OSError, ValueError):
        pass
    try:
        stats = {}
        for line in Path("/sys/fs/cgroup/memory.stat").read_text().splitlines():
            name, value = line.split()
            stats[name] = int(value)
        for key in ("anon", "file", "shmem"):
            if key in stats:
                snapshot[f"{key}_gib"] = round(stats[key] / (1024 ** 3), 2)
    except (FileNotFoundError, OSError, ValueError):
        pass
    try:
        events = {}
        for line in Path("/sys/fs/cgroup/memory.events").read_text().splitlines():
            name, value = line.split()
            events[name] = int(value)
        snapshot["oom"] = events.get("oom", 0)
        snapshot["oom_kill"] = events.get("oom_kill", 0)
    except (FileNotFoundError, OSError, ValueError):
        pass
    return snapshot


@contextmanager
def _resource_usage_monitor(stage: str) -> Iterator[None]:
    stop = threading.Event()

    def report() -> None:
        started = time.monotonic()
        while not stop.is_set():
            memory = _cgroup_memory_snapshot()
            log.info(
                "resource stage=%s elapsed_sec=%.1f rss_gib=%s "
                "cgroup_current_gib=%s anon_gib=%s file_gib=%s shmem_gib=%s "
                "oom=%s oom_kill=%s",
                stage,
                time.monotonic() - started,
                _process_rss_gib(),
                memory["current_gib"],
                memory["anon_gib"],
                memory["file_gib"],
                memory["shmem_gib"],
                memory["oom"],
                memory["oom_kill"],
            )
            stop.wait(max(1.0, MODEL_LOAD_RESOURCE_LOG_INTERVAL_SEC))

    thread = threading.Thread(
        target=report,
        name=f"{stage}-resource-monitor",
        daemon=True,
    )
    thread.start()
    try:
        yield
    finally:
        stop.set()
        thread.join(timeout=2)


def _progress_iterator(
    iterable: Iterable[T],
    report: Callable[[str, int, Optional[int], Optional[int]], None],
) -> Iterator[T]:
    """Report real denoising progress and the combined post-denoise boundary."""
    total = len(iterable)  # type: ignore[arg-type]
    report("inference", 10, 0, total)
    for index, item in enumerate(iterable):
        yield item
        completed = index + 1
        report("inference", 10 + int((completed / max(total, 1)) * 80), completed, total)
    # DiffSynth performs S2V latent post-processing, VAE loading, and VAE
    # decoding after this boundary. It does not expose finer truthful hooks.
    report("postprocessing_video", 91, total, total)


def _limit_audio_to_video_duration(
    audio: Any,
    *,
    sample_rate: int,
    num_frames: int,
) -> tuple[Any, bool]:
    max_samples = max(1, int(round((num_frames / FPS) * sample_rate)))
    if len(audio) <= max_samples:
        return audio, False
    return audio[:max_samples], True


def _mux_audio_checked(
    *,
    silent_video_path: Path,
    audio_path: Path,
    final_path: Path,
) -> None:
    result = subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-i", str(silent_video_path),
            "-i", str(audio_path),
            "-c:v", "copy",
            "-c:a", "aac",
            "-b:a", "192k",
            "-map", "0:v:0",
            "-map", "1:a:0",
            str(final_path),
        ],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        details = (result.stderr or result.stdout or "no ffmpeg output")[-1500:]
        raise RuntimeError(
            f"ffmpeg audio mux failed with exit code {result.returncode}: {details}"
        )
    if not final_path.is_file() or final_path.stat().st_size == 0:
        raise RuntimeError("ffmpeg audio mux produced no MP4 output")


def _validate_output_mp4(path: Path, *, expected_frames: int) -> None:
    result = subprocess.run(
        [
            "ffprobe",
            "-v", "error",
            "-count_frames",
            "-show_entries", "stream=codec_type,nb_read_frames",
            "-of", "json",
            str(path),
        ],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        details = (result.stderr or result.stdout or "no ffprobe output")[-1500:]
        raise RuntimeError(
            f"ffprobe output validation failed with exit code {result.returncode}: {details}"
        )
    try:
        streams = json.loads(result.stdout)["streams"]
        video_streams = [stream for stream in streams if stream.get("codec_type") == "video"]
        audio_streams = [stream for stream in streams if stream.get("codec_type") == "audio"]
        actual_frames = int(video_streams[0]["nb_read_frames"])
    except (KeyError, IndexError, TypeError, ValueError, json.JSONDecodeError) as error:
        raise RuntimeError(f"invalid ffprobe output for final MP4: {result.stdout[-1500:]}") from error
    if len(video_streams) != 1 or len(audio_streams) != 1:
        raise RuntimeError(
            f"final MP4 must contain one video and one audio stream; "
            f"found video={len(video_streams)} audio={len(audio_streams)}"
        )
    if actual_frames != expected_frames:
        raise RuntimeError(
            f"final MP4 contains {actual_frames} video frames; expected {expected_frames}"
        )


class WanS2VEngine:
    """Wan2.2-S2V-14B を常駐ロードして推論するエンジン。"""

    def __init__(self, load_stage_callback: Optional[Callable[[str], None]] = None) -> None:
        report = load_stage_callback or (lambda _stage: None)
        report("validating_runtime")
        import torch

        versions = {
            "torch": torch.__version__,
            "diffsynth": metadata.version("diffsynth"),
            "transformers": metadata.version("transformers"),
        }
        cuda_version = torch.version.cuda
        cuda_available = torch.cuda.is_available()
        gpu_name = torch.cuda.get_device_name(0) if cuda_available else None
        log.info(
            "runtime torch=%s diffsynth=%s transformers=%s cuda=%s available=%s gpu=%s "
            "vram_mode=%s prepare_threshold_gib=%.1f ram_limit_gib=%s",
            versions["torch"], versions["diffsynth"], versions["transformers"],
            cuda_version, cuda_available, gpu_name, VRAM_MODE, VRAM_PREPARE_THRESHOLD_GIB,
            _cgroup_memory_limit_gib(),
        )
        _validate_runtime_versions(
            versions["torch"], versions["diffsynth"], versions["transformers"]
        )
        if not cuda_available or not cuda_version:
            raise RuntimeError("CUDA GPU is unavailable; Wan S2V requires one NVIDIA L4")
        if "L4" not in gpu_name:
            raise RuntimeError(f"unsupported GPU {gpu_name!r}; Wan S2V Cloud Run service requires NVIDIA L4")
        if VRAM_MODE not in SUPPORTED_VRAM_MODES:
            raise RuntimeError(
                f"unsupported VRAM_MODE={VRAM_MODE!r}; expected one of {sorted(SUPPORTED_VRAM_MODES)}"
            )
        if VRAM_MODE == "none":
            raise RuntimeError("VRAM_MODE=none cannot fit Wan2.2-S2V-14B on NVIDIA L4")
        if VRAM_PREPARE_THRESHOLD_GIB <= 0:
            raise RuntimeError("VRAM_PREPARE_THRESHOLD_GIB must be greater than zero")
        memory_limit_gib = _cgroup_memory_limit_gib()
        if VRAM_MODE == "cpu_fp8" and memory_limit_gib is not None and memory_limit_gib < 30:
            raise RuntimeError(
                f"VRAM_MODE=cpu_fp8 requires at least 30GiB host RAM; "
                f"container limit is {memory_limit_gib}GiB"
            )

        report("importing_diffsynth")
        from diffsynth.pipelines.wan_video import (
            ModelConfig,
            WanVideoPipeline,
            WanVideoUnit_S2V,
        )

        self.torch = torch
        self.WanVideoUnit_S2V = WanVideoUnit_S2V
        self.runtime = {
            **versions,
            "cuda": cuda_version,
            "gpu": gpu_name,
            "vram_mode": VRAM_MODE,
            "model_storage": "cpu_ram_fp8" if VRAM_MODE == "cpu_fp8" else "local_ssd",
            "cuda_compute_dtype": "bfloat16",
            "vram_prepare_threshold_gib": VRAM_PREPARE_THRESHOLD_GIB,
            "memory_limit_gib": memory_limit_gib,
        }
        if not MODEL_DIR:
            raise RuntimeError("MODEL_DIR must point to a local Wan2.2-S2V-14B model directory")

        model_dir = Path(MODEL_DIR)
        report("validating_model_files")
        if not model_dir.is_dir():
            raise FileNotFoundError(f"MODEL_DIR is not a directory: {model_dir}")

        def require_files(pattern: str) -> str | list[str]:
            matches = sorted(glob(str(model_dir / pattern)))
            if not matches:
                raise FileNotFoundError(f"Required model files not found: {model_dir / pattern}")
            empty = [path for path in matches if Path(path).stat().st_size == 0]
            if empty:
                raise RuntimeError(f"Required model file is empty: {empty[0]}")
            return matches[0] if len(matches) == 1 else matches

        vram_config = _build_vram_config(torch, VRAM_MODE)

        # DiffSynth 2.x official Wan2.2-S2V model layout.
        dit_paths = require_files(WAN_DIT_PATTERN)
        dit_path_list = [
            Path(path) for path in (dit_paths if isinstance(dit_paths, list) else [dit_paths])
        ]
        if VRAM_MODE == "cpu_fp8" and CPU_FP8_REQUIRE_PRECONVERTED:
            checkpoint_info = validate_raw_fp8_dit_checkpoint(dit_path_list)
            self.runtime["dit_checkpoint"] = "raw_fp8_e4m3fn"
            self.runtime["dit_checkpoint_files"] = checkpoint_info["files"]
            self.runtime["dit_checkpoint_tensors"] = checkpoint_info["tensors"]
            log.info("validated preconverted raw FP8 DiT checkpoint %s", checkpoint_info)

        model_configs = [
            ModelConfig(path=dit_paths, **vram_config),
            ModelConfig(path=require_files(REQUIRED_MODEL_PATTERNS[1]), **vram_config),
            ModelConfig(path=require_files(REQUIRED_MODEL_PATTERNS[2]), **vram_config),
            ModelConfig(path=require_files(REQUIRED_MODEL_PATTERNS[3]), **vram_config),
        ]
        tokenizer_dir = model_dir / "google" / "umt5-xxl"
        audio_processor_dir = model_dir / "wav2vec2-large-xlsr-53-english"
        if not tokenizer_dir.is_dir():
            raise FileNotFoundError(f"Tokenizer directory not found: {tokenizer_dir}")
        if not audio_processor_dir.is_dir():
            raise FileNotFoundError(f"Audio processor directory not found: {audio_processor_dir}")

        report("building_pipeline")
        with _resource_usage_monitor("building_pipeline"):
            self.pipe = WanVideoPipeline.from_pretrained(
                torch_dtype=torch.bfloat16,
                device="cuda",
                model_configs=model_configs,
                tokenizer_config=ModelConfig(path=str(tokenizer_dir)),
                audio_processor_config=ModelConfig(path=str(audio_processor_dir)),
                vram_limit=VRAM_PREPARE_THRESHOLD_GIB,
            )
        log.info(
            "pipeline loaded vram_mode=%s prepare_threshold_gib=%.1f ram_rss_gib=%s "
            "cuda_free_gib=%.2f cuda_total_gib=%.2f",
            VRAM_MODE,
            VRAM_PREPARE_THRESHOLD_GIB,
            _process_rss_gib(),
            torch.cuda.mem_get_info("cuda")[0] / (1024 ** 3),
            torch.cuda.mem_get_info("cuda")[1] / (1024 ** 3),
        )
        report("pipeline_loaded")

    def runtime_info(self) -> dict[str, Any]:
        return dict(self.runtime)

    def generate(
        self,
        *,
        image_path: Path,
        audio_path: Path,
        prompt: str,
        resolution: str,
        num_frames: int,
        seed: Optional[int],
        out_dir: Path,
        progress_callback: Optional[Callable[[str, int, Optional[int], Optional[int]], None]] = None,
    ) -> Path:
        import librosa
        import numpy as np
        import soundfile as sf
        from PIL import Image
        from diffsynth.utils.data import save_video

        def report(stage: str, percent: int, step: Optional[int] = None, total: Optional[int] = None) -> None:
            if progress_callback:
                progress_callback(stage, percent, step, total)

        def progress_bar(iterable: Iterable[T]) -> Iterator[T]:
            return _progress_iterator(iterable, report)

        stage = "loading_audio"
        try:
            report(stage, 2)
            input_audio, sample_rate = librosa.load(str(audio_path), sr=16000, mono=True)
            input_audio = np.asarray(input_audio)
            if input_audio.ndim != 1 or input_audio.size == 0:
                raise ValueError("decoded audio must be a non-empty mono waveform")
            if not np.isfinite(input_audio).all():
                raise ValueError("decoded audio contains NaN or infinity")
            if sample_rate != 16000:
                raise ValueError(f"decoded audio sample rate must be 16000Hz, got {sample_rate}")
            input_audio, was_trimmed = _limit_audio_to_video_duration(
                input_audio,
                sample_rate=sample_rate,
                num_frames=num_frames,
            )
            mux_audio_path = audio_path
            if was_trimmed:
                stage = "trimming_audio"
                report(stage, 3)
                mux_audio_path = out_dir / "trimmed-input.wav"
                sf.write(str(mux_audio_path), input_audio, sample_rate, subtype="PCM_16")
                log.info(
                    "trimmed audio to %.3fs for %d output frames",
                    len(input_audio) / sample_rate,
                    num_frames,
                )

            stage = "loading_image"
            report(stage, 4)
            image = Image.open(image_path).convert("RGB")
            report("resizing_image", 5)
            max_area = RESOLUTION_AREA.get(resolution, RESOLUTION_AREA["480p"])
            width, height = _fit_size(image.width, image.height, max_area)
            image = image.resize((width, height))

            # S2V uses its first generated frame as a reference frame. The API
            # contract uses 4n output frames, so request 4n+1 and drop frame 0.
            pipeline_num_frames = num_frames + 1
            stage = "precomputing_audio_embeddings"
            report(stage, 6)
            audio_embeds, _, num_segments = self.WanVideoUnit_S2V.pre_calculate_audio_pose(
                self.pipe,
                input_audio=input_audio,
                audio_sample_rate=sample_rate,
                num_frames=pipeline_num_frames,
                height=height,
                width=width,
                fps=FPS,
                tiled=True,
            )
            if num_segments != 1 or len(audio_embeds) != 1:
                raise RuntimeError(
                    f"audio preprocessing returned {num_segments} segments; "
                    "a single Wan job must map to exactly one segment"
                )

            stage = "preparing_inference"
            report(stage, 9)
            video_tensor = self.pipe(
                prompt=prompt,
                negative_prompt="static, blurry, distorted face, extra fingers, watermark",
                input_image=image,
                audio_embeds=audio_embeds[0],
                audio_sample_rate=sample_rate,
                num_frames=pipeline_num_frames,
                width=width,
                height=height,
                num_inference_steps=NUM_STEPS,
                seed=seed if seed is not None else 0,
                progress_bar_cmd=progress_bar,
                output_type="floatpoint",
            )

            stage = "materializing_frames"
            report(stage, 94)
            video = self.pipe.vae_output_to_video(video_tensor)
            if len(video) != pipeline_num_frames:
                raise RuntimeError(
                    f"Wan pipeline returned {len(video)} frames; expected {pipeline_num_frames}"
                )

            stage = "encoding_video"
            report(stage, 96)
            silent_path = out_dir / "silent.mp4"
            save_video(
                video[1:],
                str(silent_path),
                fps=FPS,
                quality=5,
            )
            if not silent_path.is_file() or silent_path.stat().st_size == 0:
                raise RuntimeError("video encoder produced no silent MP4 output")

            stage = "muxing_audio"
            report(stage, 97)
            final_path = out_dir / "result.mp4"
            _mux_audio_checked(
                silent_video_path=silent_path,
                audio_path=mux_audio_path,
                final_path=final_path,
            )
            _validate_output_mp4(final_path, expected_frames=num_frames)
            return final_path
        except self.torch.OutOfMemoryError as error:
            raise RuntimeError(
                f"CUDA out of memory during {stage}; use 480p/fewer frames or lower "
                "VRAM_PREPARE_THRESHOLD_GIB"
            ) from error
        except MemoryError as error:
            raise RuntimeError(
                f"host RAM exhausted during {stage}; Cloud Run requires at least 32GiB "
                "for VRAM_MODE=cpu_fp8"
            ) from error
