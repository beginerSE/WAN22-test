"""
Wan 2.2 S2V (Speech-to-Video) 推論エンジン
==========================================

DiffSynth-Studio の WanVideoPipeline を使って Wan2.2-S2V-14B を実行します。
モデルはサーバー起動時に一度だけロードし、常駐させます。

環境変数:
- MODEL_ID        : 任意。デフォルト "Wan-AI/Wan2.2-S2V-14B" (HuggingFace)
- MODEL_DIR       : 任意。ローカルにダウンロード済みモデルのディレクトリ
- OFFLOAD         : 任意。"1" で CPU オフロード有効 (L4 24GB など VRAM が少ない場合は必須)
- FP8             : 任意。"1" で FP8 量子化ロード (VRAM 節約。L4 では推奨)
- NUM_STEPS       : 任意。サンプリングステップ数 (デフォルト 40。速度優先なら 20〜30)

VRAM の目安:
- A100 80GB : OFFLOAD/FP8 なしでそのまま動作
- L4 24GB   : OFFLOAD=1 FP8=1 が必須。速度はかなり落ちます

DiffSynth-Studio の API はバージョン間で変わるため、本ファイルと
requirements.txt は 2.1.3 の Wan2.2 S2V API に固定しています。
"""

from __future__ import annotations

import os
import logging
import subprocess
from pathlib import Path
from typing import Optional

MODEL_ID = os.environ.get("MODEL_ID", "Wan-AI/Wan2.2-S2V-14B")
MODEL_DIR = os.environ.get("MODEL_DIR", "")
OFFLOAD = os.environ.get("OFFLOAD", "0") == "1"
FP8 = os.environ.get("FP8", "0") == "1"
NUM_STEPS = int(os.environ.get("NUM_STEPS", "40"))

# アプリ契約: num_frames は 16fps 換算
FPS = 16
log = logging.getLogger("wan-s2v-inference")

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


def _required_files(root: Path, pattern: str) -> list[str]:
    files = sorted(str(path) for path in root.glob(pattern))
    if not files:
        raise FileNotFoundError(f"モデルファイルがありません: {root / pattern}")
    return files


def _required_path(path: Path) -> str:
    if not path.exists():
        raise FileNotFoundError(f"モデルファイルまたはディレクトリがありません: {path}")
    return str(path)


class WanS2VEngine:
    """Wan2.2-S2V-14B を常駐ロードして推論するエンジン。"""

    def __init__(self) -> None:
        import torch
        import transformers
        from transformers.utils import is_torch_available
        from diffsynth.pipelines.wan_video import ModelConfig, WanVideoPipeline
        from diffsynth.version import __version__ as diffsynth_version

        self.torch = torch
        if not is_torch_available():
            raise RuntimeError(
                f"transformers {transformers.__version__} が PyTorch {torch.__version__} を無効化しました"
            )
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA GPU が利用できません")

        log.info(
            "loading Wan S2V: torch=%s transformers=%s diffsynth=%s offload=%s fp8=%s",
            torch.__version__,
            transformers.__version__,
            diffsynth_version,
            OFFLOAD,
            FP8,
        )

        # DiffSynth 2.x の VRAM 管理。Wan2.2-S2V の公式 low_vram 例と同様、
        # OFFLOAD=1 では checkpoint を起動時に全展開せず disk map から層単位で
        # 読み込む。GCSFuse 上の約30GBを CPU へ一括展開すると起動プローブの
        # 上限を超えるため、L4 構成では disk offload が必須。
        #
        # FP8=1 の場合も計算自体は BF16 のまま、onload/preparing 時の保存精度
        # として FP8 を使う。
        vram_config: dict = {}
        storage_dtype = torch.float8_e4m3fn if FP8 else torch.bfloat16
        if OFFLOAD:
            vram_config = {
                "offload_dtype": "disk",
                "offload_device": "disk",
                "onload_dtype": storage_dtype,
                "onload_device": "cpu",
                "preparing_dtype": storage_dtype,
                "preparing_device": "cuda",
                "computation_dtype": torch.bfloat16,
                "computation_device": "cuda",
            }
            log.info("DiffSynth VRAM mode: disk offload, staging dtype=%s", storage_dtype)
        elif FP8:
            vram_config = {
                "offload_dtype": storage_dtype,
                "offload_device": "cpu",
                "onload_dtype": storage_dtype,
                "onload_device": "cuda",
                "preparing_dtype": storage_dtype,
                "preparing_device": "cuda",
                "computation_dtype": torch.bfloat16,
                "computation_device": "cuda",
            }
            log.info("DiffSynth VRAM mode: CPU FP8 offload")

        if MODEL_DIR:
            root = Path(MODEL_DIR)
            model_configs = [
                ModelConfig(path=_required_files(root, "diffusion_pytorch_model*.safetensors"), **vram_config),
                ModelConfig(
                    path=_required_path(root / "wav2vec2-large-xlsr-53-english" / "model.safetensors"),
                    **vram_config,
                ),
                ModelConfig(path=_required_path(root / "models_t5_umt5-xxl-enc-bf16.pth"), **vram_config),
                ModelConfig(path=_required_path(root / "Wan2.1_VAE.pth"), **vram_config),
            ]
            tokenizer_config = ModelConfig(path=_required_path(root / "google" / "umt5-xxl"))
            audio_processor_config = ModelConfig(
                path=_required_path(root / "wav2vec2-large-xlsr-53-english")
            )
            redirect_common_files = False
            log.info("loading model files from %s", root)
        else:
            model_configs = [
                ModelConfig(
                    model_id=MODEL_ID,
                    origin_file_pattern="diffusion_pytorch_model*.safetensors",
                    download_source="huggingface",
                    **vram_config,
                ),
                ModelConfig(
                    model_id=MODEL_ID,
                    origin_file_pattern="wav2vec2-large-xlsr-53-english/model.safetensors",
                    download_source="huggingface",
                    **vram_config,
                ),
                ModelConfig(
                    model_id=MODEL_ID,
                    origin_file_pattern="models_t5_umt5-xxl-enc-bf16.pth",
                    download_source="huggingface",
                    **vram_config,
                ),
                ModelConfig(
                    model_id=MODEL_ID,
                    origin_file_pattern="Wan2.1_VAE.pth",
                    download_source="huggingface",
                    **vram_config,
                ),
            ]
            tokenizer_config = ModelConfig(
                model_id="Wan-AI/Wan2.1-T2V-1.3B",
                origin_file_pattern="google/umt5-xxl/",
                download_source="huggingface",
            )
            audio_processor_config = ModelConfig(
                model_id=MODEL_ID,
                origin_file_pattern="wav2vec2-large-xlsr-53-english/",
                download_source="huggingface",
            )
            redirect_common_files = True
            log.info("MODEL_DIR is unset; loading model files from %s", MODEL_ID)

        vram_limit = None
        if OFFLOAD or FP8:
            total_vram_gib = torch.cuda.mem_get_info("cuda")[1] / (1024**3)
            vram_limit = max(total_vram_gib - 2.0, 1.0)
            log.info("DiffSynth VRAM limit: %.1f GiB", vram_limit)

        self.pipe = WanVideoPipeline.from_pretrained(
            torch_dtype=torch.bfloat16,
            device="cuda",
            model_configs=model_configs,
            tokenizer_config=tokenizer_config,
            audio_processor_config=audio_processor_config,
            redirect_common_files=redirect_common_files,
            vram_limit=vram_limit,
        )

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
    ) -> Path:
        from PIL import Image
        import librosa
        from diffsynth.utils.data import save_video

        # S2V の音声エンコーダ入力は 16kHz mono の波形。
        input_audio, sample_rate = librosa.load(str(audio_path), sr=16000, mono=True)

        image = Image.open(image_path).convert("RGB")
        max_area = RESOLUTION_AREA.get(resolution, RESOLUTION_AREA["480p"])
        width, height = _fit_size(image.width, image.height, max_area)
        image = image.resize((width, height))

        # 外部 API は生成フレーム数（4n）を受け取る。DiffSynth S2V は参照画像を
        # 先頭フレームに含む 4n+1 を要求するため、内部だけ +1 し保存時に除く。
        video = self.pipe(
            prompt=prompt,
            negative_prompt="static, blurry, distorted face, extra fingers, watermark",
            input_image=image,
            input_audio=input_audio,
            audio_sample_rate=sample_rate,
            num_frames=num_frames + 1,
            width=width,
            height=height,
            num_inference_steps=NUM_STEPS,
            seed=seed if seed is not None else 0,
        )

        silent_path = out_dir / "silent.mp4"
        save_video(video[1:], str(silent_path), fps=FPS, quality=7)

        # 元の音声を動画にマックスして最終 mp4 を作る
        final_path = out_dir / "result.mp4"
        subprocess.run(
            [
                "ffmpeg", "-y",
                "-i", str(silent_path),
                "-i", str(audio_path),
                "-c:v", "copy", "-c:a", "aac", "-shortest",
                str(final_path),
            ],
            check=True,
            capture_output=True,
        )
        return final_path
