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

DiffSynth-Studio のバージョンによって API が変わることがあります。
本ファイルは DiffSynth-Studio >= 1.1 (Wan2.2 S2V 対応版) を想定しています。
うまく動かない場合は requirements.txt のバージョンと
https://github.com/modelscope/DiffSynth-Studio の examples/wanvideo を参照してください。
"""

from __future__ import annotations

import os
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


def _mp3_to_wav(mp3_path: Path, wav_path: Path) -> None:
    subprocess.run(
        ["ffmpeg", "-y", "-i", str(mp3_path), "-ar", "16000", "-ac", "1", str(wav_path)],
        check=True,
        capture_output=True,
    )


class WanS2VEngine:
    """Wan2.2-S2V-14B を常駐ロードして推論するエンジン。"""

    def __init__(self) -> None:
        import torch
        from diffsynth import ModelManager, WanVideoPipeline

        self.torch = torch
        dtype = torch.float8_e4m3fn if FP8 else torch.bfloat16

        model_source = MODEL_DIR if MODEL_DIR else MODEL_ID
        manager = ModelManager(device="cpu" if OFFLOAD else "cuda")
        # Wan2.2 S2V のモデル一式 (DiT / text encoder / VAE / audio encoder) をロード
        manager.load_models([model_source], torch_dtype=dtype)

        self.pipe = WanVideoPipeline.from_model_manager(
            manager,
            torch_dtype=torch.bfloat16,
            device="cuda",
        )
        if OFFLOAD:
            self.pipe.enable_vram_management()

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
        from diffsynth import save_video

        # 音声を 16kHz mono WAV に変換 (S2V の音声エンコーダ入力形式)
        wav_path = out_dir / "input.wav"
        _mp3_to_wav(audio_path, wav_path)

        image = Image.open(image_path).convert("RGB")
        max_area = RESOLUTION_AREA.get(resolution, RESOLUTION_AREA["480p"])
        width, height = _fit_size(image.width, image.height, max_area)
        image = image.resize((width, height))

        video = self.pipe(
            prompt=prompt,
            negative_prompt="static, blurry, distorted face, extra fingers, watermark",
            input_image=image,
            audio_path=str(wav_path),
            num_frames=num_frames,
            width=width,
            height=height,
            num_inference_steps=NUM_STEPS,
            seed=seed if seed is not None else 0,
        )

        silent_path = out_dir / "silent.mp4"
        save_video(video, str(silent_path), fps=FPS, quality=7)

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
