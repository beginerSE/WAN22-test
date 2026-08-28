# Wan 2.2 S2V 推論サーバー — Cloud Run (GPU: NVIDIA L4) 用
#
# モデル重み (~30GB) はイメージに含めず、GCS ボリュームマウント (/models) から読みます。
# README-cloudrun.md の手順に従ってデプロイしてください。

# DiffSynth 2.x imports torch.nn.attention.flex_attention, which is available
# from PyTorch 2.5 onward.
FROM pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime

RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg \
    && useradd --create-home --uid 10001 appuser \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
# torch はCUDA互換のベースイメージ同梱版を使う。
RUN pip install --no-cache-dir -r requirements.txt

COPY server.py inference.py checkpoint_utils.py convert_dit_to_raw_fp8.py ./

# Cloud Run 環境向けデフォルト (デプロイ時の環境変数で上書き可)
ENV WORK_DIR=/tmp/wan-s2v \
    MODEL_DIR=/models/Wan2.2-S2V-14B \
    MODEL_LOAD_TIMEOUT_SEC=1800 \
    VRAM_MODE=cpu_fp8 \
    VRAM_PREPARE_THRESHOLD_GIB=6 \
    CPU_FP8_REQUIRE_PRECONVERTED=1 \
    WAN_DIT_PATTERN=raw-fp8/diffusion_pytorch_model*.safetensors \
    PYTHONUNBUFFERED=1

USER appuser

# Cloud Run は $PORT を注入する
CMD ["sh", "-c", "exec uvicorn server:app --host 0.0.0.0 --port ${PORT:-8080}"]
