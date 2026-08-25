# Wan 2.2 S2V 推論サーバー — Cloud Run (GPU: NVIDIA L4) 用
#
# モデル重み (~30GB) はイメージに含めず、GCS ボリュームマウント (/models) から読みます。
# README-cloudrun.md の手順に従ってデプロイしてください。

FROM pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime

RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
# torch はベースイメージ同梱のものを使う (requirements に torch は含めない)
RUN pip install --no-cache-dir -r requirements.txt

COPY server.py inference.py ./

# モデルを含めないビルド段階でも、PyTorch が transformers から認識され、
# Wan2.2 S2V の現行 DiffSynth API を import できることを検証する。
RUN python -c "import torch, transformers; from transformers.utils import is_torch_available; from diffsynth.pipelines.wan_video import WanVideoPipeline, ModelConfig; assert is_torch_available(), 'transformers disabled PyTorch'; print('torch', torch.__version__, 'transformers', transformers.__version__)"

# Cloud Run 環境向けデフォルト (デプロイ時の環境変数で上書き可)
ENV WORK_DIR=/tmp/wan-s2v \
    MODEL_DIR=/models/Wan2.2-S2V-14B \
    DIFFSYNTH_SKIP_DOWNLOAD=True \
    OFFLOAD=1 \
    FP8=1 \
    PYTHONUNBUFFERED=1

# Cloud Run は $PORT を注入する
CMD exec uvicorn server:app --host 0.0.0.0 --port ${PORT:-8080}
