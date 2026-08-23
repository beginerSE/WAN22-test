# Irodori-TTS-Server を Cloud Run (CPU / GPU) 向けにビルドする Dockerfile
#
# 公式サーバー https://github.com/Aratako/Irodori-TTS-Server を
# ビルド時に clone し、指定された PyTorch バックエンドで構築します。
# Cloud Run の GPU 環境では NVIDIA ドライバがホスト側から提供されるため、
# CUDA ランタイムは PyTorch の cu128 wheel に同梱のもので動作します。
#
# ビルド引数:
#   IRODORI_TTS_BACKEND : cpu (既定) / cu128
#   IRODORI_SERVER_REF  : clone する git ref (既定: main)
#   PREBAKE_MODEL       : "true" にするとモデルをイメージに焼き込み、
#                         コールドスタート時の HuggingFace ダウンロードを回避
#                         (イメージサイズは数GB増加)

FROM python:3.10-slim

ARG IRODORI_TTS_BACKEND=cpu
ARG IRODORI_SERVER_REF=main
ARG PREBAKE_MODEL=false

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    DEBIAN_FRONTEND=noninteractive \
    UV_LINK_MODE=copy \
    UV_PROJECT_ENVIRONMENT=/app/.venv \
    HF_HOME=/models/hf-cache

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        build-essential \
        ca-certificates \
        ffmpeg \
        git \
        libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /usr/local/bin/

# 公式サーバーを clone(ref固定可)
RUN git clone --depth 1 --branch "${IRODORI_SERVER_REF}" \
    https://github.com/Aratako/Irodori-TTS-Server.git /app

# Cloud Build の標準 Docker builder と互換な、ロックファイルに従う依存関係インストール。
# BuildKit 専用の cache mount は使用しない。
RUN uv sync --locked --no-dev --no-editable --extra "${IRODORI_TTS_BACKEND}"

# オプション: モデルをイメージに焼き込む(コールドスタート高速化)
RUN if [ "${PREBAKE_MODEL}" = "true" ]; then \
      /app/.venv/bin/python -c "from huggingface_hub import snapshot_download; \
snapshot_download('Aratako/Irodori-TTS-v4-Small'); \
snapshot_download('Aratako/Semantic-DACVAE-Japanese-32dim')"; \
    fi

# 非rootユーザーで実行(セキュリティ対策)
RUN useradd --create-home --uid 1000 irodori \
    && mkdir -p /models/hf-cache /tmp/irodori \
    && chown -R irodori:irodori /app /models /tmp/irodori
USER irodori

# Cloud Run は PORT 環境変数を注入する。IRODORI_PORT にマッピングして起動。
EXPOSE 8088
CMD ["/bin/sh", "-c", "IRODORI_PORT=${PORT:-8088} exec /app/.venv/bin/python -m irodori_openai_tts"]
