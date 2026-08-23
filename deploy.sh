#!/usr/bin/env bash
# Irodori-TTS-Server を Google Cloud Run (CPU / GPU) にデプロイするスクリプト
#
# 使い方:
#   1. gcloud CLI にログイン済みであること (gcloud auth login)
#   2. 下の変数を自分の環境に合わせて編集
#   3. bash deploy.sh
#
# 詳細な手順は DEPLOY.md を参照してください。

set -euo pipefail

# ======== 設定(必要に応じて編集) ========
PROJECT_ID="${PROJECT_ID:?PROJECT_ID を設定してください (例: PROJECT_ID=dbdapi bash deploy.sh)}"
REGION="${REGION:-us-central1}"
SERVICE_NAME="${SERVICE_NAME:-irodori-tts}"
REPO_NAME="${REPO_NAME:-irodori-tts}"        # Artifact Registry リポジトリ名
API_KEY="${API_KEY:-}"                       # Bearer 認証キー(空なら認証なし)
PREBAKE_MODEL="${PREBAKE_MODEL:-true}"       # モデルをイメージに焼き込む(推奨)
DEPLOY_TARGET="${DEPLOY_TARGET:-cpu}"         # cpu (既定) / gpu

case "${DEPLOY_TARGET}" in
  cpu)
    BACKEND="cpu"
    IMAGE_TAG="${IMAGE_TAG:-cpu}"
    CPU="${CPU:-8}"
    MEMORY="${MEMORY:-32Gi}"
    CONCURRENCY="${CONCURRENCY:-1}"
    ENV_VARS="IRODORI_PRELOAD=false,IRODORI_MODEL_DEVICE=cpu,IRODORI_CODEC_DEVICE=cpu,IRODORI_MAX_CONCURRENT_SYNTHESIS=1"
    ACCELERATOR_ARGS=(--gpu 0)
    TARGET_DESCRIPTION="CPU"
    ;;
  gpu)
    BACKEND="cu128"
    IMAGE_TAG="${IMAGE_TAG:-gpu}"
    CPU="${CPU:-8}"
    MEMORY="${MEMORY:-32Gi}"
    CONCURRENCY="${CONCURRENCY:-4}"
    ENV_VARS="IRODORI_PRELOAD=true,IRODORI_MAX_CONCURRENT_SYNTHESIS=1"
    ACCELERATOR_ARGS=(
      --gpu 1
      --gpu-type nvidia-l4
      --no-gpu-zonal-redundancy
    )
    TARGET_DESCRIPTION="GPU: NVIDIA L4"
    ;;
  *)
    echo "エラー: DEPLOY_TARGET は cpu または gpu を指定してください。" >&2
    exit 2
    ;;
esac

IMAGE="${REGION}-docker.pkg.dev/${PROJECT_ID}/${REPO_NAME}/${SERVICE_NAME}:${IMAGE_TAG}"

echo "== 1/4 必要な API を有効化 =="
gcloud services enable \
  run.googleapis.com \
  cloudbuild.googleapis.com \
  artifactregistry.googleapis.com \
  --project "${PROJECT_ID}"

echo "== 2/4 Artifact Registry リポジトリ作成(存在すればスキップ) =="
gcloud artifacts repositories describe "${REPO_NAME}" \
  --location "${REGION}" --project "${PROJECT_ID}" >/dev/null 2>&1 || \
gcloud artifacts repositories create "${REPO_NAME}" \
  --repository-format docker \
  --location "${REGION}" \
  --project "${PROJECT_ID}"

echo "== 3/4 Cloud Build でイメージをビルド & プッシュ =="
# このディレクトリ(Dockerfile / cloudbuild.yaml があるところ)から実行すること
gcloud builds submit \
  --project "${PROJECT_ID}" \
  --region "${REGION}" \
  --config cloudbuild.yaml \
  --substitutions "_IMAGE=${IMAGE},_BACKEND=${BACKEND},_PREBAKE_MODEL=${PREBAKE_MODEL}" \
  .

echo "== 4/4 Cloud Run (${TARGET_DESCRIPTION}) にデプロイ =="
SECRET_ARGS=()
if [ -n "${API_KEY}" ]; then
  # APIキーは平文の環境変数ではなく Secret Manager 経由で渡す
  gcloud services enable secretmanager.googleapis.com --project "${PROJECT_ID}"
  SECRET_NAME="${SERVICE_NAME}-api-key"
  if gcloud secrets describe "${SECRET_NAME}" --project "${PROJECT_ID}" >/dev/null 2>&1; then
    printf '%s' "${API_KEY}" | gcloud secrets versions add "${SECRET_NAME}" \
      --project "${PROJECT_ID}" --data-file=-
  else
    printf '%s' "${API_KEY}" | gcloud secrets create "${SECRET_NAME}" \
      --project "${PROJECT_ID}" --replication-policy automatic --data-file=-
  fi
  PROJECT_NUMBER=$(gcloud projects describe "${PROJECT_ID}" --format 'value(projectNumber)')
  gcloud secrets add-iam-policy-binding "${SECRET_NAME}" \
    --project "${PROJECT_ID}" \
    --member "serviceAccount:${PROJECT_NUMBER}-compute@developer.gserviceaccount.com" \
    --role roles/secretmanager.secretAccessor >/dev/null
  SECRET_ARGS=(--set-secrets "IRODORI_API_KEY=${SECRET_NAME}:latest")
fi

gcloud beta run deploy "${SERVICE_NAME}" \
  --project "${PROJECT_ID}" \
  --region "${REGION}" \
  --image "${IMAGE}" \
  "${ACCELERATOR_ARGS[@]}" \
  --cpu "${CPU}" \
  --memory "${MEMORY}" \
  --port 8088 \
  --timeout 900 \
  --concurrency "${CONCURRENCY}" \
  --min-instances 0 \
  --max-instances 1 \
  --no-cpu-throttling \
  --allow-unauthenticated \
  --set-env-vars "${ENV_VARS}" \
  "${SECRET_ARGS[@]}"

URL=$(gcloud run services describe "${SERVICE_NAME}" \
  --project "${PROJECT_ID}" --region "${REGION}" \
  --format 'value(status.url)')

echo ""
echo "======================================================"
echo "デプロイ完了: ${URL}"
echo "構成: ${TARGET_DESCRIPTION} / イメージ: ${IMAGE}"
echo ""
echo "動作確認:"
echo "  curl ${URL}/health"
echo ""
echo "アプリ側(Replit)に設定するシークレット:"
echo "  IRODORI_TTS_API_URL = ${URL}"
if [ -n "${API_KEY}" ]; then
  echo "  IRODORI_TTS_API_KEY = (deploy.sh に渡した API_KEY)"
fi
echo "======================================================"
