# Irodori-TTS API サーバー GCP デプロイ手順書

ReelVoices から利用する Irodori-TTS 音声合成 API サーバーを、
自分の Google Cloud (Cloud Run) に立てるための手順です。

- サーバー本体: [Aratako/Irodori-TTS-Server](https://github.com/Aratako/Irodori-TTS-Server)(OpenAI 互換 API)
- モデル: [Aratako/Irodori-TTS-v4-Small](https://huggingface.co/Aratako/Irodori-TTS-v4-Small)(初回起動時に自動ダウンロード。イメージ焼き込みも可)
- 既定は **CPU 版**です。GPU クォータなしでデプロイできます
- このディレクトリの `Dockerfile` は公式サーバーをビルド時に clone し、CPU / CUDA (cu128) の依存関係を選んで構築します

## 0. 前提

| 項目 | 内容 |
|---|---|
| GCP プロジェクト | `dbdapi`（課金が有効になっていること） |
| デプロイ構成 | CPU 8、メモリ 32 GiB、最大1インスタンス（GPU クォータ不要） |
| リージョン | `us-central1` |
| ツール | [gcloud CLI](https://cloud.google.com/sdk/docs/install) インストール & `gcloud auth login` 済み |

CPU 版は NVIDIA L4 の割り当て申請を待たずに実行できます。
GPU 版へ切り替える場合だけ、後述の GPU クォータと `DEPLOY_TARGET=gpu` が必要です。

## 1. 最短デプロイ(スクリプト一発)

Cloud Shell でリポジトリを開き、このディレクトリから実行します:

```bash
gcloud config set project dbdapi
cd irodori-tts-cloudrun

# APIキーを生成し、このCloud Shellセッションに保持します。
# 表示した値はReplitの IRODORI_TTS_API_KEY に設定するため、安全な場所に控えてください。
export API_KEY=$(openssl rand -hex 32)
echo "$API_KEY"

PROJECT_ID=dbdapi \
REGION=us-central1 \
DEPLOY_TARGET=cpu \
API_KEY="$API_KEY" \
bash deploy.sh
```

スクリプトは以下を自動で行います:

1. 必要な API(Cloud Run / Cloud Build / Artifact Registry)の有効化
2. Artifact Registry リポジトリ作成
3. Cloud Build でCPU専用イメージをビルド(モデル焼き込み込みで 30〜60 分程度)
4. Cloud Run にGPUなしでデプロイ

完了するとサービス URL が表示されます。

Cloud Build の標準 Docker builder を使用するため、BuildKit の有効化や追加設定は不要です。
CPU 版のイメージは `irodori-tts:cpu`、GPU 版は `irodori-tts:gpu` として保存されるため、互いに上書きしません。

## 2. 手動デプロイ(コマンドを個別に実行する場合)

```bash
gcloud config set project dbdapi
export PROJECT_ID=dbdapi
export REGION=us-central1
export IMAGE=${REGION}-docker.pkg.dev/${PROJECT_ID}/irodori-tts/irodori-tts:cpu

# 2-1. API 有効化
gcloud services enable run.googleapis.com cloudbuild.googleapis.com \
  artifactregistry.googleapis.com --project $PROJECT_ID

# 2-2. Artifact Registry リポジトリ作成
gcloud artifacts repositories create irodori-tts \
  --repository-format docker --location $REGION --project $PROJECT_ID

# 2-3. ビルド & プッシュ(このディレクトリで実行。モデル焼き込み込み)
gcloud builds submit --project $PROJECT_ID --region $REGION \
  --config cloudbuild.yaml \
  --substitutions "_IMAGE=$IMAGE,_BACKEND=cpu,_PREBAKE_MODEL=true" .

# 2-4. APIキーを Secret Manager に登録(認証を使う場合)
export API_KEY=$(openssl rand -hex 32)
echo "$API_KEY"
gcloud services enable secretmanager.googleapis.com --project $PROJECT_ID
if gcloud secrets describe irodori-tts-api-key --project $PROJECT_ID >/dev/null 2>&1; then
  printf '%s' "$API_KEY" | gcloud secrets versions add irodori-tts-api-key \
    --project $PROJECT_ID --data-file=-
else
  printf '%s' "$API_KEY" | gcloud secrets create irodori-tts-api-key \
    --project $PROJECT_ID --replication-policy automatic --data-file=-
fi
PROJECT_NUMBER=$(gcloud projects describe $PROJECT_ID --format 'value(projectNumber)')
gcloud secrets add-iam-policy-binding irodori-tts-api-key \
  --project $PROJECT_ID \
  --member "serviceAccount:${PROJECT_NUMBER}-compute@developer.gserviceaccount.com" \
  --role roles/secretmanager.secretAccessor

# 2-5. デプロイ(認証なしにする場合は --set-secrets 行を削除)
gcloud beta run deploy irodori-tts \
  --project $PROJECT_ID --region $REGION \
  --image $IMAGE \
  --gpu 0 \
  --cpu 8 --memory 32Gi --port 8088 \
  --timeout 900 --concurrency 1 \
  --min-instances 0 --max-instances 1 \
  --no-cpu-throttling \
  --allow-unauthenticated \
  --set-env-vars "IRODORI_PRELOAD=false,IRODORI_MODEL_DEVICE=cpu,IRODORI_CODEC_DEVICE=cpu,IRODORI_MAX_CONCURRENT_SYNTHESIS=1" \
  --set-secrets "IRODORI_API_KEY=irodori-tts-api-key:latest"

# API_KEY の値は Replit 側の IRODORI_TTS_API_KEY に設定する(echo $API_KEY で確認)
```

## 3. 動作確認

```bash
PROJECT_ID=dbdapi
REGION=us-central1
URL=$(gcloud run services describe irodori-tts --project $PROJECT_ID --region $REGION --format 'value(status.url)')

# ヘルスチェック
curl "$URL/health"

# 音声合成テスト
# 最初の1回はCPU上でのモデル読み込みも含むため、数分かかる場合があります。
curl "$URL/v1/audio/speech" \
  -H "Authorization: Bearer $API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"model":"irodori-tts","input":"こんにちは、CPU版のテストです。","response_format":"wav"}' \
  -o test.wav
```

`test.wav` が再生できれば成功です。

## 4. ReelVoices(このアプリ)との接続

Replit のシークレットに以下を設定します:

| シークレット | 値 |
|---|---|
| `IRODORI_TTS_API_URL` | デプロイで表示されたサービス URL(例: `https://irodori-tts-xxxx.a.run.app`) |
| `IRODORI_TTS_API_KEY` | deploy.sh に渡した API_KEY(認証を設定した場合のみ) |

設定後にアプリを再起動すると、`/irodori-tts` ページ・ボイスエディタからの合成が
自前サーバー経由になります。**本番(reelvoices.app)に反映するには再公開が必要です。**

## 5. コストの目安と節約設定

- `--min-instances 0` なのでリクエストがない間は課金されません(コールドスタートあり)
- CPU とメモリは Cloud Run インスタンスの稼働中のみ課金されます
- CPU版はGPU料金が発生しない代わりに、音声合成に時間がかかります
- モデルはイメージに焼き込まれていますが、最初の合成ではCPUへのモデル読み込みが必要です
- `--concurrency 1` と `IRODORI_MAX_CONCURRENT_SYNTHESIS=1` で、同時合成によるメモリ不足を防ぎます
- 頻繁に使う時間帯だけ `--min-instances 1` にするとコールドスタートを回避できます(常時課金になる点に注意)

## 6. トラブルシューティング

| 症状 | 対処 |
|---|---|
| デプロイ時に GPU quota エラー | CPU版コマンドに `DEPLOY_TARGET=cpu` または `--gpu 0` が含まれているか確認 |
| 最初のリクエストがタイムアウト | CPUでモデルを読み込み中の可能性があります。数分待って再実行 |
| 503 が返る | 起動中 or 過負荷。アプリは自動で HuggingFace Space にフォールバックする |
| 401 が返る | `IRODORI_TTS_API_KEY`(Replit側)と `IRODORI_API_KEY`(Cloud Run側)の不一致 |
| ビルドが遅い/失敗 | `PREBAKE_MODEL=false bash deploy.sh` でモデル焼き込みを無効化(その代わり初回起動時にダウンロードが走る) |

## 7. GPU版へ切り替える場合

GPU クォータが承認された後は、同じスクリプトに `DEPLOY_TARGET=gpu` を指定できます。
GPU版は別タグ `irodori-tts:gpu` へビルドされます。

```bash
PROJECT_ID=dbdapi \
REGION=us-central1 \
DEPLOY_TARGET=gpu \
API_KEY="$API_KEY" \
bash deploy.sh
```

GPU版には Cloud Run の `nvidia-l4` 割り当てと、
`Total Nvidia L4 GPU allocation without zonal redundancy, per project per region` のクォータが必要です。

## 補足: 環境変数(Cloud Run 側)

サーバーの挙動は `IRODORI_` プレフィックスの環境変数で調整できます(詳細は公式 README):

- `IRODORI_API_KEY` — Bearer 認証キー
- `IRODORI_PRELOAD` — GPU版は起動時にモデルをロード。CPU版はCloud Runが先に起動できるよう `false`
- `IRODORI_MODEL_DEVICE=cpu` / `IRODORI_CODEC_DEVICE=cpu` — CPU版で明示的にCPUを使用
- `IRODORI_MAX_CONCURRENT_SYNTHESIS=1` — CPU版では同時合成を1件に制限
- `IRODORI_DEFAULT_NUM_STEPS` — 既定の生成ステップ数(既定 40)
