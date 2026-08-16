# Cloud Run (GPU) + Git 連携デプロイ手順

GCE ではなく **Cloud Run** に、**GitHub リポジトリ連携（push で自動デプロイ）** で
Wan 2.2 S2V サーバーを立てる手順です。コマンドはすべて GCP コンソールの
**Cloud Shell**（または gcloud 導入済みローカル）で実行できます。

## Cloud Run 特有の前提・制約（重要）

| 項目 | 内容 |
|---|---|
| GPU | **NVIDIA L4 (24GB) のみ**。`OFFLOAD=1 FP8=1` 前提（Dockerfile でデフォルト設定済み） |
| リージョン | GPU 対応リージョンのみ（例: `us-central1`, `asia-southeast1`。東京 `asia-northeast1` は 2026 年時点で要確認: `gcloud run regions list` とドキュメント参照） |
| インスタンス数 | **`--max-instances 1` 必須**。ジョブ状態をメモリで持つため、複数台に分かれるとポーリングが 404 になります |
| モデル重み | ~30GB はイメージに入れない。**GCS バケットをボリュームマウント**して `/models` から読む |
| コールドスタート | `min-instances 0` だと起動+モデルロードに 10 分以上。ロード中は 503 を返し、アプリは fal へフォールバックします |
| GPU クォータ | 「Cloud Run Admin API — Total Nvidia L4 GPU allocation, per region」の割り当て申請が必要な場合あり |

## 0. 事前準備（API 有効化・変数）

```bash
gcloud config set project YOUR_PROJECT_ID
gcloud services enable run.googleapis.com cloudbuild.googleapis.com \
  artifactregistry.googleapis.com iamcredentials.googleapis.com \
  secretmanager.googleapis.com

REGION=us-central1          # GPU 対応リージョン
BUCKET=your-wan-bucket      # 動画受け渡し + モデル置き場
```

## 1. GCS バケット作成 & モデル重みの配置

```bash
gcloud storage buckets create gs://$BUCKET --location=$REGION --uniform-bucket-level-access
```

モデル (~30GB) は Cloud Shell のディスクに入らないため、**一時 VM 経由**でバケットに置きます:

```bash
gcloud compute instances create model-dl --zone=${REGION}-a \
  --machine-type=e2-standard-4 --boot-disk-size=120GB --scopes=storage-rw
gcloud compute ssh model-dl --zone=${REGION}-a
# --- VM 上 ---
pip install -U "huggingface_hub[cli]"
huggingface-cli download Wan-AI/Wan2.2-S2V-14B --local-dir ./Wan2.2-S2V-14B
gcloud storage rsync -r ./Wan2.2-S2V-14B gs://YOUR_BUCKET/Wan2.2-S2V-14B
exit
# --- VM 削除 (以後不要) ---
gcloud compute instances delete model-dl --zone=${REGION}-a --quiet
```

## 2. API トークンを Secret Manager に登録

```bash
openssl rand -hex 32 | tr -d '\n' | gcloud secrets create wan-api-token --data-file=-
# 値の確認 (Replit 側にも同じ値を設定するので控えておく)
gcloud secrets versions access latest --secret=wan-api-token
```

## 3. GitHub リポジトリ連携（push で自動デプロイ）

1. このリポジトリ（`wan-s2v-server/` を含む）を GitHub に push しておく
   （Replit の Git ペインから GitHub 連携で push できます）
2. GCP コンソール → **Cloud Run → サービスを作成** → 「**リポジトリから継続的にデプロイする**」
3. **Cloud Build の設定**:
   - GitHub アカウントを認証してリポジトリを選択、ブランチ `^main$`
   - ビルドタイプ: **Dockerfile**
   - Dockerfile のパス: **`wan-s2v-server/Dockerfile`**、ビルドコンテキスト: `wan-s2v-server/`
4. サービス設定はいったん仮で作成し、直後に下のコマンドで上書きするのが確実です

（コンソールを使わない場合は `gcloud builds triggers create github ...` でも同等の連携が作れます）

## 4. サービス設定（GPU・ボリューム・環境変数）

初回デプロイ後、以下で本設定を適用します:

```bash
gcloud beta run services update wan-s2v \
  --region=$REGION \
  --gpu=1 --gpu-type=nvidia-l4 \
  --cpu=8 --memory=32Gi \
  --no-cpu-throttling \
  --max-instances=1 --min-instances=0 \
  --concurrency=10 \
  --timeout=300 \
  --add-volume=name=models,type=cloud-storage,bucket=$BUCKET \
  --add-volume-mount=volume=models,mount-path=/models \
  --set-env-vars=GCS_BUCKET=$BUCKET,MODEL_DIR=/models/Wan2.2-S2V-14B,OFFLOAD=1,FP8=1,NUM_STEPS=30 \
  --set-secrets=API_TOKEN=wan-api-token:latest \
  --startup-probe=httpGet.path=/healthz,initialDelaySeconds=60,periodSeconds=30,failureThreshold=60
```

ポイント:
- `--timeout=300` で十分です（重い処理は非同期。HTTP リクエスト自体は投入とポーリングだけ）
- `--startup-probe` の `failureThreshold=60` でモデルロード（10〜30 分）を待てるようにしています
- `min-instances=0` は使わない間は無料ですが、最初のリクエストで長いコールドスタートが発生します。
  集中的に使う期間だけ `--min-instances=1` に変更すると快適です（L4 常時稼働で月 $500 前後）

## 5. 署名付き URL の権限

Cloud Run のサービスアカウントに、自己署名 (SignBlob) とバケット書き込みを許可します:

```bash
SA=$(gcloud run services describe wan-s2v --region=$REGION \
  --format='value(spec.template.spec.serviceAccountName)')
# 空の場合はデフォルト SA: PROJECT_NUMBER-compute@developer.gserviceaccount.com
gcloud iam service-accounts add-iam-policy-binding "$SA" \
  --member="serviceAccount:$SA" --role="roles/iam.serviceAccountTokenCreator"
gcloud storage buckets add-iam-policy-binding gs://$BUCKET \
  --member="serviceAccount:$SA" --role="roles/storage.objectAdmin"
gcloud secrets add-iam-policy-binding wan-api-token \
  --member="serviceAccount:$SA" --role="roles/secretmanager.secretAccessor"
```

## 6. 動作確認と Replit 側の設定

```bash
URL=$(gcloud run services describe wan-s2v --region=$REGION --format='value(status.url)')
echo $URL
curl "$URL/healthz"    # ロード中は 503 / 完了後 {"ok":true,...}
```

Replit のシークレットに設定:
- `WAN_S2V_API_URL` = 上記 `$URL`（例: `https://wan-s2v-xxxx-uc.a.run.app`）
- `WAN_S2V_API_TOKEN` = 手順 2 のトークン

以後は **GitHub の main に push するだけで自動的に再ビルド＆デプロイ**されます。

## GCE との使い分け

| | Cloud Run | GCE (README.md) |
|---|---|---|
| GPU | L4 のみ | L4 / A100 など自由 |
| 運用 | push で自動デプロイ・HTTPS 自動・停止も自動 | 手動 (systemd + Caddy) |
| コスト | 使った分だけ (scale to zero) | Spot なら安いが起動/停止は自分で管理 |
| 品質/速度 | L4 + 量子化なので遅め | A100 なら高速・高品質 |

まず Cloud Run で運用し、速度や品質が足りなければ GCE + A100 に移行するのが良い流れです。

## トラブルシューティング

| 症状 | 対処 |
|---|---|
| デプロイで GPU エラー | GPU 対応リージョンか確認・L4 クォータを申請 |
| 起動プローブ失敗で落ちる | モデルロードが遅い。`failureThreshold` を増やす / ログで OOM 確認 |
| `/healthz` が 503 のまま | ログ確認: `gcloud run services logs read wan-s2v --region=$REGION`。`worker failed:` が出ていれば `MODEL_DIR` のパスやマウントを確認 |
| 署名付き URL エラー | 手順 5 の IAM。反映に数分かかることがあります |
| ポーリングが 404 になる | `--max-instances=1` になっているか確認（複数インスタンスはメモリ状態を共有できません） |
