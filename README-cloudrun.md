# Cloud Run (GPU) + Git 連携デプロイ手順

GCE ではなく **Cloud Run** に、**GitHub リポジトリ連携（push で自動デプロイ）** で
Wan 2.2 S2V サーバーを立てる手順です。コマンドはすべて GCP コンソールの
**Cloud Shell**（または gcloud 導入済みローカル）で実行できます。

## Cloud Run 特有の前提・制約（重要）

| 項目 | 内容 |
|---|---|
| GPU | **NVIDIA L4 (24GB) のみ**。モデルはCPU RAMにFP8で保持し、CUDAではBF16で計算（Dockerfileで設定済み） |
| リージョン | GPU 対応リージョンのみ（例: `us-central1`, `asia-southeast1`。東京 `asia-northeast1` は 2026 年時点で要確認: `gcloud run regions list` とドキュメント参照） |
| インスタンス数 | **`--max-instances 1` 必須**。ジョブ状態をメモリで持つため、複数台に分かれるとポーリングが 404 になります |
| モデル重み | ~30GB はイメージに入れない。公式BF16 DiTを一度だけraw FP8へ変換し、**GCS バケットをボリュームマウント**して起動時に`/models`からCPU RAMへロードする |
| コールドスタート | `min-instances 0` だと起動+モデルロードに 10 分以上。`MODEL_LOAD_TIMEOUT_SEC`（既定1800秒）を超えると工程名付きの失敗状態になります |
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

モデル (~30GB) は Cloud Shell のディスクに入らないため、**一時 VM 経由**でバケットに置きます。
Cloud Run L4の32GiB RAM内で公式BF16 DiTを起動時にFP8変換すると、GCS FUSEのfile cacheと
変換後Tensorが競合してロードが停止します。そのため、VMのローカルディスク上でDiTだけを
一度raw FP8へ変換してからアップロードします。

```bash
gcloud compute instances create model-dl --zone=${REGION}-a \
  --machine-type=e2-highmem-4 --boot-disk-size=120GB --scopes=storage-rw

# このリポジトリをcheckoutしたディレクトリから実行
gcloud compute scp --zone=${REGION}-a \
  wan-s2v-server/checkpoint_utils.py \
  wan-s2v-server/convert_dit_to_raw_fp8.py \
  model-dl:~/

gcloud compute ssh model-dl --zone=${REGION}-a
# --- VM 上 ---
python3 -m pip install --user -U "huggingface_hub[cli]" safetensors
python3 -m pip install --user "torch==2.5.1" \
  --index-url https://download.pytorch.org/whl/cpu
huggingface-cli download Wan-AI/Wan2.2-S2V-14B --local-dir ./Wan2.2-S2V-14B
python3 ~/convert_dit_to_raw_fp8.py --model-dir ./Wan2.2-S2V-14B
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
  --remove-env-vars=OFFLOAD,FP8,VRAM_RESIDENT_LIMIT_GIB \
  --set-env-vars=GCS_BUCKET=$BUCKET,MODEL_DIR=/models/Wan2.2-S2V-14B,MODEL_LOAD_TIMEOUT_SEC=1800,JOB_PRE_FIRST_STEP_TIMEOUT_SEC=1200,JOB_INTER_STEP_TIMEOUT_SEC=600,JOB_POST_INFERENCE_TIMEOUT_SEC=900,JOB_UPLOAD_TIMEOUT_SEC=300,JOB_MAX_RUNTIME_SEC=4500,VRAM_MODE=cpu_fp8,CPU_FP8_REQUIRE_PRECONVERTED=1,WAN_DIT_PATTERN=raw-fp8/diffusion_pytorch_model*.safetensors,VRAM_PREPARE_THRESHOLD_GIB=6,NUM_STEPS=30 \
  --set-secrets=API_TOKEN=wan-api-token:latest \
  --startup-probe=httpGet.path=/readyz,httpGet.port=8080,initialDelaySeconds=10,periodSeconds=10,timeoutSeconds=5,failureThreshold=185
```

ポイント:
- `--timeout=300` で十分です（重い処理は非同期。HTTP リクエスト自体は投入とポーリングだけ）
- HTTP startup probe は約30分50秒待機します。アプリ側の1800秒期限後に `/readyz` が工程名付き503を返すため、Cloud Runが再起動する前にログへ原因が残ります。
- `min-instances=0` は使わない間は無料ですが、最初のリクエストで長いコールドスタートが発生します。
  集中的に使う期間だけ `--min-instances=1` に変更すると快適です（L4 常時稼働で月 $500 前後）
- `VRAM_MODE=cpu_fp8`は重みをCPU RAM上だけFP8で保持し、GPUへ移す時点でBF16へ変換します。
  FP8 CUDA演算は使いません。`VRAM_PREPARE_THRESHOLD_GIB=6`はDiffSynthが次の層をGPUへ
  事前配置するか判断する使用量しきい値であり、厳密な上限ではありません。
- `CPU_FP8_REQUIRE_PRECONVERTED=1`は、DiTが`raw-fp8/`内のraw E4M3 FP8であることを
  payloadを読まずヘッダーだけで検証します。公式BF16を誤って指定した場合は長時間ロードせず即失敗します。
  Kijai/ComfyUIの`fp8_scaled`は`scale_weight`を必要とし、このBF16計算経路とは互換でないため拒否します。
- `/models`のGCS FUSEは起動時のモデル読込元としてだけ使います。DiffSynthのレイヤー単位disk offload先にすると、
  推論中に巨大なリモートI/Oが繰り返され、最初のStepへ進めなくなるため使用禁止です。
- Wan推論はモデル常駐の子プロセスで実行します。最初のStep、Step間、最終Step後、ジョブ全体のいずれかが
  上記期限を超えると、親APIが子プロセスを強制終了してGPUを解放します。対象ジョブは`failed`になり、
  アプリ側でストーンが返還されます。親APIは応答を続け、新しい子プロセスのモデル再ロード完了後に受付を再開します。

### ロード停止の切り分け

`/readyz` の本文には `stage`, `elapsed_seconds`, `completed_stages`, `error`, `runtime` が含まれます。
ready後は`runtime.vram_mode=cpu_fp8`、`runtime.model_storage=cpu_ram_fp8`、
`runtime.dit_checkpoint=raw_fp8_e4m3fn`、`runtime.cuda_compute_dtype=bfloat16`になっていることを確認してください。
`validating_runtime` ならログに記録された PyTorch/CUDA/DiffSynth/Transformers/GPU を確認し、
`validating_model_files` なら `MODEL_DIR` と必須ファイルを確認してください。
`building_pipeline`中は15秒ごとに`rss_gib`、cgroupの`anon_gib`/`file_gib`、
`oom`/`oom_kill`をログ出力します。raw FP8検証を通過後も長時間止まる場合は、Cloud Run と同じマウント設定で
`find /models/Wan2.2-S2V-14B -type f -maxdepth 3 -printf '%s %p\n'` と
`time head -c 4096 /models/Wan2.2-S2V-14B/Wan2.1_VAE.pth >/dev/null` を実行し、
ファイル欠損・0バイト・先頭読み込みの遅延を確認します。依存版は起動ログの `runtime` 行と
`pip show torch diffsynth transformers` で確認できます。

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
curl "$URL/readyz"    # ロード中は 503 / 完了後 {"ok":true,...}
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
| 品質/速度 | L4 + CPU offloadなので遅め（計算自体はBF16） | A100 なら高速 |

まず Cloud Run で運用し、速度や品質が足りなければ GCE + A100 に移行するのが良い流れです。

## トラブルシューティング

| 症状 | 対処 |
|---|---|
| デプロイで GPU エラー | GPU 対応リージョンか確認・L4 クォータを申請 |
| 起動プローブ失敗で落ちる | モデルロードが遅い。`failureThreshold` を増やす / ログで OOM 確認 |
| `/readyz` が 503 のまま | ログ確認: `gcloud run services logs read wan-s2v --region=$REGION`。`worker failed:` が出ていれば `MODEL_DIR` のパスやマウントを確認 |
| 起動時にraw FP8検証エラー | `raw-fp8/`が未作成なら変換ツールを実行。公式BF16やComfyUI `fp8_scaled`を直接指定しない |
| 起動時にhost RAM OOM | Cloud Runが`--memory=32Gi`か、DiTが事前変換済みraw FP8か確認 |
| 推論中にCUDA OOM | まず480pにし、`VRAM_PREPARE_THRESHOLD_GIB`を下げてactivation領域を増やす |
| `VRAM_MODE=disk`が拒否される | Cloud Runでは使用しない。高速ローカルSSDがある環境だけ`DISK_OFFLOAD_LOCAL_SSD=1`を明示 |
| モデルはreadyだがジョブが進まない | 停止期限後に推論子プロセスが終了・再起動します。ログの`worker stalled`に工程、Step、最終進捗からの秒数が出ます |
| 署名付き URL エラー | 手順 5 の IAM。反映に数分かかることがあります |
| ポーリングが 404 になる | `--max-instances=1` になっているか確認（複数インスタンスはメモリ状態を共有できません） |
