# Wan 2.2 S2V 自前推論サーバー (GCP セットアップ手順)

ReelVoices の Wan S2V（アバター口パク動画）を fal.ai を使わずに自前 GPU サーバーで生成するための一式です。
アプリ側の API 契約は [`docs/wan-s2v-self-hosted-api.md`](../docs/wan-s2v-self-hosted-api.md) を参照してください。

## 構成ファイル

| ファイル | 役割 |
|---|---|
| `server.py` | FastAPI サーバー（`POST /v1/jobs` / `GET /v1/jobs/{id}` / `GET /readyz`） |
| `inference.py` | Wan2.2-S2V-14B 推論エンジン（DiffSynth-Studio 使用、常駐ロード） |
| `requirements.txt` | Python 依存 |
| `setup.sh` | インスタンス上で実行するセットアップスクリプト |
| `wan-s2v.service` | systemd サービス定義（自動起動・自動再起動） |
| `Caddyfile` | HTTPS リバースプロキシ設定（Let's Encrypt 自動） |
| `.env.example` | サーバー側環境変数のテンプレート |

## 必要なもの

- GCP プロジェクト（課金有効）
- GPU クォータ（コンソール → IAM と管理 → 割り当て → 「GPUs (all regions)」を 1 以上に申請）
- GCS バケット（生成動画の受け渡し用）
- （HTTPS 化する場合）ドメイン 1 つ

### GPU の選び方

| GPU | マシンタイプ | VRAM | 設定 | 料金目安 |
|---|---|---|---|---|
| A100 80GB | `a2-ultragpu-1g` | 80GB | `VRAM_MODE=none`（Cloud Run用コードはL4限定） | 約 $5/h（Spot $1.5〜2/h） |
| L4 | `g2-standard-8` | 24GB | `VRAM_MODE=cpu_fp8`、RAM 32GiB以上 | 約 $0.7/h（Spot $0.2〜0.3/h） |

まず Spot の L4 で動作確認 → 品質・速度を見て A100 に上げるのがおすすめです。

## 1. GCS バケットの作成

```bash
gcloud storage buckets create gs://YOUR_BUCKET \
  --location=asia-northeast1 --uniform-bucket-level-access
```

## 2. GCE インスタンス作成

```bash
gcloud compute instances create wan-s2v-server \
  --zone=asia-northeast1-a \
  --machine-type=g2-standard-8 \
  --accelerator=type=nvidia-l4,count=1 \
  --image-family=pytorch-latest-gpu \
  --image-project=deeplearning-platform-release \
  --boot-disk-size=200GB \
  --provisioning-model=SPOT \
  --instance-termination-action=STOP \
  --maintenance-policy=TERMINATE \
  --scopes=cloud-platform
```

- `pytorch-latest-gpu`（Deep Learning VM）なら CUDA/ドライバ/PyTorch 導入済み
- `--scopes=cloud-platform` が必要です。署名付き URL の発行は IAM Credentials API (SignBlob) を
  経由するため、`storage-rw` のような限定スコープだとアップロードは成功しても**署名に失敗**します。
  実際のアクセス権はスコープではなく下記の IAM 設定で絞ります
- Spot は突然停止されます。常時稼働が必要なら `--provisioning-model=SPOT` の行を外してください

初回 SSH 時に「NVIDIA ドライバをインストールしますか?」と聞かれたら `y` を入力。

### 署名付き URL の権限

デフォルトのサービスアカウントは署名鍵を持たないため、どちらかを行います:

**方法 A（推奨）: IAM SignBlob を使う**
インスタンスのサービスアカウントに、自分自身への `roles/iam.serviceAccountTokenCreator` と、
バケットへの書き込み権限を付与します（スコープが `cloud-platform` であることが前提）:

```bash
SA=$(gcloud compute instances describe wan-s2v-server --zone=asia-northeast1-a \
  --format='value(serviceAccounts[0].email)')
# 自分自身の署名 (SignBlob) を許可
gcloud iam service-accounts add-iam-policy-binding "$SA" \
  --member="serviceAccount:$SA" --role="roles/iam.serviceAccountTokenCreator"
# バケットへのオブジェクト書き込みを許可
gcloud storage buckets add-iam-policy-binding gs://YOUR_BUCKET \
  --member="serviceAccount:$SA" --role="roles/storage.objectAdmin"
```

設定後、**必ず一度スモークテスト**をしてください（インスタンス上で）:

```bash
cd /opt/wan-s2v-server && sudo -u wan ./venv/bin/python - <<'EOF'
import os
from google.cloud import storage
b = storage.Client().bucket(os.environ.get("GCS_BUCKET") or open(".env").read().split("GCS_BUCKET=")[1].splitlines()[0])
blob = b.blob("wan-s2v/smoke-test.txt")
blob.upload_from_string("ok")
print("signed url:", blob.generate_signed_url(version="v4", expiration=3600)[:80], "...")
EOF
```

**方法 B: サービスアカウント鍵 JSON を配置**し、`.env` に
`GOOGLE_APPLICATION_CREDENTIALS=/opt/wan-s2v-server/sa-key.json` を追加。

## 3. サーバーのセットアップ

ローカル（またはこのリポジトリのシェル）から一式を転送して実行:

```bash
gcloud compute scp --recurse wan-s2v-server/ wan-s2v-server:~/ --zone=asia-northeast1-a
gcloud compute ssh wan-s2v-server --zone=asia-northeast1-a
# --- 以下インスタンス上 ---
sudo mkdir -p /opt/wan-s2v-server && sudo cp -r ~/wan-s2v-server/* /opt/wan-s2v-server/
cd /opt/wan-s2v-server
sudo bash setup.sh
sudo nano .env        # API_TOKEN(長いランダム文字列) と GCS_BUCKET を設定
sudo systemctl enable --now wan-s2v
journalctl -u wan-s2v -f   # 初回はモデル DL+ロードで 10〜30 分
```

`API_TOKEN` の生成例: `openssl rand -hex 32`

動作確認:

```bash
curl http://127.0.0.1:8000/readyz
# → {"ok":true,"queue_size":0}
```

## 4. HTTPS 化（Caddy、推奨）

Bearer トークンが平文で流れるため、必ず HTTPS で公開してください。

1. ドメインの A レコードをインスタンスの外部 IP に向ける
2. ファイアウォールで 80/443 を開放:

```bash
gcloud compute firewall-rules create allow-wan-https \
  --allow=tcp:80,tcp:443 --target-tags=wan-s2v \
  && gcloud compute instances add-tags wan-s2v-server \
       --tags=wan-s2v --zone=asia-northeast1-a
```

3. インスタンス上で Caddy をインストールし、`Caddyfile` のドメインを書き換えて配置:

```bash
sudo apt install -y debian-keyring debian-archive-keyring apt-transport-https curl
curl -1sLf 'https://dl.cloudsmith.io/public/caddy/stable/gpg.key' | sudo gpg --dearmor -o /usr/share/keyrings/caddy-stable-archive-keyring.gpg
curl -1sLf 'https://dl.cloudsmith.io/public/caddy/stable/debian.deb.txt' | sudo tee /etc/apt/sources.list.d/caddy-stable.list
sudo apt update && sudo apt install -y caddy
sudo cp /opt/wan-s2v-server/Caddyfile /etc/caddy/Caddyfile   # ドメインを自分のものに編集
sudo systemctl reload caddy
```

## 5. ReelVoices（Replit）側の設定

Replit のシークレットに以下を追加すると、Wan S2V が自動でこのサーバーを使うようになります
（優先順: HF Space → 自前サーバー → fal）:

- `WAN_S2V_API_URL` = `https://wan.example.com`（末尾スラッシュなし）
- `WAN_S2V_API_TOKEN` = サーバー側 `.env` の `API_TOKEN` と同じ値

## 動作テスト（手動）

```bash
TOKEN=your-api-token
BASE=https://wan.example.com

# 小さな画像と MP3 を base64 化して投入
IMG="data:image/png;base64,$(base64 -w0 test.png)"
AUD="data:audio/mpeg;base64,$(base64 -w0 test.mp3)"
JOB=$(curl -s -X POST "$BASE/v1/jobs" \
  -H "Authorization: Bearer $TOKEN" -H "Content-Type: application/json" \
  -d "{\"image\":\"$IMG\",\"audio\":\"$AUD\",\"prompt\":\"A person talking naturally\",\"resolution\":\"480p\",\"num_frames\":80}" \
  | python3 -c 'import sys,json;print(json.load(sys.stdin)["job_id"])')

# ポーリング
watch -n 10 "curl -s '$BASE/v1/jobs/$JOB' -H 'Authorization: Bearer $TOKEN'"
```

## 運用のコツ

- **コスト削減**: 使わないときは停止。`gcloud compute instances stop wan-s2v-server --zone=...`
  停止中はアプリが自動で fal（または HF Space）にフォールバックするのでサービスは止まりません。
- **夜間自動停止**: Cloud Scheduler + インスタンススケジュールで自動 start/stop 可能。
- **Spot 停止対策**: 停止されたら手動 or スケジュールで再起動。処理中だったジョブはサーバー再起動で
  消えますが、アプリ側はポーリングの 404 で失敗と判定しストーンを自動返還します。
- **ジョブが `processing` のまま長時間止まる場合**: `journalctl -u wan-s2v -f` で工程とOOMを確認。
  L4は`.env`に`VRAM_MODE=cpu_fp8`、`VRAM_PREPARE_THRESHOLD_GIB=6`を設定します。
  RAMが32GiBの場合は`convert_dit_to_raw_fp8.py --model-dir /opt/models/Wan2.2-S2V-14B`を
  一度実行し、`CPU_FP8_REQUIRE_PRECONVERTED=1`と
  `WAN_DIT_PATTERN=raw-fp8/diffusion_pytorch_model*.safetensors`も設定します。
- `VRAM_MODE=disk`はモデルとoffloadキャッシュを高速ローカルSSDに置ける場合だけ使用できます。
  GCS FUSEやネットワークディスクをoffload先にしないでください。

## トラブルシューティング

| 症状 | 原因と対処 |
|---|---|
| `401` が返る | `WAN_S2V_API_TOKEN` と `.env` の `API_TOKEN` の不一致 |
| モデルロードでhost RAM OOM・停止 | RAMを32GiB以上にし、L4ではDiTを事前変換済みraw FP8にする / A100構成に変更 |
| 推論中にCUDA OOM | まず480pにし、`VRAM_PREPARE_THRESHOLD_GIB`を下げてactivation領域を増やす |
| `video_url` がダウンロードできない | 署名付き URL の権限不足 → 上記「署名付き URL の権限」 |
| DiffSynth の API エラー | バージョン差異。`inference.py` 冒頭のコメントと DiffSynth-Studio の examples/wanvideo を参照して調整 |
