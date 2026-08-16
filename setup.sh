#!/usr/bin/env bash
# =============================================================================
# Wan 2.2 S2V 推論サーバー セットアップスクリプト (GCE インスタンス上で実行)
#
# 前提: Deep Learning VM イメージ (pytorch-latest-gpu) で GPU ドライバ・CUDA・
#       PyTorch が導入済みであること。詳細は README.md 参照。
#
# 使い方:
#   1. このディレクトリ (wan-s2v-server/) をインスタンスの /opt/wan-s2v-server に配置
#   2. sudo bash setup.sh
#   3. /opt/wan-s2v-server/.env を編集 (API_TOKEN, GCS_BUCKET)
#   4. sudo systemctl enable --now wan-s2v
# =============================================================================
set -euo pipefail

INSTALL_DIR=/opt/wan-s2v-server

if [ "$(id -u)" -ne 0 ]; then
  echo "sudo で実行してください: sudo bash setup.sh" >&2
  exit 1
fi

echo "==> 依存パッケージ (ffmpeg) をインストール"
apt-get update -qq
apt-get install -y -qq ffmpeg

echo "==> サービス用ユーザー 'wan' を作成"
id -u wan &>/dev/null || useradd --system --create-home --shell /usr/sbin/nologin wan

echo "==> ${INSTALL_DIR} にファイルを配置"
mkdir -p "$INSTALL_DIR"
if [ "$(pwd)" != "$INSTALL_DIR" ]; then
  cp -r ./* "$INSTALL_DIR"/
fi

echo "==> Python 仮想環境を作成して依存をインストール"
cd "$INSTALL_DIR"
python3 -m venv venv --system-site-packages   # DLVM 同梱の torch を再利用
./venv/bin/pip install --upgrade pip -q
./venv/bin/pip install -r requirements.txt

if [ ! -f "$INSTALL_DIR/.env" ]; then
  cp .env.example .env
  echo "==> .env を作成しました。API_TOKEN と GCS_BUCKET を必ず編集してください:"
  echo "    sudo nano $INSTALL_DIR/.env"
fi

chown -R wan:wan "$INSTALL_DIR"
chmod 600 "$INSTALL_DIR/.env"

echo "==> systemd サービスを登録"
cp wan-s2v.service /etc/systemd/system/wan-s2v.service
systemctl daemon-reload

cat <<'EOS'

セットアップ完了。次の手順:

1. 環境変数を設定:      sudo nano /opt/wan-s2v-server/.env
2. サービス起動:        sudo systemctl enable --now wan-s2v
3. ログ確認:            journalctl -u wan-s2v -f
   (初回はモデルダウンロード + ロードで 10〜30 分かかります)
4. 動作確認:            curl http://127.0.0.1:8000/healthz

HTTPS 公開 (推奨) は README.md の「HTTPS 化 (Caddy)」を参照してください。
EOS
