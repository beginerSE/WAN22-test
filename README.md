# Irodori-TTS API Server (デプロイガイド)

ReelAnimeAI用のIrodori-TTS音声合成APIサーバーの設定ガイドです。
Irodori-TTSはFlow Matchingベースの日本語TTSモデルです。

- 本体モデル: https://github.com/Aratako/Irodori-TTS
- OpenAI互換APIサーバー: https://github.com/Aratako/Irodori-TTS-Server

このアプリは、Irodori-TTS-Serverが公開する OpenAI 互換エンドポイント
`POST /v1/audio/speech` を呼び出します。サーバー自体のコードはこのリポジトリには
含めず、上記の公式サーバーをそのままデプロイして利用します。

## 1. サーバーのデプロイ

公式の `Irodori-TTS-Server` を Cloud Run にデプロイします。
既定はGPUクォータが不要なCPU版で、必要に応じてGPU版へ切り替えられます。

**Google Cloud Run (CPU / GPU) へのデプロイは、このディレクトリに一式を用意しています:**

- `DEPLOY.md` — 手順書（前提・コマンド・動作確認・コスト・トラブルシュート）
- `deploy.sh` — API有効化 → ビルド → デプロイまでの一括スクリプト
- `Dockerfile` / `cloudbuild.yaml` — 公式サーバーをCPUまたはCUDA構成でビルドする設定

既定のCPU構成:
- CPU 8
- メモリ 32GiB
- 同時合成 1

GPU版へ切り替える場合の推奨GPUは NVIDIA L4 (24GB VRAM) 以上です。

起動するとOpenAI互換の音声合成エンドポイントが利用可能になります:

```
POST /v1/audio/speech
Content-Type: application/json

{
  "model": "irodori-tts",
  "input": "読み上げたいテキスト",
  "voice": "<voices/ に配置した音声名>",
  "response_format": "wav",
  "speed": 1.0
}
```

レスポンスは音声バイナリ（WAV）です。

## 2. カスタム音声（Voice ID）の追加

Irodori-TTS-Serverの `voices/` ディレクトリに参照音声ファイルを配置すると、
その名前を `voice` フィールド（このアプリの「Irodori Voice ID」）として指定できます。
管理画面の話者作成/編集フォームで TTS Provider を `Irodori-TTS` にすると
「Irodori Voice ID」入力欄が表示されます。

### 専用ページでの参照音声アップロード（ボイスクローン）

専用ページ `/irodori-tts` では Voice ID の入力欄の代わりに、参照音声ファイルを
直接アップロードしてボイスクローンができます。

- ユーザーが選んだ音声ファイルはブラウザ側で base64 データURLとして読み込まれ、
  `irodoriReferenceAudio`（+ `irodoriReferenceFilename`）として送信されます。
- サーバーは参照音声がある場合、Irodori-TTS-Server の
  `POST /v1/audio/voices`（multipart: `file` + 自動生成した `voice_id=ref_{userId}_{ts}`）
  にアップロードし、返ってきた voice id を `/v1/audio/speech` の `voice` に指定します。
- 合成後は `finally` ブロックで一時 voice を `DELETE /v1/audio/voices/{id}` で
  ベストエフォート削除します（サーバーの `voices/` を汚さないステートレス方式）。
- 元ファイルの MIME / 拡張子はデータURLから引き継がれます。空ファイルや 25MB 超の
  参照音声は 400 エラーで拒否されます。
- 推奨: 単一話者・低ノイズ・10〜30秒程度の WAV。未指定ならサーバー既定の音声が使われます。
- 管理画面の話者・ボイスエディタ・動画エディタは従来通り `Irodori Voice ID` を使用します
  （参照音声がある場合は参照音声が優先されます）。

## 3. 環境変数の設定

ReelAnimeAI側（このアプリ）で以下の環境変数を設定してください:

| 変数名 | 必須 | 説明 |
|--------|------|------|
| `IRODORI_TTS_API_URL` | 任意 | デプロイしたIrodori-TTS-ServerのベースURL（例: `https://irodori-tts-xxxx.run.app`）。未設定や503時はHuggingFaceにフォールバック |
| `IRODORI_TTS_API_KEY` | 任意 | サーバー側でBearer認証を有効にしている場合のAPIキー |
| `HF_TOKEN`（または `HUGGINGFACE_TOKEN`） | 任意 | HuggingFaceフォールバック時のトークン（ZeroGPUのquota緩和用） |
| `IRODORI_HF_SPACE` | 任意 | フォールバック先Spaceの上書き（既定: `Aratako/Irodori-TTS-500M-v3-Demo`） |

### HuggingFaceフォールバック

セルフホストのIrodori-TTS-Serverが **503を返した場合**（音声参照のアップロード時／
`/v1/audio/speech` 呼び出し時のいずれも）、サーバーに到達できない場合、または
`IRODORI_TTS_API_URL` が未設定の場合、合成リクエストは自動的に公開HuggingFace Space
`Aratako/Irodori-TTS-500M-v3-Demo`（`@gradio/client` 経由）にフォールバックします。
503以外のHTTPエラーは従来どおり500を返します（フォールバックしません）。

- 対応パラメーター: num_steps / cfg_formulation / cfg_text_scale / cfg_speaker_scale /
  cfg_min_t / cfg_max_t / 参照音声（voice cloning）
- Space側で未対応のため無視されるパラメーター: cfg_caption_scale, t_schedule_mode,
  sway_coeff, lora_adapter, instructions, response_format, chunk_min_chars, speed
- SpaceはZeroGPU（順番待ち・低速）のため、あくまで最終手段です。

## 4. 動作確認

1. `IRODORI_TTS_API_URL` を設定してアプリを再起動
2. 管理画面 → 話者管理 で TTS Provider に `Irodori-TTS` を選び、
   `Irodori Voice ID` にサーバーへ配置した音声名を入力して話者を作成
3. ボイスエディタ/動画エディタでその話者を選び、音声生成を実行

## 5. 詳細パラメーターの指定

専用ページ `/irodori-tts` の「詳細設定（全パラメーター）」を開くと、Irodori-TTS-Serverが
受け付ける全パラメーターを指定できます。空欄の項目はサーバー側の既定値が使われます。

| パラメーター | 説明 |
|--------------|------|
| `response_format` | 出力フォーマット（wav / mp3 / opus / flac / aac） |
| `num_steps` | Flow Matching のステップ数（1〜120 程度、多いほど高品質・低速） |
| `cfg_text_scale` | テキスト条件のCFG強度 |
| `cfg_speaker_scale` | 参照話者条件のCFG強度 |
| `cfg_caption_scale` | キャプション/スタイル条件のCFG強度（VoiceDesign用） |
| `cfg_formulation` | CFG方式（independent / joint / alternating） |
| `cfg_min_t` / `cfg_max_t` | CFGが有効になるタイムステップ範囲 |
| `t_schedule_mode` | タイムステップスケジュール（linear / sway） |
| `sway_coeff` | Swayサンプリングの係数（例: -1.0） |
| `chunk_min_chars` | 長文分割時のチャンク最小文字数 |
| `lora_adapter` | 動的に読み込むLoRAアダプター（none / base / アダプター名） |
| `instructions` | VoiceDesign用のスタイル指示（キャプション） |

これらはフロントエンドから `irodoriParams` オブジェクトとして送信され、サーバー側で
許可リストに従って `/v1/audio/speech` のリクエストボディへマージされます（未指定の項目は送信しません）。

各パラメーターの既定値は Irodori-TTS モデルリポジトリ（https://github.com/Aratako/Irodori-TTS）に
準拠しています（`num_steps`=40 [1〜120]、`cfg_text_scale`=3.0、`cfg_speaker_scale`=5.0、
`cfg_caption_scale`=4.0 [各 0〜10]、`cfg_min_t`=0.5、`cfg_max_t`=1.0、`sway_coeff`=-1.0 [-1〜1.5]）。

## 6. 感情表現の絵文字（Emoji Style Control）

Irodori-TTS は入力テキスト中の絵文字で声の表現（感情・非言語表現）を制御できます。
専用ページ `/irodori-tts` の「感情表現の絵文字サンプル」を開くと、モデルリポジトリの
`gradio_emoji_palette.py` に準拠した 45 種類の絵文字（囁き・吐息・笑い・泣き声・怒り など）を
ボタンで挿入できます。絵文字はテキストのカーソル位置に挿入され、そのまま `text` として
`/v1/audio/speech` に送られます（専用のAPIパラメーターは不要）。

## 補足

- 速度(`speed`)は 0.25〜4.0 の範囲でサーバーへ送信されます。
- `response_format` に応じて、フロントエンドへ返すデータURLのMIMEタイプが切り替わります
  （wav→audio/wav, mp3→audio/mpeg, opus→audio/ogg, flac→audio/flac, aac→audio/aac）。
- 詳細パラメーターを指定しない場合、合成結果はqwen3プロバイダーと同じく
  `{ audio: "data:audio/wav;base64,..." }` 形式でフロントエンドへ返されます。
