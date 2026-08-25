"""
Wan 2.2 S2V 自前推論サーバー
============================

ReelVoices アプリの契約 (docs/wan-s2v-self-hosted-api.md) を実装する FastAPI サーバー。

- POST /v1/jobs        : ジョブ投入 (image/audio data URI, prompt, resolution, num_frames, seed?)
- GET  /v1/jobs/{id}   : ステータス取得 (queued/processing/completed/failed)
- GET  /healthz        : ヘルスチェック

環境変数:
- API_TOKEN        : 必須。アプリ側 WAN_S2V_API_TOKEN と同じ値 (Bearer 認証)
- GCS_BUCKET       : 必須。生成動画のアップロード先 GCS バケット名
- GCS_SIGNED_TTL   : 任意。署名付き URL の有効秒数 (デフォルト 86400 = 24h)
- WORK_DIR         : 任意。一時作業ディレクトリ (デフォルト /tmp/wan-s2v)
- MAX_QUEUE        : 任意。キュー上限 (デフォルト 10)

GPU は 1 枚を想定し、推論はワーカースレッド 1 本で直列実行します。
"""

from __future__ import annotations

import base64
import logging
import os
import queue
import re
import shutil
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel, Field

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("wan-s2v-server")

API_TOKEN = os.environ.get("API_TOKEN", "")
GCS_BUCKET = os.environ.get("GCS_BUCKET", "")
# アプリ契約: video_url は完了後最低 1 時間有効であること → 3600 未満は 3600 に切り上げ
GCS_SIGNED_TTL = max(3600, int(os.environ.get("GCS_SIGNED_TTL", "86400")))
WORK_DIR = Path(os.environ.get("WORK_DIR", "/tmp/wan-s2v"))
MAX_QUEUE = int(os.environ.get("MAX_QUEUE", "10"))
JOB_RETENTION_SEC = 6 * 3600  # 完了ジョブのメタデータ保持時間

# 設定不足でもプロセスは起動してポートを開く (Cloud Run は起動失敗だとデプロイ自体が
# 失敗するため)。設定が揃うまで healthz / ジョブ受付は 503 を返す。
CONFIG_ERROR: Optional[str] = None
if not API_TOKEN:
    CONFIG_ERROR = "API_TOKEN が未設定です (アプリ側 WAN_S2V_API_TOKEN と同じ値を設定)"
elif not GCS_BUCKET:
    CONFIG_ERROR = "GCS_BUCKET が未設定です"
if CONFIG_ERROR:
    logging.getLogger("wan-s2v-server").error("CONFIG ERROR: %s", CONFIG_ERROR)

WORK_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="Wan 2.2 S2V self-hosted server")

# ---------------------------------------------------------------------------
# ジョブ管理 (メモリ内。プロセス再起動でジョブは failed 扱い=404 → アプリが返還)
# ---------------------------------------------------------------------------


@dataclass
class Job:
    job_id: str
    status: str = "queued"  # queued | processing | completed | failed
    video_url: Optional[str] = None
    error: Optional[str] = None
    created_at: float = field(default_factory=time.time)
    finished_at: Optional[float] = None


jobs: dict[str, Job] = {}
jobs_lock = threading.Lock()
work_queue: "queue.Queue[tuple[str, 'JobRequest']]" = queue.Queue()

# ワーカー状態: モデルロード完了まで受付を拒否し、ロード失敗を healthz に反映する
worker_ready = threading.Event()
worker_fatal_error: Optional[str] = None


class JobRequest(BaseModel):
    image: str
    audio: str
    prompt: str = Field(min_length=1)
    resolution: str
    num_frames: int
    seed: Optional[int] = None


DATA_URI_RE = re.compile(r"^data:(?P<mime>[\w.+-]+/[\w.+-]+);base64,(?P<b64>.+)$", re.DOTALL)


def decode_data_uri(value: str, *, expect_prefix: str, max_bytes: int) -> tuple[bytes, str]:
    m = DATA_URI_RE.match(value)
    if not m:
        raise HTTPException(400, detail="data URI 形式ではありません")
    mime = m.group("mime")
    if not mime.startswith(expect_prefix):
        raise HTTPException(400, detail=f"MIME タイプが不正です: {mime}")
    try:
        data = base64.b64decode(m.group("b64"), validate=False)
    except Exception:
        raise HTTPException(400, detail="base64 デコードに失敗しました")
    if len(data) > max_bytes:
        raise HTTPException(400, detail="ファイルが大きすぎます")
    if len(data) == 0:
        raise HTTPException(400, detail="空のファイルです")
    return data, mime


def check_auth(authorization: Optional[str]) -> None:
    if CONFIG_ERROR:
        raise HTTPException(503, detail=CONFIG_ERROR)
    if authorization != f"Bearer {API_TOKEN}":
        raise HTTPException(401, detail="unauthorized")


# ---------------------------------------------------------------------------
# エンドポイント
# ---------------------------------------------------------------------------

@app.get("/test")
def test2():
    return {"ok": True, "queue_size": 222}


@app.get("/healthz")
def healthz():
    if CONFIG_ERROR:
        raise HTTPException(503, detail=CONFIG_ERROR)
    if worker_fatal_error:
        raise HTTPException(503, detail=f"worker failed: {worker_fatal_error}")
    if not worker_ready.is_set():
        raise HTTPException(503, detail="model loading")
    return {"ok": True, "queue_size": work_queue.qsize()}


@app.post("/v1/jobs", status_code=201)
def create_job(req: JobRequest, authorization: Optional[str] = Header(None)):
    check_auth(authorization)

    # モデル未ロード / ワーカー死亡中はジョブを受け付けない
    # (受け付けてしまうと永久に queued のままになり、アプリ側の返還が遅延する)
    if worker_fatal_error:
        raise HTTPException(503, detail=f"サーバー初期化に失敗しています: {worker_fatal_error}")
    if not worker_ready.is_set():
        raise HTTPException(503, detail="モデルロード中です。しばらくしてから再試行してください")

    # 入力バリデーション (アプリ契約: resolution 480p/720p, num_frames 40〜120 の 4 の倍数)
    if req.resolution not in ("480p", "720p"):
        raise HTTPException(400, detail="resolution は 480p または 720p")
    if not (40 <= req.num_frames <= 120) or req.num_frames % 4 != 0:
        raise HTTPException(400, detail="num_frames は 40〜120 の 4 の倍数")
    decode_data_uri(req.image, expect_prefix="image/", max_bytes=12 * 1024 * 1024)
    decode_data_uri(req.audio, expect_prefix="audio/", max_bytes=30 * 1024 * 1024)

    if work_queue.qsize() >= MAX_QUEUE:
        raise HTTPException(503, detail="キューが満杯です。しばらくしてから再試行してください")

    job_id = uuid.uuid4().hex
    with jobs_lock:
        jobs[job_id] = Job(job_id=job_id)
    work_queue.put((job_id, req))
    log.info("job %s queued (queue size=%d)", job_id, work_queue.qsize())
    return {"job_id": job_id}


@app.get("/v1/jobs/{job_id}")
def get_job(job_id: str, authorization: Optional[str] = Header(None)):
    check_auth(authorization)
    with jobs_lock:
        job = jobs.get(job_id)
    if job is None:
        raise HTTPException(404, detail="job not found")
    body: dict = {"status": job.status}
    if job.status == "queued":
        # おおまかなキュー位置
        body["queue_position"] = max(work_queue.qsize(), 1)
    if job.video_url:
        body["video_url"] = job.video_url
    if job.error:
        body["error"] = job.error
    return body


# ---------------------------------------------------------------------------
# ワーカー: 推論 → GCS アップロード → 署名付き URL
# ---------------------------------------------------------------------------


def upload_to_gcs_signed(local_path: Path) -> str:
    from google.cloud import storage

    client = storage.Client()
    blob = client.bucket(GCS_BUCKET).blob(f"wan-s2v/{uuid.uuid4().hex}.mp4")
    blob.upload_from_filename(str(local_path), content_type="video/mp4")
    return blob.generate_signed_url(version="v4", expiration=GCS_SIGNED_TTL)


def worker_loop() -> None:
    global worker_fatal_error

    if CONFIG_ERROR:
        # 設定が揃うまでモデルロードはしない (受付も 503 で拒否される)
        log.warning("worker not started: %s", CONFIG_ERROR)
        return

    # 推論モジュールはワーカー起動時に一度だけロード (モデルを常駐させる)
    try:
        from inference import WanS2VEngine

        engine = WanS2VEngine()
    except Exception as e:  # noqa: BLE001
        log.exception("Wan S2V engine failed to load")
        worker_fatal_error = str(e)[:300]
        # 万一すでに受け付けたジョブがあれば failed にして返還を成立させる
        with jobs_lock:
            for job in jobs.values():
                if job.status in ("queued", "processing"):
                    job.status = "failed"
                    job.error = f"server initialization failed: {worker_fatal_error}"
                    job.finished_at = time.time()
        return

    worker_ready.set()
    log.info("Wan S2V engine loaded; worker ready")

    while True:
        job_id, req = work_queue.get()
        with jobs_lock:
            job = jobs.get(job_id)
            if job is None:
                continue
            job.status = "processing"
        job_dir = WORK_DIR / job_id
        job_dir.mkdir(parents=True, exist_ok=True)
        try:
            image_bytes, _ = decode_data_uri(req.image, expect_prefix="image/", max_bytes=12 * 1024 * 1024)
            audio_bytes, _ = decode_data_uri(req.audio, expect_prefix="audio/", max_bytes=30 * 1024 * 1024)
            image_path = job_dir / "input.png"
            audio_path = job_dir / "input.mp3"
            image_path.write_bytes(image_bytes)
            audio_path.write_bytes(audio_bytes)

            t0 = time.time()
            video_path = engine.generate(
                image_path=image_path,
                audio_path=audio_path,
                prompt=req.prompt,
                resolution=req.resolution,
                num_frames=req.num_frames,
                seed=req.seed,
                out_dir=job_dir,
            )
            log.info("job %s generated in %.1fs", job_id, time.time() - t0)

            url = upload_to_gcs_signed(video_path)
            with jobs_lock:
                job.status = "completed"
                job.video_url = url
                job.finished_at = time.time()
            log.info("job %s completed", job_id)
        except Exception as e:  # noqa: BLE001
            log.exception("job %s failed", job_id)
            with jobs_lock:
                job.status = "failed"
                job.error = str(e)[:500]
                job.finished_at = time.time()
        finally:
            shutil.rmtree(job_dir, ignore_errors=True)


def janitor_loop() -> None:
    while True:
        time.sleep(600)
        cutoff = time.time() - JOB_RETENTION_SEC
        with jobs_lock:
            for jid in [j for j, job in jobs.items() if job.finished_at and job.finished_at < cutoff]:
                del jobs[jid]


@app.on_event("startup")
def start_background_threads() -> None:
    threading.Thread(target=worker_loop, daemon=True, name="wan-worker").start()
    threading.Thread(target=janitor_loop, daemon=True, name="janitor").start()
