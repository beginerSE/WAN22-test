"""
Wan 2.2 S2V 自前推論サーバー
============================

ReelVoices アプリの契約 (docs/wan-s2v-self-hosted-api.md) を実装する FastAPI サーバー。

- POST /v1/jobs        : ジョブ投入 (image/audio data URI, prompt, resolution, num_frames, seed?)
- GET  /v1/jobs/{id}   : ステータス取得 (queued/processing/completed/failed)
- GET  /readyz         : モデル準備状態の確認

環境変数:
- API_TOKEN        : 必須。アプリ側 WAN_S2V_API_TOKEN と同じ値 (Bearer 認証)
- GCS_BUCKET       : 必須。生成動画のアップロード先 GCS バケット名
- GCS_SIGNED_TTL   : 任意。署名付き URL の有効秒数 (デフォルト 86400 = 24h)
- WORK_DIR         : 任意。一時作業ディレクトリ (デフォルト /tmp/wan-s2v)
- MAX_QUEUE        : 任意。キュー上限 (デフォルト 10)
- MODEL_LOAD_TIMEOUT_SEC : 任意。モデルロード期限 (デフォルト 1800 秒)
- JOB_PRE_FIRST_STEP_TIMEOUT_SEC : 任意。推論開始〜最初のStepの停止判定 (デフォルト 1200 秒)
- JOB_INTER_STEP_TIMEOUT_SEC : 任意。Step間の停止判定 (デフォルト 600 秒)
- JOB_POST_INFERENCE_TIMEOUT_SEC : 任意。最終Step後の停止判定 (デフォルト 900 秒)
- JOB_UPLOAD_TIMEOUT_SEC : 任意。GCSアップロードの停止判定 (デフォルト 300 秒)
- JOB_MAX_RUNTIME_SEC : 任意。1ジョブの絶対期限 (デフォルト 4500 秒)

GPU は 1 枚を想定し、推論は監視対象の子プロセス 1 本で直列実行します。
停止した子プロセスは親APIが強制終了し、GPUを解放してから再起動します。
"""

from __future__ import annotations

import base64
import importlib
import math
import logging
import multiprocessing
import os
import queue
import re
import shutil
import threading
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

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
MODEL_LOAD_TIMEOUT_SEC = max(1, int(os.environ.get("MODEL_LOAD_TIMEOUT_SEC", "1800")))
JOB_PRE_FIRST_STEP_TIMEOUT_SEC = max(1, int(os.environ.get("JOB_PRE_FIRST_STEP_TIMEOUT_SEC", "1200")))
JOB_INTER_STEP_TIMEOUT_SEC = max(1, int(os.environ.get("JOB_INTER_STEP_TIMEOUT_SEC", "600")))
JOB_POST_INFERENCE_TIMEOUT_SEC = max(1, int(os.environ.get("JOB_POST_INFERENCE_TIMEOUT_SEC", "900")))
JOB_UPLOAD_TIMEOUT_SEC = max(1, int(os.environ.get("JOB_UPLOAD_TIMEOUT_SEC", "300")))
JOB_MAX_RUNTIME_SEC = max(1, int(os.environ.get("JOB_MAX_RUNTIME_SEC", "4500")))
WORKER_TERMINATE_GRACE_SEC = max(1, int(os.environ.get("WORKER_TERMINATE_GRACE_SEC", "10")))
JOB_RETENTION_SEC = 6 * 3600  # 完了ジョブのメタデータ保持時間
INFERENCE_ENGINE_IMPORT = "inference:WanS2VEngine"
GCS_UPLOADER_IMPORT = "server:upload_to_gcs_signed"

# 設定不足でもプロセスは起動してポートを開く (Cloud Run は起動失敗だとデプロイ自体が
# 失敗するため)。設定が揃うまで readyz / ジョブ受付は 503 を返す。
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
    stage: str = "queued"
    progress_percent: int = 0
    current_step: Optional[int] = None
    total_steps: Optional[int] = None
    created_at: float = field(default_factory=time.time)
    started_at: Optional[float] = None
    stage_started_at: Optional[float] = None
    inference_started_at: Optional[float] = None
    inference_dispatched_at: Optional[float] = None
    finished_at: Optional[float] = None
    completed_stages: dict[str, float] = field(default_factory=dict)
    last_heartbeat_at: Optional[float] = None


jobs: dict[str, Job] = {}
jobs_lock = threading.Lock()
work_queue: "queue.Queue[tuple[str, 'JobRequest']]" = queue.Queue()

@dataclass
class LoaderState:
    status: str = "loading"  # loading | ready | failed | timed_out
    stage: str = "starting"
    started_at: float = field(default_factory=time.monotonic)
    stage_started_at: float = field(default_factory=time.monotonic)
    completed_stages: dict[str, float] = field(default_factory=dict)
    error: Optional[str] = None
    worker_pid: Optional[int] = None
    runtime: dict[str, Any] = field(default_factory=dict)


worker_ready = threading.Event()
loader_state = LoaderState()
loader_state_lock = threading.Lock()


def reset_loader_state() -> None:
    global loader_state
    worker_ready.clear()
    with loader_state_lock:
        loader_state = LoaderState()


def update_loader_stage(stage: str) -> None:
    now = time.monotonic()
    with loader_state_lock:
        if loader_state.status != "loading":
            return
        previous = loader_state.stage
        if previous != stage:
            loader_state.completed_stages[previous] = round(now - loader_state.stage_started_at, 3)
        loader_state.stage = stage
        loader_state.stage_started_at = now
        elapsed = now - loader_state.started_at
    log.info("model load stage=%s elapsed=%.1fs", stage, elapsed)


def fail_loader(status: str, error: str) -> bool:
    now = time.monotonic()
    with loader_state_lock:
        if loader_state.status != "loading":
            return False
        loader_state.completed_stages[loader_state.stage] = round(now - loader_state.stage_started_at, 3)
        loader_state.status = status
        loader_state.error = error[:500]
    log.error("model load %s: %s", status, error)
    return True


def loader_snapshot() -> dict:
    with loader_state_lock:
        elapsed = max(0, time.monotonic() - loader_state.started_at)
        return {
            "status": loader_state.status,
            "stage": loader_state.stage,
            "elapsed_seconds": round(elapsed, 1),
            "timeout_seconds": MODEL_LOAD_TIMEOUT_SEC,
            "completed_stages": dict(loader_state.completed_stages),
            "error": loader_state.error,
            "worker_pid": loader_state.worker_pid,
            "runtime": dict(loader_state.runtime),
        }


class JobRequest(BaseModel):
    image: str
    audio: str
    prompt: str = Field(min_length=1)
    resolution: str
    num_frames: int
    seed: Optional[int] = None


DATA_URI_RE = re.compile(r"^data:(?P<mime>[\w.+-]+/[\w.+-]+);base64,(?P<b64>.+)$", re.DOTALL)
POSTPROCESS_REMAINING_SECONDS = {
    "materializing_frames": 50,
    "encoding_video": 45,
    "muxing_audio": 20,
    "postprocessing_video": 60,
    "uploading": 15,
}
POST_INFERENCE_STAGES = {
    "materializing_frames",
    "encoding_video",
    "muxing_audio",
    "postprocessing_video",
}
INFERENCE_POSTPROCESS_BUFFER_SECONDS = 60


def estimate_job_timing(job: Job, now: Optional[float] = None) -> dict:
    """Return a conservative ETA only when there is enough measured progress."""
    if job.status != "processing" or job.started_at is None:
        return {}
    current_time = time.time() if now is None else now
    elapsed = max(0.0, current_time - job.started_at)
    remaining: Optional[float] = None

    if (
        job.stage == "inference"
        and job.inference_started_at is not None
        and job.current_step is not None
        and job.total_steps is not None
        and 2 <= job.current_step < job.total_steps
    ):
        inference_elapsed = max(0.0, current_time - job.inference_started_at)
        if inference_elapsed >= 5:
            seconds_per_step = inference_elapsed / job.current_step
            remaining = (
                (job.total_steps - job.current_step) * seconds_per_step
                + INFERENCE_POSTPROCESS_BUFFER_SECONDS
            )
    elif job.stage in POSTPROCESS_REMAINING_SECONDS:
        remaining = POSTPROCESS_REMAINING_SECONDS[job.stage]

    if remaining is None:
        return {}
    remaining_seconds = max(0, math.ceil(remaining))
    total_seconds = max(math.ceil(elapsed), math.ceil(elapsed + remaining_seconds))
    completion = datetime.fromtimestamp(current_time + remaining_seconds, timezone.utc)
    return {
        "estimated_total_seconds": total_seconds,
        "estimated_remaining_seconds": remaining_seconds,
        "estimated_completion_at": completion.isoformat().replace("+00:00", "Z"),
    }


def update_job_progress(
    job: Job,
    stage: str,
    percent: int,
    current_step: Optional[int] = None,
    total_steps: Optional[int] = None,
    now: Optional[float] = None,
) -> None:
    """Advance a job at a real processing boundary and retain stage timings."""
    current_time = time.time() if now is None else now
    if job.stage != stage:
        if job.stage_started_at is not None and job.stage not in ("queued", "completed", "failed"):
            job.completed_stages[job.stage] = round(
                max(0.0, current_time - job.stage_started_at),
                1,
            )
        job.stage = stage
        job.stage_started_at = current_time
    job.progress_percent = max(0, min(100, percent))
    job.current_step = current_step
    job.total_steps = total_steps
    job.last_heartbeat_at = current_time
    if stage == "inference" and job.inference_started_at is None:
        job.inference_started_at = current_time


def job_stall_reason(job: Job, now: Optional[float] = None) -> Optional[str]:
    """Explain why an active job must be killed, or return None."""
    if job.status != "processing" or job.started_at is None:
        return None
    current_time = time.time() if now is None else now
    runtime = max(0.0, current_time - job.started_at)
    if runtime > JOB_MAX_RUNTIME_SEC:
        return f"job exceeded maximum runtime of {JOB_MAX_RUNTIME_SEC}s"

    heartbeat_at = job.last_heartbeat_at or job.started_at
    heartbeat_age = max(0.0, current_time - heartbeat_at)
    if job.inference_dispatched_at is not None and (
        job.stage != "inference" or job.current_step is None or job.current_step <= 0
    ) and job.stage not in (*POST_INFERENCE_STAGES, "uploading"):
        timeout = JOB_PRE_FIRST_STEP_TIMEOUT_SEC
        phase = "before first inference step"
    elif (
        job.stage == "inference"
        and job.current_step is not None
        and job.total_steps is not None
        and job.current_step < job.total_steps
    ):
        timeout = JOB_INTER_STEP_TIMEOUT_SEC
        phase = f"between inference steps ({job.current_step}/{job.total_steps})"
    elif job.stage == "inference" or job.stage in POST_INFERENCE_STAGES:
        timeout = JOB_POST_INFERENCE_TIMEOUT_SEC
        phase = "after inference"
    elif job.stage == "uploading":
        timeout = JOB_UPLOAD_TIMEOUT_SEC
        phase = "during result upload"
    else:
        return None

    if heartbeat_age > timeout:
        return f"worker stalled {phase}: no progress for {int(heartbeat_age)}s (limit {timeout}s)"
    return None


def average_inference_step_seconds(job: Job, now: Optional[float] = None) -> Optional[float]:
    """Return a live Step average only while inference is actually running."""
    if (
        job.stage != "inference"
        or job.inference_started_at is None
        or job.current_step is None
        or job.current_step <= 0
    ):
        return None
    current_time = time.time() if now is None else now
    return round(max(0.0, current_time - job.inference_started_at) / job.current_step, 1)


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


@app.get("/readyz")
@app.get("/healthz", include_in_schema=False)
def readyz():
    if CONFIG_ERROR:
        raise HTTPException(503, detail={"status": "failed", "stage": "configuration", "error": CONFIG_ERROR})
    state = loader_snapshot()
    if state["status"] != "ready":
        raise HTTPException(503, detail=state)
    return {"ok": True, "queue_size": work_queue.qsize(), "model_load": state}


@app.post("/v1/jobs", status_code=201)
def create_job(req: JobRequest, authorization: Optional[str] = Header(None)):
    check_auth(authorization)

    # モデル未ロード / ワーカー死亡中はジョブを受け付けない
    # (受け付けてしまうと永久に queued のままになり、アプリ側の返還が遅延する)
    state = loader_snapshot()
    if state["status"] in ("failed", "timed_out"):
        raise HTTPException(503, detail={"message": "サーバー初期化に失敗しています", "model_load": state})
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
        now = time.time()
        body: dict = {"status": job.status}
        if job.status == "queued":
            # おおまかなキュー位置
            body["queue_position"] = max(work_queue.qsize(), 1)
        if job.video_url:
            body["video_url"] = job.video_url
        if job.error:
            body["error"] = job.error
        body["stage"] = job.stage
        body["progress_percent"] = job.progress_percent
        if job.current_step is not None:
            body["current_step"] = job.current_step
        if job.total_steps is not None:
            body["total_steps"] = job.total_steps
        if job.started_at is not None:
            body["elapsed_seconds"] = max(0, int(now - job.started_at))
        if job.status == "processing" and job.stage_started_at is not None:
            body["stage_elapsed_seconds"] = max(0, int(now - job.stage_started_at))
        if job.completed_stages:
            body["completed_stages"] = dict(job.completed_stages)
        average_step_seconds = average_inference_step_seconds(job, now=now)
        if average_step_seconds is not None:
            body["average_step_seconds"] = average_step_seconds
        body.update(estimate_job_timing(job, now=now))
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


def resolve_import(import_path: str) -> Any:
    module_name, attribute = import_path.split(":", 1)
    return getattr(importlib.import_module(module_name), attribute)


def upload_worker_process(local_path: str, event_queue: Any, uploader_import: str) -> None:
    """Run network upload/signing outside the supervisor so it can be killed."""
    try:
        uploader = resolve_import(uploader_import)
        event_queue.put({
            "type": "upload_completed",
            "video_url": uploader(Path(local_path)),
        })
    except BaseException as error:  # noqa: BLE001
        event_queue.put({
            "type": "upload_failed",
            "error": f"{type(error).__name__}: {error}"[:500],
        })


def inference_worker_process(
    command_queue: Any,
    event_queue: Any,
    engine_import: str = INFERENCE_ENGINE_IMPORT,
) -> None:
    """Own CUDA/model state in a killable spawned process."""
    try:
        engine_class = resolve_import(engine_import)
        engine = engine_class(
            load_stage_callback=lambda stage: event_queue.put({
                "type": "loader_stage",
                "stage": stage,
            }),
        )
    except BaseException as error:  # noqa: BLE001
        event_queue.put({
            "type": "loader_failed",
            "error": f"{type(error).__name__}: {error}"[:500],
        })
        return

    runtime_info = getattr(engine, "runtime_info", lambda: {})()
    event_queue.put({
        "type": "ready",
        "worker_pid": os.getpid(),
        "runtime": runtime_info if isinstance(runtime_info, dict) else {},
    })
    while True:
        command = command_queue.get()
        if command.get("type") == "shutdown":
            return
        if command.get("type") != "generate":
            continue

        job_id = command["job_id"]
        started_at = time.time()
        try:
            def report_progress(
                stage: str,
                percent: int,
                current_step: Optional[int] = None,
                total_steps: Optional[int] = None,
            ) -> None:
                event_queue.put({
                    "type": "progress",
                    "job_id": job_id,
                    "stage": stage,
                    "percent": percent,
                    "current_step": current_step,
                    "total_steps": total_steps,
                })

            video_path = engine.generate(
                image_path=Path(command["image_path"]),
                audio_path=Path(command["audio_path"]),
                prompt=command["prompt"],
                resolution=command["resolution"],
                num_frames=command["num_frames"],
                seed=command["seed"],
                out_dir=Path(command["out_dir"]),
                progress_callback=report_progress,
            )
            event_queue.put({
                "type": "result",
                "job_id": job_id,
                "video_path": str(video_path),
                "elapsed_seconds": round(time.time() - started_at, 1),
            })
        except BaseException as error:  # noqa: BLE001
            event_queue.put({
                "type": "job_failed",
                "job_id": job_id,
                "error": f"{type(error).__name__}: {error}"[:500],
            })


def mark_job_failed(job_id: str, error: str) -> None:
    with jobs_lock:
        job = jobs.get(job_id)
        if job is None or job.status in ("completed", "failed"):
            return
        update_job_progress(job, "failed", job.progress_percent)
        job.status = "failed"
        job.error = error[:500]
        job.finished_at = time.time()


def fail_pending_jobs(error: str) -> None:
    with jobs_lock:
        pending_ids = [
            job_id
            for job_id, job in jobs.items()
            if job.status in ("queued", "processing")
        ]
    for job_id in pending_ids:
        mark_job_failed(job_id, error)


def mark_loader_ready(
    worker_pid: Optional[int] = None,
    runtime: Optional[dict[str, Any]] = None,
) -> bool:
    with loader_state_lock:
        if loader_state.status != "loading":
            return False
        now = time.monotonic()
        loader_state.completed_stages[loader_state.stage] = round(now - loader_state.stage_started_at, 3)
        loader_state.status = "ready"
        loader_state.stage = "ready"
        loader_state.worker_pid = worker_pid
        loader_state.runtime = dict(runtime or {})
    worker_ready.set()
    log.info("Wan S2V engine loaded; worker ready elapsed=%.1fs", loader_snapshot()["elapsed_seconds"])
    return True


def terminate_inference_worker(process: Any) -> None:
    """Terminate and reap the CUDA owner so its GPU context is released."""
    if process is None or not process.is_alive():
        if process is not None:
            process.join(timeout=0)
        return
    process.terminate()
    process.join(timeout=WORKER_TERMINATE_GRACE_SEC)
    if process.is_alive():
        log.error("inference worker ignored terminate; sending SIGKILL")
        process.kill()
        process.join(timeout=5)


def close_process_queues(*queues: Any) -> None:
    for process_queue in queues:
        if process_queue is None:
            continue
        try:
            process_queue.cancel_join_thread()
        except (AttributeError, ValueError):
            pass
        try:
            process_queue.close()
        except (AttributeError, ValueError):
            pass


def terminal_supervisor_cleanup(
    error: str,
    *,
    inference_process: Any = None,
    command_queue: Any = None,
    event_queue: Any = None,
    upload_process: Any = None,
    upload_event_queue: Any = None,
    active_job_dir: Optional[Path] = None,
    loader_status: str = "failed",
) -> None:
    """Leave no child, file, or chargeable job behind on terminal failure."""
    worker_ready.clear()
    if loader_snapshot()["status"] == "loading":
        fail_loader(loader_status, error)
    terminate_inference_worker(upload_process)
    terminate_inference_worker(inference_process)
    close_process_queues(command_queue, event_queue, upload_event_queue)
    if active_job_dir:
        shutil.rmtree(active_job_dir, ignore_errors=True)
    fail_pending_jobs(error)


def start_inference_worker(
    engine_import: str = INFERENCE_ENGINE_IMPORT,
) -> tuple[Any, Any, Any]:
    context = multiprocessing.get_context("spawn")
    command_queue = context.Queue()
    event_queue = context.Queue()
    process = context.Process(
        target=inference_worker_process,
        args=(command_queue, event_queue, engine_import),
        daemon=True,
        name="wan-inference",
    )
    try:
        process.start()
    except BaseException:  # noqa: BLE001
        terminate_inference_worker(process)
        close_process_queues(command_queue, event_queue)
        raise
    log.info("started inference worker pid=%s", process.pid)
    return process, command_queue, event_queue


def start_upload_worker(
    local_path: str,
    uploader_import: str = GCS_UPLOADER_IMPORT,
) -> tuple[Any, Any]:
    context = multiprocessing.get_context("spawn")
    event_queue = context.Queue()
    process = context.Process(
        target=upload_worker_process,
        args=(local_path, event_queue, uploader_import),
        daemon=True,
        name="wan-upload",
    )
    try:
        process.start()
    except BaseException:  # noqa: BLE001
        terminate_inference_worker(process)
        close_process_queues(event_queue)
        raise
    return process, event_queue


def apply_upload_event(job_id: str, event: dict) -> None:
    if event["type"] == "upload_completed":
        with jobs_lock:
            job = jobs.get(job_id)
            if job and job.status == "processing":
                update_job_progress(job, "completed", 100)
                job.status = "completed"
                job.video_url = event["video_url"]
                job.finished_at = time.time()
        log.info("job %s completed", job_id)
    else:
        log.error("job %s upload failed: %s", job_id, event["error"])
        mark_job_failed(job_id, event["error"])


def worker_supervisor_loop(
    *,
    engine_import: str = INFERENCE_ENGINE_IMPORT,
    uploader_import: str = GCS_UPLOADER_IMPORT,
    stop_event: Optional[threading.Event] = None,
) -> None:
    if CONFIG_ERROR:
        log.warning("worker not started: %s", CONFIG_ERROR)
        return

    active_job_id: Optional[str] = None
    active_job_dir: Optional[Path] = None
    upload_process: Optional[Any] = None
    upload_event_queue: Optional[Any] = None
    try:
        process, command_queue, event_queue = start_inference_worker(engine_import)
    except BaseException as error:  # noqa: BLE001
        message = f"failed to start inference worker: {type(error).__name__}: {error}"
        log.exception(message)
        terminal_supervisor_cleanup(message)
        return
    load_deadline = time.monotonic() + MODEL_LOAD_TIMEOUT_SEC

    while True:
        if stop_event is not None and stop_event.is_set():
            terminal_supervisor_cleanup(
                "supervisor stopped",
                inference_process=process,
                command_queue=command_queue,
                event_queue=event_queue,
                upload_process=upload_process,
                upload_event_queue=upload_event_queue,
                active_job_dir=active_job_dir,
            )
            return
        if loader_snapshot()["status"] == "loading" and time.monotonic() > load_deadline:
            state = loader_snapshot()
            fail_loader(
                "timed_out",
                f"model load exceeded {MODEL_LOAD_TIMEOUT_SEC}s while in stage '{state['stage']}'",
            )
            terminal_supervisor_cleanup(
                "inference worker model reload timed out",
                inference_process=process,
                command_queue=command_queue,
                event_queue=event_queue,
                upload_process=upload_process,
                upload_event_queue=upload_event_queue,
                active_job_dir=active_job_dir,
                loader_status="timed_out",
            )
            return

        if not process.is_alive():
            exit_code = process.exitcode
            process.join(timeout=0)
            if active_job_id and upload_process is None:
                mark_job_failed(
                    active_job_id,
                    f"inference worker exited unexpectedly (code {exit_code})",
                )
                if active_job_dir:
                    shutil.rmtree(active_job_dir, ignore_errors=True)
                active_job_id = None
                active_job_dir = None
            if loader_snapshot()["status"] == "loading":
                terminal_supervisor_cleanup(
                    f"inference worker exited during model load (code {exit_code})",
                    inference_process=process,
                    command_queue=command_queue,
                    event_queue=event_queue,
                    upload_process=upload_process,
                    upload_event_queue=upload_event_queue,
                    active_job_dir=active_job_dir,
                )
                return
            log.error("inference worker exited unexpectedly (code %s); restarting", exit_code)
            close_process_queues(command_queue, event_queue)
            reset_loader_state()
            try:
                process, command_queue, event_queue = start_inference_worker(engine_import)
            except BaseException as error:  # noqa: BLE001
                message = f"failed to restart inference worker: {type(error).__name__}: {error}"
                log.exception(message)
                terminal_supervisor_cleanup(
                    message,
                    upload_process=upload_process,
                    upload_event_queue=upload_event_queue,
                    active_job_dir=active_job_dir,
                )
                return
            load_deadline = time.monotonic() + MODEL_LOAD_TIMEOUT_SEC
            continue

        if upload_process is not None:
            try:
                upload_event = upload_event_queue.get_nowait()
            except queue.Empty:
                upload_event = None
            if upload_event is None and not upload_process.is_alive():
                upload_process.join(timeout=1)
                # multiprocessing.Queue may flush just after the child exits.
                try:
                    upload_event = upload_event_queue.get(timeout=0.5)
                except queue.Empty:
                    upload_event = {
                        "type": "upload_failed",
                        "error": f"result upload worker exited unexpectedly (code {upload_process.exitcode})",
                    }
            if upload_event:
                job_id = active_job_id
                if job_id:
                    apply_upload_event(job_id, upload_event)
                if upload_process.is_alive():
                    terminate_inference_worker(upload_process)
                close_process_queues(upload_event_queue)
                if active_job_dir:
                    shutil.rmtree(active_job_dir, ignore_errors=True)
                active_job_id = None
                active_job_dir = None
                upload_process = None
                upload_event_queue = None

        try:
            event = event_queue.get(timeout=0.25)
        except queue.Empty:
            event = None

        if event:
            event_type = event.get("type")
            if event_type == "loader_stage":
                update_loader_stage(event["stage"])
            elif event_type == "loader_failed":
                log.error("Wan S2V engine failed to load: %s", event["error"])
                terminal_supervisor_cleanup(
                    f"server initialization failed: {event['error']}",
                    inference_process=process,
                    command_queue=command_queue,
                    event_queue=event_queue,
                    upload_process=upload_process,
                    upload_event_queue=upload_event_queue,
                    active_job_dir=active_job_dir,
                )
                return
            elif event_type == "ready":
                if not mark_loader_ready(event.get("worker_pid"), event.get("runtime")):
                    terminal_supervisor_cleanup(
                        "inference worker became ready after loader reached a terminal state",
                        inference_process=process,
                        command_queue=command_queue,
                        event_queue=event_queue,
                        upload_process=upload_process,
                        upload_event_queue=upload_event_queue,
                        active_job_dir=active_job_dir,
                    )
                    return
            elif event_type == "progress" and event.get("job_id") == active_job_id:
                with jobs_lock:
                    job = jobs.get(active_job_id)
                    if job and job.status == "processing":
                        update_job_progress(
                            job,
                            event["stage"],
                            event["percent"],
                            event.get("current_step"),
                            event.get("total_steps"),
                        )
            elif event_type == "job_failed" and event.get("job_id") == active_job_id:
                log.error("job %s failed in inference worker: %s", active_job_id, event["error"])
                mark_job_failed(active_job_id, event["error"])
                terminate_inference_worker(process)
                close_process_queues(command_queue, event_queue)
                if active_job_dir:
                    shutil.rmtree(active_job_dir, ignore_errors=True)
                active_job_id = None
                active_job_dir = None
                reset_loader_state()
                try:
                    process, command_queue, event_queue = start_inference_worker(engine_import)
                except BaseException as error:  # noqa: BLE001
                    message = f"failed to restart inference worker: {type(error).__name__}: {error}"
                    log.exception(message)
                    terminal_supervisor_cleanup(message)
                    return
                load_deadline = time.monotonic() + MODEL_LOAD_TIMEOUT_SEC
                continue
            elif event_type == "result" and event.get("job_id") == active_job_id:
                job_id = active_job_id
                log.info("job %s generated in %.1fs", job_id, event["elapsed_seconds"])
                with jobs_lock:
                    job = jobs.get(job_id)
                    if job and job.status == "processing":
                        update_job_progress(job, "uploading", 98)
                try:
                    upload_process, upload_event_queue = start_upload_worker(
                        event["video_path"],
                        uploader_import,
                    )
                except BaseException as error:  # noqa: BLE001
                    message = f"failed to start result upload worker: {type(error).__name__}: {error}"
                    log.exception(message)
                    mark_job_failed(job_id, message)
                    if active_job_dir:
                        shutil.rmtree(active_job_dir, ignore_errors=True)
                    active_job_id = None
                    active_job_dir = None

        # Drain the latest child event before deciding that its heartbeat is stale.
        if active_job_id:
            with jobs_lock:
                active_job = jobs.get(active_job_id)
                stall_error = job_stall_reason(active_job) if active_job else None
            if stall_error:
                log.error("job %s stalled; terminating worker: %s", active_job_id, stall_error)
                mark_job_failed(active_job_id, stall_error)
                if upload_process is not None:
                    terminate_inference_worker(upload_process)
                    close_process_queues(upload_event_queue)
                    upload_process = None
                    upload_event_queue = None
                else:
                    terminate_inference_worker(process)
                    close_process_queues(command_queue, event_queue)
                if active_job_dir:
                    shutil.rmtree(active_job_dir, ignore_errors=True)
                active_job_id = None
                active_job_dir = None
                if not process.is_alive():
                    reset_loader_state()
                    try:
                        process, command_queue, event_queue = start_inference_worker(engine_import)
                    except BaseException as error:  # noqa: BLE001
                        message = f"failed to restart inference worker: {type(error).__name__}: {error}"
                        log.exception(message)
                        terminal_supervisor_cleanup(message)
                        return
                    load_deadline = time.monotonic() + MODEL_LOAD_TIMEOUT_SEC
                continue

        if worker_ready.is_set() and active_job_id is None:
            try:
                job_id, req = work_queue.get_nowait()
            except queue.Empty:
                continue

            job_dir = WORK_DIR / job_id
            try:
                job_dir.mkdir(parents=True, exist_ok=True)
                with jobs_lock:
                    job = jobs.get(job_id)
                    if job is None:
                        shutil.rmtree(job_dir, ignore_errors=True)
                        continue
                    job.status = "processing"
                    now = time.time()
                    job.started_at = now
                    update_job_progress(job, "decoding_inputs", 1, now=now)
                image_bytes, _ = decode_data_uri(
                    req.image,
                    expect_prefix="image/",
                    max_bytes=12 * 1024 * 1024,
                )
                audio_bytes, _ = decode_data_uri(
                    req.audio,
                    expect_prefix="audio/",
                    max_bytes=30 * 1024 * 1024,
                )
                with jobs_lock:
                    job = jobs.get(job_id)
                    if job:
                        update_job_progress(job, "saving_inputs", 2)
                image_path = job_dir / "input.png"
                audio_path = job_dir / "input.mp3"
                image_path.write_bytes(image_bytes)
                audio_path.write_bytes(audio_bytes)
                active_job_id = job_id
                active_job_dir = job_dir
                with jobs_lock:
                    job = jobs.get(job_id)
                    if job:
                        dispatched_at = time.time()
                        job.inference_dispatched_at = dispatched_at
                        job.last_heartbeat_at = dispatched_at
                command_queue.put({
                    "type": "generate",
                    "job_id": job_id,
                    "image_path": str(image_path),
                    "audio_path": str(audio_path),
                    "prompt": req.prompt,
                    "resolution": req.resolution,
                    "num_frames": req.num_frames,
                    "seed": req.seed,
                    "out_dir": str(job_dir),
                })
            except Exception as error:  # noqa: BLE001
                log.exception("job %s preparation failed", job_id)
                mark_job_failed(job_id, f"{type(error).__name__}: {error}")
                shutil.rmtree(job_dir, ignore_errors=True)
                if active_job_id == job_id:
                    # A failure after reserving the active slot means command
                    # delivery may be broken. Recreate the IPC channel/worker.
                    active_job_id = None
                    active_job_dir = None
                    terminate_inference_worker(process)
                    close_process_queues(command_queue, event_queue)
                    reset_loader_state()
                    try:
                        process, command_queue, event_queue = start_inference_worker(engine_import)
                    except BaseException as restart_error:  # noqa: BLE001
                        message = (
                            "failed to restart inference worker after dispatch error: "
                            f"{type(restart_error).__name__}: {restart_error}"
                        )
                        log.exception(message)
                        terminal_supervisor_cleanup(message)
                        return
                    load_deadline = time.monotonic() + MODEL_LOAD_TIMEOUT_SEC


def janitor_loop() -> None:
    while True:
        time.sleep(600)
        cutoff = time.time() - JOB_RETENTION_SEC
        with jobs_lock:
            for jid in [j for j, job in jobs.items() if job.finished_at and job.finished_at < cutoff]:
                del jobs[jid]


@app.on_event("startup")
def start_background_threads() -> None:
    threading.Thread(target=worker_supervisor_loop, daemon=True, name="wan-supervisor").start()
    threading.Thread(target=janitor_loop, daemon=True, name="janitor").start()
