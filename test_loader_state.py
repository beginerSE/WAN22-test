import os
import queue
import tempfile
import sys
import threading
import time
import types
import unittest
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("API_TOKEN", "test")
os.environ.setdefault("GCS_BUCKET", "test")
sys.path.insert(0, str(Path(__file__).parent))

# Loader state tests do not need the web framework. Keep them runnable in the
# repository's lightweight test environment as well as the production image.
try:
    import fastapi  # noqa: F401
except ModuleNotFoundError:
    fastapi_stub = types.ModuleType("fastapi")

    class HTTPException(Exception):
        def __init__(self, status_code, detail):
            self.status_code = status_code
            self.detail = detail

    class FastAPI:
        def __init__(self, **_kwargs):
            pass

        def get(self, *_args, **_kwargs):
            return lambda fn: fn

        post = get

        def on_event(self, *_args, **_kwargs):
            return lambda fn: fn

    fastapi_stub.FastAPI = FastAPI
    fastapi_stub.Header = lambda default=None: default
    fastapi_stub.HTTPException = HTTPException
    sys.modules["fastapi"] = fastapi_stub

try:
    import pydantic  # noqa: F401
except ModuleNotFoundError:
    pydantic_stub = types.ModuleType("pydantic")
    pydantic_stub.BaseModel = object
    pydantic_stub.Field = lambda **_kwargs: None
    sys.modules["pydantic"] = pydantic_stub

import server


class LoaderStateTests(unittest.TestCase):
    def setUp(self):
        server.worker_ready.clear()
        with server.loader_state_lock:
            server.loader_state = server.LoaderState()
        with server.jobs_lock:
            server.jobs.clear()
        while True:
            try:
                server.work_queue.get_nowait()
            except queue.Empty:
                break

    def wait_until(self, predicate, timeout=1.0):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if predicate():
                return
            time.sleep(0.005)
        self.fail("condition was not reached before timeout")

    def test_loading_response_reports_stage(self):
        server.update_loader_stage("validating_model_files")
        with self.assertRaises(server.HTTPException) as caught:
            server.readyz()
        self.assertEqual(caught.exception.status_code, 503)
        self.assertEqual(caught.exception.detail["status"], "loading")
        self.assertEqual(caught.exception.detail["stage"], "validating_model_files")

    def test_ready_response_contains_stage_timings(self):
        server.update_loader_stage("building_pipeline")
        with server.loader_state_lock:
            server.loader_state.status = "ready"
            server.loader_state.stage = "ready"
        server.worker_ready.set()
        response = server.readyz()
        self.assertTrue(response["ok"])
        self.assertEqual(response["model_load"]["status"], "ready")

    def test_dependency_failure_is_terminal(self):
        self.assertTrue(server.fail_loader("failed", "unsupported PyTorch 2.4"))
        with self.assertRaises(server.HTTPException) as caught:
            server.readyz()
        self.assertEqual(caught.exception.detail["status"], "failed")
        self.assertIn("PyTorch", caught.exception.detail["error"])

    def test_missing_model_failure_identifies_stage(self):
        server.update_loader_stage("validating_model_files")
        server.fail_loader("failed", "Required model files not found: /models/Wan2.1_VAE.pth")
        with self.assertRaises(server.HTTPException) as caught:
            server.readyz()
        self.assertEqual(caught.exception.detail["stage"], "validating_model_files")
        self.assertIn("not found", caught.exception.detail["error"])

    def test_timeout_reports_stalled_stage(self):
        server.update_loader_stage("building_pipeline")
        state = server.loader_snapshot()
        server.fail_loader(
            "timed_out",
            f"model load exceeded 1s while in stage '{state['stage']}'",
        )
        with self.assertRaises(server.HTTPException) as caught:
            server.readyz()
        self.assertEqual(caught.exception.detail["status"], "timed_out")
        self.assertIn("building_pipeline", caught.exception.detail["error"])

    def test_late_success_cannot_replace_timeout(self):
        server.fail_loader("timed_out", "timeout")
        self.assertFalse(server.fail_loader("failed", "late failure"))
        self.assertEqual(server.loader_snapshot()["status"], "timed_out")

    def test_worker_success_reaches_ready(self):
        server.update_loader_stage("validating_runtime")
        server.update_loader_stage("validating_model_files")
        server.update_loader_stage("building_pipeline")
        server.update_loader_stage("pipeline_loaded")
        runtime = {"vram_mode": "cpu_fp8", "cuda_compute_dtype": "bfloat16"}
        self.assertTrue(server.mark_loader_ready(123, runtime))
        response = server.readyz()
        self.assertEqual(response["model_load"]["status"], "ready")
        self.assertIn("building_pipeline", response["model_load"]["completed_stages"])
        self.assertEqual(response["model_load"]["worker_pid"], 123)
        self.assertEqual(response["model_load"]["runtime"], runtime)

    def test_worker_dependency_failure_rejects_jobs(self):
        server.update_loader_stage("validating_runtime")
        server.fail_loader("failed", "RuntimeError: unsupported Transformers 4.52")
        state = server.loader_snapshot()
        self.assertEqual(state["status"], "failed")
        self.assertEqual(state["stage"], "validating_runtime")
        with self.assertRaises(server.HTTPException) as caught:
            server.create_job(object(), authorization="Bearer test")
        self.assertEqual(caught.exception.status_code, 503)
        self.assertEqual(caught.exception.detail["model_load"]["status"], "failed")

    def test_worker_missing_model_failure_reaches_readyz(self):
        server.update_loader_stage("validating_runtime")
        server.update_loader_stage("validating_model_files")
        server.fail_loader("failed", "FileNotFoundError: Required model files not found: Wan2.1_VAE.pth")
        with self.assertRaises(server.HTTPException) as caught:
            server.readyz()
        self.assertEqual(caught.exception.detail["stage"], "validating_model_files")
        self.assertIn("FileNotFoundError", caught.exception.detail["error"])

    def test_watchdog_timeout_survives_late_engine_completion(self):
        server.update_loader_stage("building_pipeline")
        server.fail_loader("timed_out", "model load exceeded 1s while in stage 'building_pipeline'")
        self.assertFalse(server.mark_loader_ready())
        self.assertFalse(server.worker_ready.is_set())
        with self.assertRaises(server.HTTPException) as caught:
            server.readyz()
        self.assertEqual(caught.exception.detail["status"], "timed_out")
        self.assertIn("building_pipeline", caught.exception.detail["error"])

    def test_job_eta_uses_measured_inference_step_speed(self):
        job = server.Job(
            job_id="eta",
            status="processing",
            stage="inference",
            current_step=10,
            total_steps=30,
            started_at=1000.0,
            inference_started_at=1020.0,
        )
        estimate = server.estimate_job_timing(job, now=1120.0)
        self.assertEqual(estimate["estimated_remaining_seconds"], 260)
        self.assertEqual(estimate["estimated_total_seconds"], 380)
        self.assertTrue(estimate["estimated_completion_at"].endswith("Z"))

    def test_job_eta_is_hidden_before_second_step(self):
        job = server.Job(
            job_id="early",
            status="processing",
            stage="inference",
            current_step=1,
            total_steps=30,
            started_at=1000.0,
            inference_started_at=1010.0,
        )
        self.assertEqual(server.estimate_job_timing(job, now=1100.0), {})

    def test_postprocess_eta_never_goes_negative(self):
        job = server.Job(
            job_id="upload",
            status="processing",
            stage="uploading",
            started_at=1000.0,
        )
        estimate = server.estimate_job_timing(job, now=1600.0)
        self.assertEqual(estimate["estimated_remaining_seconds"], 15)
        self.assertGreaterEqual(estimate["estimated_total_seconds"], 600)

    def test_job_progress_records_real_stage_durations(self):
        job = server.Job(
            job_id="stages",
            status="processing",
            stage="decoding_inputs",
            progress_percent=1,
            started_at=1000.0,
            stage_started_at=1000.0,
        )
        server.update_job_progress(job, "loading_audio", 3, now=1004.25)
        server.update_job_progress(job, "preparing_inference", 9, now=1010.0)
        server.update_job_progress(job, "inference", 10, 0, 40, now=1025.5)

        self.assertEqual(job.stage, "inference")
        self.assertEqual(job.current_step, 0)
        self.assertEqual(job.total_steps, 40)
        self.assertEqual(job.inference_started_at, 1025.5)
        self.assertEqual(job.completed_stages, {
            "decoding_inputs": 4.2,
            "loading_audio": 5.8,
            "preparing_inference": 15.5,
        })

    def test_repeated_inference_updates_do_not_complete_stage_early(self):
        job = server.Job(
            job_id="steps",
            status="processing",
            stage="preparing_inference",
            started_at=1000.0,
            stage_started_at=1010.0,
        )
        server.update_job_progress(job, "inference", 10, 0, 40, now=1020.0)
        server.update_job_progress(job, "inference", 14, 2, 40, now=1040.0)

        self.assertEqual(job.completed_stages, {"preparing_inference": 10.0})
        self.assertEqual(job.stage_started_at, 1020.0)
        self.assertEqual(job.current_step, 2)

    def test_average_step_time_is_only_live_during_inference(self):
        job = server.Job(
            job_id="average",
            status="processing",
            stage="inference",
            started_at=1000.0,
            stage_started_at=1010.0,
            inference_started_at=1010.0,
            current_step=4,
            total_steps=40,
        )
        self.assertEqual(server.average_inference_step_seconds(job, now=1050.0), 10.0)

        server.update_job_progress(job, "postprocessing_video", 92, now=1051.0)
        self.assertIsNone(server.average_inference_step_seconds(job, now=1150.0))

    def test_job_stalls_before_first_step(self):
        original = server.JOB_PRE_FIRST_STEP_TIMEOUT_SEC
        server.JOB_PRE_FIRST_STEP_TIMEOUT_SEC = 120
        self.addCleanup(setattr, server, "JOB_PRE_FIRST_STEP_TIMEOUT_SEC", original)
        job = server.Job(
            job_id="pre-first",
            status="processing",
            stage="saving_inputs",
            started_at=1000.0,
            inference_dispatched_at=1010.0,
            last_heartbeat_at=1010.0,
        )
        self.assertIsNone(server.job_stall_reason(job, now=1130.0))
        self.assertIn("before first inference step", server.job_stall_reason(job, now=1130.1))

    def test_job_stalls_between_steps(self):
        original = server.JOB_INTER_STEP_TIMEOUT_SEC
        server.JOB_INTER_STEP_TIMEOUT_SEC = 60
        self.addCleanup(setattr, server, "JOB_INTER_STEP_TIMEOUT_SEC", original)
        job = server.Job(
            job_id="mid-step",
            status="processing",
            stage="inference",
            started_at=1000.0,
            current_step=12,
            total_steps=30,
            last_heartbeat_at=1100.0,
        )
        self.assertIn("12/30", server.job_stall_reason(job, now=1161.0))

    def test_job_stalls_after_final_step_or_during_video_save(self):
        original = server.JOB_POST_INFERENCE_TIMEOUT_SEC
        server.JOB_POST_INFERENCE_TIMEOUT_SEC = 90
        self.addCleanup(setattr, server, "JOB_POST_INFERENCE_TIMEOUT_SEC", original)
        final_step = server.Job(
            job_id="final-step",
            status="processing",
            stage="inference",
            started_at=1000.0,
            current_step=30,
            total_steps=30,
            last_heartbeat_at=1200.0,
        )
        video_save = server.Job(
            job_id="video-save",
            status="processing",
            stage="postprocessing_video",
            started_at=1000.0,
            last_heartbeat_at=1200.0,
        )
        vae_decode = server.Job(
            job_id="post-denoise",
            status="processing",
            stage="postprocessing_video",
            started_at=1000.0,
            current_step=30,
            total_steps=30,
            last_heartbeat_at=1200.0,
        )
        self.assertIn("after inference", server.job_stall_reason(final_step, now=1291.0))
        self.assertIn("after inference", server.job_stall_reason(video_save, now=1291.0))
        self.assertIn("after inference", server.job_stall_reason(vae_decode, now=1291.0))

    def test_job_stalls_during_result_upload(self):
        original = server.JOB_UPLOAD_TIMEOUT_SEC
        server.JOB_UPLOAD_TIMEOUT_SEC = 30
        self.addCleanup(setattr, server, "JOB_UPLOAD_TIMEOUT_SEC", original)
        job = server.Job(
            job_id="upload-stall",
            status="processing",
            stage="uploading",
            started_at=1000.0,
            inference_dispatched_at=1010.0,
            last_heartbeat_at=1200.0,
        )
        self.assertIn("during result upload", server.job_stall_reason(job, now=1231.0))

    def test_job_absolute_runtime_is_enforced_even_with_recent_heartbeat(self):
        original = server.JOB_MAX_RUNTIME_SEC
        server.JOB_MAX_RUNTIME_SEC = 300
        self.addCleanup(setattr, server, "JOB_MAX_RUNTIME_SEC", original)
        job = server.Job(
            job_id="maximum",
            status="processing",
            stage="inference",
            started_at=1000.0,
            current_step=20,
            total_steps=30,
            last_heartbeat_at=1300.0,
        )
        self.assertIn("maximum runtime", server.job_stall_reason(job, now=1300.1))

    def test_mark_job_failed_is_terminal_and_idempotent(self):
        job = server.Job(job_id="failed-once", status="processing", stage="inference")
        with server.jobs_lock:
            server.jobs[job.job_id] = job
        server.mark_job_failed(job.job_id, "first error")
        first_finished_at = job.finished_at
        server.mark_job_failed(job.job_id, "second error")
        self.assertEqual(job.status, "failed")
        self.assertEqual(job.error, "first error")
        self.assertEqual(job.finished_at, first_finished_at)

    def test_model_reload_failure_fails_queued_jobs(self):
        queued = server.Job(job_id="queued")
        processing = server.Job(job_id="processing", status="processing", stage="inference")
        completed = server.Job(job_id="completed", status="completed", stage="completed")
        with server.jobs_lock:
            server.jobs.update({
                queued.job_id: queued,
                processing.job_id: processing,
                completed.job_id: completed,
            })
        server.fail_pending_jobs("worker reload failed")
        self.assertEqual(queued.status, "failed")
        self.assertEqual(processing.status, "failed")
        self.assertEqual(completed.status, "completed")

    def test_terminate_worker_escalates_when_sigterm_is_ignored(self):
        class StubbornProcess:
            def __init__(self):
                self.alive = True
                self.terminated = False
                self.killed = False

            def is_alive(self):
                return self.alive

            def terminate(self):
                self.terminated = True

            def kill(self):
                self.killed = True
                self.alive = False

            def join(self, timeout):
                pass

        process = StubbornProcess()
        server.terminate_inference_worker(process)
        self.assertTrue(process.terminated)
        self.assertTrue(process.killed)


class SupervisorIntegrationTests(unittest.TestCase):
    def setUp(self):
        server.worker_ready.clear()
        with server.loader_state_lock:
            server.loader_state = server.LoaderState()
        with server.jobs_lock:
            server.jobs.clear()
        while True:
            try:
                server.work_queue.get_nowait()
            except queue.Empty:
                break

        self.temp_dir = tempfile.TemporaryDirectory()
        self.stub_dir = Path(self.temp_dir.name) / "python-stubs"
        self.stub_dir.mkdir()
        (self.stub_dir / "fastapi.py").write_text(
            "class HTTPException(Exception):\n"
            "    def __init__(self, status_code, detail):\n"
            "        self.status_code = status_code\n"
            "        self.detail = detail\n"
            "class FastAPI:\n"
            "    def __init__(self, **kwargs): pass\n"
            "    def get(self, *args, **kwargs): return lambda fn: fn\n"
            "    post = get\n"
            "    def on_event(self, *args, **kwargs): return lambda fn: fn\n"
            "def Header(default=None): return default\n"
        )
        (self.stub_dir / "pydantic.py").write_text(
            "class BaseModel: pass\n"
            "def Field(*args, **kwargs): return None\n"
        )
        sys.path.insert(0, str(self.stub_dir))
        self.original_work_dir = server.WORK_DIR
        server.WORK_DIR = Path(self.temp_dir.name)
        self.original_timeouts = (
            server.MODEL_LOAD_TIMEOUT_SEC,
            server.JOB_PRE_FIRST_STEP_TIMEOUT_SEC,
            server.JOB_INTER_STEP_TIMEOUT_SEC,
            server.JOB_POST_INFERENCE_TIMEOUT_SEC,
            server.JOB_UPLOAD_TIMEOUT_SEC,
            server.JOB_MAX_RUNTIME_SEC,
            server.WORKER_TERMINATE_GRACE_SEC,
        )
        server.MODEL_LOAD_TIMEOUT_SEC = 3
        server.JOB_PRE_FIRST_STEP_TIMEOUT_SEC = 0.3
        server.JOB_INTER_STEP_TIMEOUT_SEC = 0.3
        server.JOB_POST_INFERENCE_TIMEOUT_SEC = 0.3
        server.JOB_UPLOAD_TIMEOUT_SEC = 0.3
        server.JOB_MAX_RUNTIME_SEC = 5
        server.WORKER_TERMINATE_GRACE_SEC = 1
        self.stop_event = threading.Event()
        self.supervisor = threading.Thread(
            target=server.worker_supervisor_loop,
            kwargs={
                "engine_import": "test_worker_fakes:FakeWanS2VEngine",
                "uploader_import": "test_worker_fakes:fake_upload",
                "stop_event": self.stop_event,
            },
            daemon=True,
        )
        self.supervisor.start()
        self.wait_until(server.worker_ready.is_set, timeout=5)

    def tearDown(self):
        self.stop_event.set()
        self.supervisor.join(timeout=5)
        if str(self.stub_dir) in sys.path:
            sys.path.remove(str(self.stub_dir))
        server.WORK_DIR = self.original_work_dir
        (
            server.MODEL_LOAD_TIMEOUT_SEC,
            server.JOB_PRE_FIRST_STEP_TIMEOUT_SEC,
            server.JOB_INTER_STEP_TIMEOUT_SEC,
            server.JOB_POST_INFERENCE_TIMEOUT_SEC,
            server.JOB_UPLOAD_TIMEOUT_SEC,
            server.JOB_MAX_RUNTIME_SEC,
            server.WORKER_TERMINATE_GRACE_SEC,
        ) = self.original_timeouts
        self.temp_dir.cleanup()
        self.assertFalse(self.supervisor.is_alive(), "supervisor did not stop and reap its children")

    def wait_until(self, predicate, timeout=8):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if predicate():
                return
            time.sleep(0.02)
        self.fail("condition was not reached before timeout")

    def enqueue(self, job_id, prompt):
        request = SimpleNamespace(
            image="data:image/png;base64,AA==",
            audio="data:audio/mpeg;base64,AA==",
            prompt=prompt,
            resolution="480p",
            num_frames=40,
            seed=0,
        )
        with server.jobs_lock:
            server.jobs[job_id] = server.Job(job_id=job_id)
        server.work_queue.put((job_id, request))

    def status(self, job_id):
        with server.jobs_lock:
            job = server.jobs[job_id]
            return job.status, job.error, job.video_url

    def test_pre_callback_hang_reaps_worker_and_successor_completes(self):
        first_pid = server.loader_snapshot()["worker_pid"]
        self.enqueue("hung", "hang_before_callback")
        self.enqueue("successor", "success")

        self.wait_until(lambda: self.status("hung")[0] == "failed")
        self.wait_until(lambda: self.status("successor")[0] == "completed")
        second_pid = server.loader_snapshot()["worker_pid"]

        self.assertIn("before first inference step", self.status("hung")[1])
        self.assertNotEqual(first_pid, second_pid)
        with self.assertRaises(ProcessLookupError):
            os.kill(first_pid, 0)

    def test_mid_step_hang_reloads_worker_and_preserves_queue(self):
        first_pid = server.loader_snapshot()["worker_pid"]
        self.enqueue("mid-step", "hang_mid_step")
        self.enqueue("after-mid-step", "success")

        self.wait_until(lambda: self.status("mid-step")[0] == "failed")
        self.wait_until(lambda: self.status("after-mid-step")[0] == "completed")

        self.assertIn("between inference steps", self.status("mid-step")[1])
        self.assertNotEqual(first_pid, server.loader_snapshot()["worker_pid"])

    def test_upload_hang_is_killed_without_reloading_inference(self):
        inference_pid = server.loader_snapshot()["worker_pid"]
        self.enqueue("upload-hang", "upload_hang")
        self.enqueue("after-upload", "success")

        self.wait_until(lambda: self.status("upload-hang")[0] == "failed")
        self.wait_until(lambda: self.status("after-upload")[0] == "completed")

        self.assertIn("during result upload", self.status("upload-hang")[1])
        self.assertEqual(inference_pid, server.loader_snapshot()["worker_pid"])

    def test_inference_exit_during_upload_reloads_without_losing_result(self):
        first_pid = server.loader_snapshot()["worker_pid"]
        server.JOB_UPLOAD_TIMEOUT_SEC = 2
        self.enqueue("exit-during-upload", "exit_during_upload")

        self.wait_until(lambda: self.status("exit-during-upload")[0] == "completed")
        self.wait_until(lambda: server.worker_ready.is_set())

        self.assertNotEqual(first_pid, server.loader_snapshot()["worker_pid"])
        self.assertTrue(self.status("exit-during-upload")[2].startswith("https://example.test/"))

    def test_mkdir_failure_does_not_stop_later_jobs(self):
        inference_pid = server.loader_snapshot()["worker_pid"]
        blocked_path = Path(self.temp_dir.name) / "not-a-directory"
        blocked_path.write_text("file")
        server.WORK_DIR = blocked_path
        self.enqueue("mkdir-failure", "success")
        self.wait_until(lambda: self.status("mkdir-failure")[0] == "failed")

        server.WORK_DIR = Path(self.temp_dir.name)
        self.enqueue("after-mkdir", "success")
        self.wait_until(lambda: self.status("after-mkdir")[0] == "completed")

        self.assertEqual(inference_pid, server.loader_snapshot()["worker_pid"])


if __name__ == "__main__":
    unittest.main()