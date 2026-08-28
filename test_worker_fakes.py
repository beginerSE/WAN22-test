import os
import threading
import time
from pathlib import Path


class FakeWanS2VEngine:
    def __init__(self, load_stage_callback):
        load_stage_callback("validating_runtime")
        load_stage_callback("building_pipeline")
        load_stage_callback("pipeline_loaded")

    def runtime_info(self):
        return {
            "vram_mode": "fake",
            "cuda_compute_dtype": "none",
        }

    def generate(
        self,
        *,
        prompt,
        out_dir,
        progress_callback,
        **_kwargs,
    ):
        if prompt == "hang_before_callback":
            while True:
                time.sleep(1)

        progress_callback("preparing_inference", 9, None, None)
        progress_callback("inference", 10, 0, 2)
        progress_callback("inference", 50, 1, 2)
        if prompt == "hang_mid_step":
            while True:
                time.sleep(1)

        progress_callback("inference", 90, 2, 2)
        progress_callback("postprocessing_video", 92, None, None)
        output = Path(out_dir) / "result.mp4"
        output.write_text(prompt)

        if prompt == "exit_during_upload":
            def delayed_exit():
                time.sleep(0.1)
                os._exit(23)

            threading.Thread(target=delayed_exit, daemon=True).start()
        return output


def fake_upload(local_path):
    behavior = Path(local_path).read_text()
    if behavior == "upload_hang":
        while True:
            time.sleep(1)
    if behavior in ("slow_upload", "exit_during_upload"):
        time.sleep(0.5)
    if behavior == "upload_crash":
        os._exit(19)
    return f"https://example.test/{Path(local_path).parent.name}.mp4"