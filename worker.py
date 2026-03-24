"""
Vast.ai Serverless PyWorker for SAM3 Parcel Classification.

On startup, downloads the SAM3 model and starts the server.
Then proxies /classify-json requests to localhost:8082.
"""

import os
import subprocess
import sys

from vastai import (
    Worker,
    WorkerConfig,
    HandlerConfig,
    LogActionConfig,
)


def start_model_server():
    """Download model if needed and start the SAM3 server in the background."""
    pyworker_dir = os.path.dirname(os.path.abspath(__file__))

    # Download model from HuggingFace if not present
    model_path = "/root/sam3.pt"
    if not os.path.exists(model_path):
        print("[worker] Downloading SAM3 model from HuggingFace...", file=sys.stderr)
        hf_token = os.environ.get("HF_TOKEN", "")
        subprocess.run([
            sys.executable, "-c",
            f"from huggingface_hub import hf_hub_download; "
            f"hf_hub_download('facebook/sam3', 'sam3.pt', token='{hf_token}', local_dir='/root')"
        ], check=True)
        print("[worker] Model downloaded.", file=sys.stderr)

    # Copy server files to /root
    import shutil
    for f in ["sam3-server.py", "parcel_classify_core.py"]:
        src = os.path.join(pyworker_dir, f)
        dst = os.path.join("/root", f)
        if os.path.exists(src):
            shutil.copy2(src, dst)

    # Patch SAM_MODEL to absolute path
    pcc_path = "/root/parcel_classify_core.py"
    if os.path.exists(pcc_path):
        with open(pcc_path, "r") as f:
            content = f.read()
        if '"/root/sam3.pt"' not in content:
            content = content.replace('SAM_MODEL        = "sam3.pt"', 'SAM_MODEL        = "/root/sam3.pt"')
            with open(pcc_path, "w") as f:
                f.write(content)

    # Start SAM3 server
    log = open("/var/log/sam3-server.log", "w")
    subprocess.Popen(
        [sys.executable, "/root/sam3-server.py", "--port", "8082", "--device", "auto"],
        cwd="/root",
        stdout=log,
        stderr=log,
        env={**os.environ, "SAM3_API_KEY": os.environ.get("SAM3_API_KEY", "")},
    )
    print("[worker] SAM3 server starting...", file=sys.stderr)


# Start model server before PyWorker begins
start_model_server()

worker_config = WorkerConfig(
    model_server_url="http://127.0.0.1",
    model_server_port=8082,
    model_log_file="/var/log/sam3-server.log",
    handlers=[
        HandlerConfig(
            route="/classify-json",
            allow_parallel_requests=False,
            max_queue_time=120.0,
            workload_calculator=lambda payload: 100.0,
        ),
        HandlerConfig(
            route="/health",
            allow_parallel_requests=True,
            max_queue_time=5.0,
            workload_calculator=lambda payload: 1.0,
        ),
    ],
    log_action_config=LogActionConfig(
        on_load=["Model ready on"],
        on_error=["Traceback (most recent call last):", "RuntimeError:", "FileNotFoundError:"],
        on_info=["Loading SAM3 predictor", "CUDA warm-up complete"],
    ),
)

Worker(worker_config).run()
