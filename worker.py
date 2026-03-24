"""
Vast.ai Serverless PyWorker for SAM3 Parcel Classification.

Proxies /classify-json requests to the local SAM3 FastAPI server.
Uses JSON endpoint (base64 image) since vast.ai serverless wraps
all payloads in JSON — multipart form upload is not supported.
"""

from vastai import (
    Worker,
    WorkerConfig,
    HandlerConfig,
    BenchmarkConfig,
    LogActionConfig,
)

worker_config = WorkerConfig(
    model_server_url="http://127.0.0.1",
    model_server_port=8082,
    model_log_file="/var/log/sam3-server.log",
    handlers=[
        HandlerConfig(
            route="/classify-json",
            allow_parallel_requests=False,  # SAM3 GPU inference is serial per device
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
