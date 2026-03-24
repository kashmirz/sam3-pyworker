#!/bin/bash
# Vast.ai Serverless launch script for SAM3 server.
# This runs before the PyWorker starts, setting up the model server
# that the PyWorker proxies to.

set -e

# Install system deps for OpenCV (ultralytics dependency)
apt-get update -qq && apt-get install -y -qq libgl1 libglib2.0-0 > /dev/null 2>&1

# Install Python deps
pip install -q ultralytics fastapi uvicorn python-multipart scikit-image scipy

# Download SAM3 model from HuggingFace (gated — needs HF_TOKEN)
if [ ! -f /root/sam3.pt ]; then
    echo "Downloading SAM3 model from HuggingFace..."
    pip install -q huggingface_hub
    python3 -c "
from huggingface_hub import hf_hub_download
import os
token = os.environ.get('HF_TOKEN', '')
p = hf_hub_download('facebook/sam3', 'sam3.pt', token=token, local_dir='/root')
print(f'Downloaded to: {p}')
"
fi

# Copy server files from pyworker repo (cloned by vast.ai to /opt/pyworker/)
cp /opt/pyworker/sam3-server.py /root/sam3-server.py
cp /opt/pyworker/parcel_classify_core.py /root/parcel_classify_core.py

# Patch SAM_MODEL to absolute path (avoids CWD issues)
sed -i 's|SAM_MODEL.*=.*"sam3.pt"|SAM_MODEL        = "/root/sam3.pt"|' /root/parcel_classify_core.py

# Start SAM3 server (PyWorker monitors /var/log/sam3-server.log for readiness)
cd /root
exec python3 sam3-server.py --port 8082 --device auto > /var/log/sam3-server.log 2>&1
