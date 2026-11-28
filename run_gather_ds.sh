#!/bin/bash
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

mkdir -p "$SCRIPT_DIR/logs" "$HOME/.insightface"
xhost +local: >/dev/null 2>&1 || true

echo "Starting DeepStream Face Gatherer (independent)..."
echo "Logs: $SCRIPT_DIR/logs/gather_faces_ds.log"

docker run --rm -i \
    --gpus all \
    --network host \
    -e DISPLAY="$DISPLAY" \
    -v /tmp/.X11-unix:/tmp/.X11-unix \
    -v "$HOME/.insightface":/root/.insightface \
    -v "$SCRIPT_DIR":/workspace \
    daytime_pipeline:latest /bin/bash <<-EOF
        source /opt/nvidia/deepstream/deepstream-9.0/sources/deepstream_python_apps/pyds/bin/activate
        cd /workspace
        python3 gather_faces_ds.py 2>&1 | tee /workspace/logs/gather_faces_ds_debug.log
EOF

