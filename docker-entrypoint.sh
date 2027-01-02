#!/usr/bin/env bash
set -e

# Port configurable via variable d'environnement (RunPod HTTP Proxy)
PORT="${PORT:-3000}"

echo "========================================================"
echo "⚡ Welcome to CloudCompositing.com & Media Manager"
echo "🌐 HTTP Listening Port : ${PORT}"
echo "📁 Working Directory   : $(pwd)"
echo "========================================================"

# Start SSH daemon early for RunPod direct SSH / Remote-SSH debugging
if command -v sshd >/dev/null 2>&1; then
    mkdir -p /root/.ssh /var/run/sshd
    chmod 700 /root/.ssh
    if [ -n "${PUBLIC_KEY:-}" ]; then
        printf '%s\n' "$PUBLIC_KEY" >> /root/.ssh/authorized_keys
        awk '!seen[$0]++' /root/.ssh/authorized_keys > /root/.ssh/authorized_keys.tmp \
            && mv /root/.ssh/authorized_keys.tmp /root/.ssh/authorized_keys
        chmod 600 /root/.ssh/authorized_keys
    fi
    ssh-keygen -A >/dev/null 2>&1 || true

    # Expose container environment variables to SSH login shells
    {
        while IFS='=' read -r -d '' name value; do
            case "$name" in
                RUNPOD_*|PORT|CUDA_*|NVIDIA_*|HF_*|HUGGING_FACE_*|COMFYUI_*|GDRIVE_*)
                    printf 'export %s=%q\n' "$name" "$value"
                    ;;
            esac
        done < <(env -0)
    } > /etc/profile.d/runpod_env.sh 2>/dev/null || true

    if service ssh start >/dev/null 2>&1 || /usr/sbin/sshd; then
        echo "🔐 SSH server started on port 22"
    else
        echo "⚠️ Failed to start SSH server (continuing without SSH)"
    fi
fi

# RunPod persistent volume support (/workspace)
# If /workspace exists, symlink web assets so files and datasets persist across restarts.
if [ -d "/workspace" ]; then
    cd /workspace
    [ ! -e "web" ] && ln -s /app/web web
    [ ! -e "src" ] && ln -s /app/src src
    [ ! -e "start_comfyui.sh" ] && ln -s /app/start_comfyui.sh start_comfyui.sh
else
    cd /app
fi

# Define ComfyUI directory based on environment
if [ -d "/workspace" ]; then
    COMFY_DIR="/workspace/ComfyUI"
else
    COMFY_DIR="/app/ComfyUI"
fi

# Materialize rclone.conf from RCLONE_CONF_B64 secret (if provided) for both app and SSH shells
python3 /app/src/gdrive_sync.py init || true

# Clone ComfyUI if it does not exist
if [ ! -d "$COMFY_DIR" ]; then
    echo "📦 Downloading ComfyUI to $COMFY_DIR..."
    git clone https://github.com/comfyanonymous/ComfyUI.git "$COMFY_DIR"
fi

# Ensure ComfyUI-VideoHelperSuite is installed for Vid2Vid / I2V workflows
if [ ! -d "$COMFY_DIR/custom_nodes/ComfyUI-VideoHelperSuite" ]; then
    echo "📦 Installing ComfyUI-VideoHelperSuite..."
    git clone --depth 1 https://github.com/Kosinkadink/ComfyUI-VideoHelperSuite.git "$COMFY_DIR/custom_nodes/ComfyUI-VideoHelperSuite"
fi

# Install ComfyUI dependencies (it's safe to run this multiple times, pip will use cache)
echo "📦 Installing ComfyUI dependencies..."
pip install --no-cache-dir -r "$COMFY_DIR/requirements.txt"

# Télécharger les modèles nécessaires si manquants
echo "⬇️ Checking and downloading required ComfyUI models..."
export COMFYUI_DIR="$COMFY_DIR"
python3 /app/src/setup_comfyui_models.py

# Synchronisation initiale depuis Google Drive (projets, datasets, outputs, custom_models)
if [ "${GDRIVE_AUTO_SYNC:-1}" != "0" ]; then
    echo "☁️ Checking Google Drive sync (pull)..."
    python3 /app/src/gdrive_sync.py pull --workspace "$(pwd)" || echo "⚠️ Google Drive pull skipped or failed (continuing...)"
fi

# Start ComfyUI in the background
echo "🚀 Starting ComfyUI server in the background (port 8188)..."
pushd "$COMFY_DIR" > /dev/null
# Use --listen 127.0.0.1 to keep it internal, or 0.0.0.0 if external access is needed.
python3 main.py --listen 127.0.0.1 --port 8188 &
popd > /dev/null

# Wait a few seconds for ComfyUI to initialize
sleep 3

# Start Rust server in the background (not PID 1) so it can be restarted over SSH without killing the pod
/app/runpod-pipeline serve --port "$PORT" &
APP_PID=$!

trap 'if [ "${GDRIVE_AUTO_PUSH_ON_EXIT:-1}" != "0" ]; then timeout 8 python3 /app/src/gdrive_sync.py push --workspace "$(pwd)" >/dev/null 2>&1 || true; fi; kill "$APP_PID" 2>/dev/null || true; exit 0' TERM INT

wait "$APP_PID" || true
echo "⚠️ runpod-pipeline exited. Keeping container alive for SSH debugging..."
trap 'exit 0' TERM INT
while true; do
    sleep 3600 &
    wait $!
done
