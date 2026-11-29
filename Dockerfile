# ==============================================================================
# Stage 1: Build Rust binary on Ubuntu 22.04 (guarantees GLIBC 2.35 compatibility)
# ==============================================================================
FROM ubuntu:22.04 AS builder

WORKDIR /usr/src/app

ENV DEBIAN_FRONTEND=noninteractive

# Install C/C++ compilation toolchain and curl for rustup
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    pkg-config \
    libssl-dev \
    cmake \
    git \
    curl \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Install Rust toolchain
RUN curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --default-toolchain stable
ENV PATH="/root/.cargo/bin:${PATH}"

# Copy Rust configuration
COPY Cargo.toml Cargo.lock ./

# Copy source code
COPY src/ ./src/

# Compile optimized release binary
RUN cargo build --release --bin runpod-pipeline

# ==============================================================================
# Étape 2 : Image d'Exécution avec CUDA, PyTorch et Moteurs IA
# ==============================================================================
FROM runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04

LABEL maintainer="NikOol172"
LABEL description="CloudCompositing.com - Interface Web moderne & Orchestrateur IA (Video, Image, LoRA, TTS)"

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV PORT=3000

WORKDIR /app

# Dépendances système requises pour OpenCV, TTS audio et compilations pip (insightface, etc.)
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    python3-dev \
    ffmpeg \
    libsndfile1 \
    git \
    curl \
    ca-certificates \
    libgl1-mesa-glx \
    libglib2.0-0 \
    openssh-server \
    && rm -rf /var/lib/apt/lists/*

# Installation des dépendances Python requises pour les moteurs IA locaux
COPY requirements-local-gpu.txt /app/
RUN pip install --no-cache-dir -r requirements-local-gpu.txt

# Shim torch.xpu, torch.distributed.device_mesh and torch.nn.attention.flex_attention for diffusers>=0.33+ compatibility on PyTorch builds < 2.5
RUN python3 -c 'import site; p = site.getsitepackages()[0] + "/patch_compat.pth"; open(p, "w").write("import torch, types, sys\nnot hasattr(torch, \"xpu\") and setattr(torch, \"xpu\", type(\"xpu\", (), {\"is_available\": staticmethod(lambda: False), \"device_count\": staticmethod(lambda: 0), \"empty_cache\": staticmethod(lambda: None), \"__getattr__\": lambda s, n: lambda *a, **k: None})())\nimport torch.distributed as _dist\nnot hasattr(_dist, \"device_mesh\") and setattr(_dist, \"device_mesh\", types.SimpleNamespace(DeviceMesh=type(\"DeviceMesh\", (), {}), init_device_mesh=lambda *a, **k: None))\nif not hasattr(torch.nn, \"attention\"):\n    _att = types.ModuleType(\"torch.nn.attention\"); _flex = types.ModuleType(\"torch.nn.attention.flex_attention\"); _flex.BlockMask = type(\"BlockMask\", (), {}); _flex.create_block_mask = lambda *a, **k: None; _att.flex_attention = _flex; torch.nn.attention = _att; sys.modules[\"torch.nn.attention\"] = _att; sys.modules[\"torch.nn.attention.flex_attention\"] = _flex\nelif not hasattr(torch.nn.attention, \"flex_attention\"):\n    _flex = types.ModuleType(\"torch.nn.attention.flex_attention\"); _flex.BlockMask = type(\"BlockMask\", (), {}); _flex.create_block_mask = lambda *a, **k: None; torch.nn.attention.flex_attention = _flex; sys.modules[\"torch.nn.attention.flex_attention\"] = _flex\n")'

# Copie du binaire Rust compilé depuis l'étape précédente
COPY --from=builder /usr/src/app/target/release/runpod-pipeline /app/runpod-pipeline

# Copie des ressources web (interface Studio moderne) et scripts IA
COPY web/ /app/web/
COPY src/ /app/src/
COPY docker-entrypoint.sh /app/docker-entrypoint.sh
COPY start_comfyui.sh /app/start_comfyui.sh

RUN chmod +x /app/docker-entrypoint.sh /app/runpod-pipeline /app/start_comfyui.sh

# Exposition du port Web Studio (3000) et SSH (22)
EXPOSE 3000 22

# Script de démarrage
ENTRYPOINT ["/app/docker-entrypoint.sh"]
