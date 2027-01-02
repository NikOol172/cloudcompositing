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
ENV HF_HUB_ENABLE_HF_TRANSFER=1

WORKDIR /app

# Dépendances système requises pour OpenCV, TTS audio et compilations pip (insightface, etc.)
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    python3-dev \
    ffmpeg \
    libsndfile1 \
    git \
    curl \
    unzip \
    ca-certificates \
    libgl1-mesa-glx \
    libglib2.0-0 \
    openssh-server \
    && rm -rf /var/lib/apt/lists/*

# Installation de rclone pour la synchronisation Google Drive (mode hybride)
RUN curl -fsSL https://downloads.rclone.org/rclone-current-linux-amd64.zip -o /tmp/rclone.zip \
    && unzip -q /tmp/rclone.zip -d /tmp/rclone_extract \
    && install -m 0755 /tmp/rclone_extract/rclone-*-linux-amd64/rclone /usr/local/bin/rclone \
    && rm -rf /tmp/rclone.zip /tmp/rclone_extract

# Installation des dépendances Python requises pour les moteurs IA locaux
COPY requirements-local-gpu.txt /app/
RUN pip install --no-cache-dir -r requirements-local-gpu.txt

# Mise à jour de PyTorch vers CUDA 12.8 (requis pour GPU Blackwell sm_120 et comfy-kitchen)
RUN pip install --no-cache-dir --upgrade torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128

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
