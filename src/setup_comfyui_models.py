#!/usr/bin/env python3
"""
Téléchargeur automatique de modèles pour ComfyUI.
Ce script s'assure que les modèles nécessaires aux workflows (SDXL, Wan 2.2 14B FP8, FaceSwap)
sont présents dans les dossiers ComfyUI avant son démarrage.
"""

import os
import shutil
import sys


def download_model(repo_id, filename, dest_dir, token=None):
    os.makedirs(dest_dir, exist_ok=True)
    basename = os.path.basename(filename)
    dest_path = os.path.join(dest_dir, basename)

    if os.path.exists(dest_path) and os.path.getsize(dest_path) > 0:
        print(f"[OK] Le modèle {basename} est déjà présent dans {dest_dir}.")
        return

    print(f"[DL] Téléchargement de {filename} depuis {repo_id}...")
    try:
        from huggingface_hub import hf_hub_download

        cached_path = hf_hub_download(
            repo_id=repo_id,
            filename=filename,
            token=token,
        )
        # Copy flat into dest_dir/<basename> so ComfyUI discovers nested split_files/* cleanly
        if os.path.abspath(cached_path) != os.path.abspath(dest_path):
            shutil.copy2(cached_path, dest_path)
        print(f"[SUCCESS] {basename} téléchargé avec succès dans {dest_path}.")
    except Exception as e:
        print(f"[ERROR] Échec du téléchargement de {filename}: {e}", file=sys.stderr)


def main():
    try:
        import huggingface_hub  # noqa: F401
    except ImportError:
        import subprocess

        print("Installation de huggingface_hub...", flush=True)
        subprocess.check_call([sys.executable, "-m", "pip", "install", "huggingface_hub"])

    comfyui_base = os.environ.get("COMFYUI_DIR", "/workspace/ComfyUI")
    if not os.path.exists(comfyui_base):
        print(f"[WARN] Dossier ComfyUI introuvable à {comfyui_base}. Skipping model downloads.", flush=True)
        return

    checkpoints_dir = os.path.join(comfyui_base, "models", "checkpoints")
    diffusion_models_dir = os.path.join(comfyui_base, "models", "diffusion_models")
    loras_dir = os.path.join(comfyui_base, "models", "loras")
    text_encoders_dir = os.path.join(comfyui_base, "models", "text_encoders")
    vae_dir = os.path.join(comfyui_base, "models", "vae")
    insightface_dir = os.path.join(comfyui_base, "models", "insightface")

    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN")

    # Configuration des modèles
    # format: (repo_id, filename, destination_directory, requires_token)
    models = [
        ("stabilityai/stable-diffusion-xl-base-1.0", "sd_xl_base_1.0.safetensors", checkpoints_dir, False),
        ("Comfy-Org/Wan_2.2_ComfyUI_Repackaged", "split_files/diffusion_models/wan2.2_i2v_high_noise_14B_fp8_scaled.safetensors", diffusion_models_dir, False),
        ("Comfy-Org/Wan_2.2_ComfyUI_Repackaged", "split_files/diffusion_models/wan2.2_i2v_low_noise_14B_fp8_scaled.safetensors", diffusion_models_dir, False),
        ("Comfy-Org/Wan_2.2_ComfyUI_Repackaged", "split_files/loras/wan2.2_i2v_lightx2v_4steps_lora_v1_high_noise.safetensors", loras_dir, False),
        ("Comfy-Org/Wan_2.2_ComfyUI_Repackaged", "split_files/loras/wan2.2_i2v_lightx2v_4steps_lora_v1_low_noise.safetensors", loras_dir, False),
        ("Comfy-Org/Wan_2.2_ComfyUI_Repackaged", "split_files/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors", text_encoders_dir, False),
        ("Comfy-Org/Wan_2.2_ComfyUI_Repackaged", "split_files/vae/wan_2.1_vae.safetensors", vae_dir, False),
        ("ezioruan/inswapper_128.onnx", "inswapper_128.onnx", insightface_dir, False),
    ]

    print("=== Vérification et Téléchargement des modèles ComfyUI ===", flush=True)
    for repo_id, filename, dest_dir, requires_token in models:
        token_to_use = hf_token if requires_token else None
        if requires_token and not token_to_use:
            print(f"[WARN] Ignoré {filename} : Token HuggingFace requis mais non fourni (HF_TOKEN).", flush=True)
            continue
        download_model(repo_id, filename, dest_dir, token=token_to_use)
    print("=== Terminé ===", flush=True)


if __name__ == "__main__":
    main()
