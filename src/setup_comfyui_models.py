#!/usr/bin/env python3
"""
Téléchargeur automatique de modèles pour ComfyUI.
Ce script s'assure que les modèles nécessaires aux workflows (SDXL, Wan 2.2 14B FP8, FaceSwap)
sont présents dans les dossiers ComfyUI avant son démarrage.

Variables d'environnement utiles :
  - COMFYUI_DIR                 : chemin vers ComfyUI (défaut: /workspace/ComfyUI)
  - COMFYUI_SKIP_MODEL_DOWNLOAD : si "1", ignore complètement les téléchargements
  - COMFYUI_MODEL_GROUPS        : "all" (défaut) ou liste séparée par virgules : wan22,sdxl,faceswap
  - HF_HUB_ENABLE_HF_TRANSFER   : "1" pour activer hf_transfer si installé (activé automatiquement)
"""

import os
import shutil
import sys
import uuid


def _try_enable_hf_transfer() -> bool:
    """Active hf_transfer automatiquement s'il est installé et non désactivé."""
    env_val = os.environ.get("HF_HUB_ENABLE_HF_TRANSFER")
    if env_val == "0":
        return False
    try:
        import hf_transfer  # noqa: F401
        os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")
        return os.environ.get("HF_HUB_ENABLE_HF_TRANSFER") == "1"
    except ImportError:
        return False


def download_model(repo_id, filename, dest_dir, staging_root, token=None):
    os.makedirs(dest_dir, exist_ok=True)
    basename = os.path.basename(filename)
    dest_path = os.path.join(dest_dir, basename)

    if os.path.exists(dest_path) and os.path.getsize(dest_path) > 0:
        print(f"[OK] Le modèle {basename} est déjà présent dans {dest_dir}.")
        return

    print(f"[DL] Téléchargement de {filename} depuis {repo_id}...")
    staging_dir = os.path.join(staging_root, f"{basename}_{uuid.uuid4().hex[:8]}")
    os.makedirs(staging_dir, exist_ok=True)
    try:
        from huggingface_hub import hf_hub_download

        downloaded_path = hf_hub_download(
            repo_id=repo_id,
            filename=filename,
            local_dir=staging_dir,
            token=token,
        )
        # Move flat into dest_dir/<basename> on the same filesystem (zero duplicate disk usage)
        if os.path.abspath(downloaded_path) != os.path.abspath(dest_path):
            shutil.move(downloaded_path, dest_path)
        print(f"[SUCCESS] {basename} téléchargé avec succès dans {dest_path}.")
    except Exception as e:
        print(f"[ERROR] Échec du téléchargement de {filename}: {e}", file=sys.stderr)
    finally:
        shutil.rmtree(staging_dir, ignore_errors=True)


def parse_selected_groups(raw: str) -> set:
    cleaned = (raw or "all").strip().lower()
    if not cleaned or cleaned == "all":
        return {"wan22", "sdxl", "faceswap"}
    return {g.strip() for g in cleaned.split(",") if g.strip()}


def main():
    if os.environ.get("COMFYUI_SKIP_MODEL_DOWNLOAD", "").strip() == "1":
        print("[INFO] COMFYUI_SKIP_MODEL_DOWNLOAD=1 : téléchargement des modèles ignoré.", flush=True)
        return

    try:
        import huggingface_hub  # noqa: F401
    except ImportError:
        import subprocess

        print("Installation de huggingface_hub...", flush=True)
        subprocess.check_call([sys.executable, "-m", "pip", "install", "huggingface_hub"])

    hf_transfer_active = _try_enable_hf_transfer()
    print(
        f"[INFO] Accélération hf_transfer : {'ACTIVE' if hf_transfer_active else 'inactive (téléchargement standard)'}",
        flush=True,
    )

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
    staging_root = os.path.join(comfyui_base, ".hf_staging")
    os.makedirs(staging_root, exist_ok=True)

    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN")

    selected_groups = parse_selected_groups(os.environ.get("COMFYUI_MODEL_GROUPS", "all"))
    print(f"[INFO] Groupes de modèles sélectionnés : {', '.join(sorted(selected_groups))}", flush=True)

    # Configuration des modèles
    # format: (group, repo_id, filename, destination_directory, requires_token)
    models = [
        ("sdxl", "stabilityai/stable-diffusion-xl-base-1.0", "sd_xl_base_1.0.safetensors", checkpoints_dir, False),
        ("wan22", "Comfy-Org/Wan_2.2_ComfyUI_Repackaged", "split_files/diffusion_models/wan2.2_i2v_high_noise_14B_fp8_scaled.safetensors", diffusion_models_dir, False),
        ("wan22", "Comfy-Org/Wan_2.2_ComfyUI_Repackaged", "split_files/diffusion_models/wan2.2_i2v_low_noise_14B_fp8_scaled.safetensors", diffusion_models_dir, False),
        ("wan22", "Comfy-Org/Wan_2.2_ComfyUI_Repackaged", "split_files/loras/wan2.2_i2v_lightx2v_4steps_lora_v1_high_noise.safetensors", loras_dir, False),
        ("wan22", "Comfy-Org/Wan_2.2_ComfyUI_Repackaged", "split_files/loras/wan2.2_i2v_lightx2v_4steps_lora_v1_low_noise.safetensors", loras_dir, False),
        ("wan22", "Comfy-Org/Wan_2.2_ComfyUI_Repackaged", "split_files/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors", text_encoders_dir, False),
        ("wan22", "Comfy-Org/Wan_2.2_ComfyUI_Repackaged", "split_files/vae/wan_2.1_vae.safetensors", vae_dir, False),
        ("faceswap", "ezioruan/inswapper_128.onnx", "inswapper_128.onnx", insightface_dir, False),
    ]

    print("=== Vérification et Téléchargement des modèles ComfyUI ===", flush=True)
    try:
        for group, repo_id, filename, dest_dir, requires_token in models:
            if group not in selected_groups:
                continue
            token_to_use = hf_token if requires_token else None
            if requires_token and not token_to_use:
                print(f"[WARN] Ignoré {filename} : Token HuggingFace requis mais non fourni (HF_TOKEN).", flush=True)
                continue
            download_model(repo_id, filename, dest_dir, staging_root, token=token_to_use)
    finally:
        # Clean up staging_root if empty
        try:
            if os.path.isdir(staging_root) and not os.listdir(staging_root):
                os.rmdir(staging_root)
        except OSError:
            pass
    print("=== Terminé ===", flush=True)


if __name__ == "__main__":
    main()
