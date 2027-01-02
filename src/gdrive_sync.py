#!/usr/bin/env python3
"""
Synchronisation hybride Google Drive (via rclone) pour CloudCompositing.
Permet d'exécuter des pods Runpod éphémères sans volume réseau persistant :
  - Les modèles IA publics (Wan 2.2, SDXL, InSwapper) viennent de HuggingFace (+ hf_transfer).
  - Les projets (timelapses, datasets, vidéos finales .mp4 et custom_models) sont synchronisés
    avec Google Drive via rclone copy (non destructif).

Variables d'environnement :
  - RCLONE_CONF_B64           : contenu de rclone.conf encodé en base64 (secret Runpod)
  - RCLONE_CONFIG             : chemin optionnel du fichier rclone.conf
  - GDRIVE_REMOTE             : remote et dossier racine (défaut: gdrive:CloudCompositing)
  - GDRIVE_SYNC_CUSTOM_MODELS : si "0", n'importe pas custom_models vers ComfyUI/models
  - COMFYUI_DIR               : chemin de ComfyUI (défaut: <workspace>/ComfyUI)
"""

import argparse
import base64
import binascii
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import List, Optional, Tuple


DEFAULT_REMOTE = "gdrive:CloudCompositing"
PROJECT_NAME_RE = re.compile(r"^[A-Za-z0-9_-]+$")
COMMON_COPY_FLAGS = [
    "--update",
    "--transfers", "8",
    "--checkers", "16",
    "--fast-list",
]
PUSH_EXCLUDE_FLAGS = [
    "--exclude", "prepared/**",
    "--exclude", "*.tmp",
    "--exclude", "__pycache__/**",
]


def get_config_path() -> Path:
    env_path = os.environ.get("RCLONE_CONFIG", "").strip()
    if env_path:
        return Path(env_path).expanduser()
    return Path.home() / ".config" / "rclone" / "rclone.conf"


def get_remote() -> str:
    remote = os.environ.get("GDRIVE_REMOTE", DEFAULT_REMOTE).strip()
    return remote.rstrip("/") if remote else DEFAULT_REMOTE


def get_remote_name(remote: str) -> str:
    if ":" not in remote:
        return remote.strip()
    return remote.split(":", 1)[0].strip()


def validate_project_name(name: str) -> str:
    if not name or not PROJECT_NAME_RE.match(name):
        raise ValueError("Nom de projet invalide (autorisés : lettres, chiffres, _, -).")
    return name


def init_rclone_config() -> Path:
    """Matérialise rclone.conf depuis RCLONE_CONF_B64 sans jamais logger le secret."""
    cfg_path = get_config_path()
    b64_raw = os.environ.get("RCLONE_CONF_B64", "")
    b64_clean = "".join(b64_raw.split())
    if not b64_clean:
        return cfg_path

    try:
        decoded = base64.b64decode(b64_clean, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise RuntimeError(f"RCLONE_CONF_B64 invalide (décodage base64 impossible): {exc}") from exc

    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    cfg_path.write_bytes(decoded)
    if os.name != "nt":
        try:
            os.chmod(cfg_path, 0o600)
        except OSError:
            pass
    return cfg_path


def find_rclone() -> Optional[str]:
    return shutil.which("rclone")


def is_remote_configured(rclone_bin: str, remote_name: str, cfg_path: Path) -> bool:
    if not remote_name:
        return False
    env = os.environ.copy()
    if cfg_path.exists():
        env["RCLONE_CONFIG"] = str(cfg_path)
    try:
        proc = subprocess.run(
            [rclone_bin, "listremotes"],
            capture_output=True,
            text=True,
            timeout=15,
            env=env,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    if proc.returncode != 0:
        return False
    target = f"{remote_name}:"
    remotes = {line.strip() for line in proc.stdout.splitlines() if line.strip()}
    return target in remotes


def require_rclone_ready() -> Tuple[str, str, Path]:
    cfg_path = init_rclone_config()
    rclone_bin = find_rclone()
    if not rclone_bin:
        raise RuntimeError(
            "rclone n'est pas installé sur cette machine. "
            "Sur Windows : winget install Rclone.Rclone"
        )
    remote = get_remote()
    remote_name = get_remote_name(remote)
    if not is_remote_configured(rclone_bin, remote_name, cfg_path):
        raise RuntimeError(
            f"Le remote rclone '{remote_name}:' n'est pas configuré "
            f"(fichier attendu : {cfg_path}, ou variable secrète RCLONE_CONF_B64)."
        )
    return rclone_bin, remote, cfg_path


def _rclone_env(cfg_path: Path) -> dict:
    env = os.environ.copy()
    if cfg_path.exists():
        env["RCLONE_CONFIG"] = str(cfg_path)
    return env


def remote_dir_exists(rclone_bin: str, remote_path: str, cfg_path: Path) -> bool:
    """Vérifie si un dossier distant existe sans lever d'erreur lors d'un premier lancement."""
    try:
        proc = subprocess.run(
            [rclone_bin, "lsf", "--max-depth", "1", remote_path],
            capture_output=True,
            text=True,
            timeout=30,
            env=_rclone_env(cfg_path),
        )
        return proc.returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def run_rclone_copy(
    rclone_bin: str,
    src: str,
    dst: str,
    cfg_path: Path,
    extra_flags: Optional[List[str]] = None,
    label: str = "",
) -> str:
    cmd = [rclone_bin, "copy", src, dst, *COMMON_COPY_FLAGS]
    if extra_flags:
        cmd.extend(extra_flags)
    if label:
        print(f"[GDRIVE] {label}: {src} -> {dst}", flush=True)
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        env=_rclone_env(cfg_path),
    )
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or "").strip()
        raise RuntimeError(f"Échec rclone copy ({label or src}): {err}")
    return (proc.stdout or "").strip()


def cmd_init(_args: argparse.Namespace) -> int:
    cfg_path = init_rclone_config()
    if os.environ.get("RCLONE_CONF_B64", "").strip():
        print(f"[GDRIVE] Configuration rclone initialisée dans {cfg_path}")
    else:
        print(f"[GDRIVE] Aucune variable RCLONE_CONF_B64 définie (config: {cfg_path})")
    return 0


def cmd_status(args: argparse.Namespace) -> int:
    workspace = str(Path(args.workspace).resolve())
    cfg_error: Optional[str] = None
    try:
        cfg_path = init_rclone_config()
    except RuntimeError as exc:
        cfg_path = get_config_path()
        cfg_error = str(exc)

    rclone_bin = find_rclone()
    remote = get_remote()
    remote_name = get_remote_name(remote)
    configured = bool(rclone_bin and cfg_error is None and is_remote_configured(rclone_bin, remote_name, cfg_path))

    payload = {
        "rclone_installed": bool(rclone_bin),
        "configured": configured,
        "remote": remote,
        "remote_name": remote_name,
        "config_path": str(cfg_path),
        "workspace": workspace,
    }
    if cfg_error:
        payload["error"] = cfg_error
    print(json.dumps(payload))
    return 0


def cmd_pull(args: argparse.Namespace) -> int:
    rclone_bin, remote, cfg_path = require_rclone_ready()
    workspace = Path(args.workspace).resolve()
    workspace.mkdir(parents=True, exist_ok=True)
    synced_any = False

    if args.project:
        project = validate_project_name(args.project)
        remote_proj = f"{remote}/timelapses/{project}"
        local_proj = workspace / "timelapses" / project
        if remote_dir_exists(rclone_bin, remote_proj, cfg_path):
            local_proj.mkdir(parents=True, exist_ok=True)
            run_rclone_copy(
                rclone_bin,
                remote_proj,
                str(local_proj),
                cfg_path,
                label=f"Import projet {project}",
            )
            synced_any = True
        else:
            print(f"[GDRIVE] Dossier distant absent (ignoré): {remote_proj}", flush=True)

        remote_out = f"{remote}/outputs"
        if remote_dir_exists(rclone_bin, remote_out, cfg_path):
            run_rclone_copy(
                rclone_bin,
                remote_out,
                str(workspace),
                cfg_path,
                extra_flags=[
                    "--include", f"{project}*.mp4",
                    "--include", f"timelapse_{project}*.mp4",
                ],
                label=f"Import vidéos {project}",
            )
            synced_any = True
        else:
            print(f"[GDRIVE] Dossier distant absent (ignoré): {remote_out}", flush=True)
    else:
        for folder in ("timelapses", "datasets"):
            remote_dir = f"{remote}/{folder}"
            local_dir = workspace / folder
            if remote_dir_exists(rclone_bin, remote_dir, cfg_path):
                local_dir.mkdir(parents=True, exist_ok=True)
                run_rclone_copy(
                    rclone_bin,
                    remote_dir,
                    str(local_dir),
                    cfg_path,
                    label=f"Import {folder}",
                )
                synced_any = True
            else:
                print(f"[GDRIVE] Dossier distant absent (ignoré): {remote_dir}", flush=True)

        remote_out = f"{remote}/outputs"
        if remote_dir_exists(rclone_bin, remote_out, cfg_path):
            run_rclone_copy(
                rclone_bin,
                remote_out,
                str(workspace),
                cfg_path,
                label="Import outputs",
            )
            synced_any = True
        else:
            print(f"[GDRIVE] Dossier distant absent (ignoré): {remote_out}", flush=True)

        if os.environ.get("GDRIVE_SYNC_CUSTOM_MODELS", "1").strip() != "0":
            comfy_dir = Path(os.environ.get("COMFYUI_DIR", str(workspace / "ComfyUI")))
            remote_models = f"{remote}/custom_models"
            if comfy_dir.is_dir() and remote_dir_exists(rclone_bin, remote_models, cfg_path):
                local_models = comfy_dir / "models"
                local_models.mkdir(parents=True, exist_ok=True)
                run_rclone_copy(
                    rclone_bin,
                    remote_models,
                    str(local_models),
                    cfg_path,
                    label="Import custom_models",
                )
                synced_any = True

    if synced_any:
        print("[GDRIVE] Import terminé avec succès.", flush=True)
    else:
        print("[GDRIVE] Rien à importer pour le moment (dossiers distants pas encore créés).", flush=True)
    return 0


def _matching_project_mp4s(workspace: Path, project: str) -> List[Path]:
    matches: List[Path] = []
    if not workspace.is_dir():
        return matches
    for pattern in (f"{project}*.mp4", f"timelapse_{project}*.mp4"):
        for p in workspace.glob(pattern):
            if p.is_file() and p not in matches:
                matches.append(p)
    return matches


def cmd_push(args: argparse.Namespace) -> int:
    rclone_bin, remote, cfg_path = require_rclone_ready()
    workspace = Path(args.workspace).resolve()
    synced_any = False

    if args.project:
        project = validate_project_name(args.project)
        local_proj = workspace / "timelapses" / project
        remote_proj = f"{remote}/timelapses/{project}"
        if local_proj.is_dir():
            run_rclone_copy(
                rclone_bin,
                str(local_proj),
                remote_proj,
                cfg_path,
                extra_flags=PUSH_EXCLUDE_FLAGS,
                label=f"Sauvegarde projet {project}",
            )
            synced_any = True
        else:
            print(f"[GDRIVE] Dossier local absent (ignoré): {local_proj}", flush=True)

        mp4s = _matching_project_mp4s(workspace, project)
        if mp4s:
            run_rclone_copy(
                rclone_bin,
                str(workspace),
                f"{remote}/outputs",
                cfg_path,
                extra_flags=[
                    "--max-depth", "1",
                    "--include", f"{project}*.mp4",
                    "--include", f"timelapse_{project}*.mp4",
                    *PUSH_EXCLUDE_FLAGS,
                ],
                label=f"Sauvegarde vidéos {project}",
            )
            synced_any = True
    else:
        for folder in ("timelapses", "datasets"):
            local_dir = workspace / folder
            remote_dir = f"{remote}/{folder}"
            if local_dir.is_dir():
                run_rclone_copy(
                    rclone_bin,
                    str(local_dir),
                    remote_dir,
                    cfg_path,
                    extra_flags=PUSH_EXCLUDE_FLAGS,
                    label=f"Sauvegarde {folder}",
                )
                synced_any = True
            else:
                print(f"[GDRIVE] Dossier local absent (ignoré): {local_dir}", flush=True)

        if workspace.is_dir() and any(p.is_file() for p in workspace.glob("*.mp4")):
            run_rclone_copy(
                rclone_bin,
                str(workspace),
                f"{remote}/outputs",
                cfg_path,
                extra_flags=[
                    "--max-depth", "1",
                    "--include", "*.mp4",
                    *PUSH_EXCLUDE_FLAGS,
                ],
                label="Sauvegarde outputs (.mp4)",
            )
            synced_any = True

    if synced_any:
        print("[GDRIVE] Sauvegarde terminée avec succès.", flush=True)
    else:
        print("[GDRIVE] Rien à sauvegarder pour le moment.", flush=True)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Synchronisation Google Drive (rclone) pour CloudCompositing")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("init", help="Initialise rclone.conf depuis RCLONE_CONF_B64")

    p_status = sub.add_parser("status", help="Retourne l'état rclone/Google Drive en JSON")
    p_status.add_argument("--workspace", default=".", help="Dossier workspace local")

    p_pull = sub.add_parser("pull", help="Importe les fichiers depuis Google Drive")
    p_pull.add_argument("--workspace", default=".", help="Dossier workspace local")
    p_pull.add_argument("--project", default=None, help="Nom de projet timelapse spécifique")

    p_push = sub.add_parser("push", help="Sauvegarde les fichiers vers Google Drive")
    p_push.add_argument("--workspace", default=".", help="Dossier workspace local")
    p_push.add_argument("--project", default=None, help="Nom de projet timelapse spécifique")

    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    try:
        if args.command == "init":
            return cmd_init(args)
        if args.command == "status":
            return cmd_status(args)
        if args.command == "pull":
            return cmd_pull(args)
        if args.command == "push":
            return cmd_push(args)
        parser.error(f"Commande inconnue: {args.command}")
        return 2
    except (RuntimeError, ValueError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
