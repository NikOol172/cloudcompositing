#!/usr/bin/env python3
"""
High-Performance Local Image-to-Image & Inpainting Engine using PyTorch & HuggingFace Diffusers.
Optimized for CUDA / Pod GPUs with FP16, VAE slicing, and CPU offload support.
"""

import os
import sys

# Strip foreign Python version paths injected via PYTHONPATH (e.g. python3.10 when running Python 3.11)
_cur_py = f"python{sys.version_info.major}.{sys.version_info.minor}"
sys.path = [p for p in sys.path if not ("/python3." in p and _cur_py not in p)]

import site

# Configure caches without clobbering parent env if already set
base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("HF_HOME", os.path.join(base_dir, ".hf_cache"))
os.environ.setdefault("HF_HUB_CACHE", os.path.join(base_dir, ".hf_cache", "hub"))
os.environ.setdefault("HUGGINGFACE_HUB_CACHE", os.path.join(base_dir, ".hf_cache", "hub"))
os.environ.setdefault("DIFFUSERS_CACHE", os.path.join(base_dir, ".hf_cache", "diffusers"))
os.environ.setdefault("TRANSFORMERS_CACHE", os.path.join(base_dir, ".hf_cache", "transformers"))
os.environ.setdefault("TORCH_HOME", os.path.join(base_dir, ".torch_cache"))

# Ensure user site-packages and matching dist-packages are in sys.path
for p in [
    site.getusersitepackages(),
    os.path.expanduser(f"~/.local/lib/{_cur_py}/site-packages"),
    f"/usr/local/lib/{_cur_py}/dist-packages",
    "/usr/lib/python3/dist-packages",
]:
    if p and os.path.exists(p) and p not in sys.path:
        sys.path.append(p)

import argparse
import time
from PIL import Image

def parse_args():
    parser = argparse.ArgumentParser(description="Local Diffusers Image-to-Image & Inpainting Generation Engine")
    parser.add_argument("--image", required=True, help="Input source image file path")
    parser.add_argument("--mask", default=None, help="Optional binary mask image file path for Inpainting")
    parser.add_argument("--prompt", required=True, help="Text prompt for image transformation or inpainting")
    parser.add_argument("--output", required=True, help="Destination path for the generated image PNG/JPG")
    parser.add_argument(
        "--model",
        default="stabilityai/sdxl-turbo",
        help="HuggingFace model ID or local path (e.g. stabilityai/sdxl-turbo, ByteDance/SDXL-Lightning, runwayml/stable-diffusion-v1-5)",
    )
    parser.add_argument("--strength", type=float, default=0.70, help="Transformation strength / denoise (0.0 to 1.0, default: 0.70)")
    parser.add_argument("--width", type=int, default=0, help="Output image width (0 = maintain/auto based on image)")
    parser.add_argument("--height", type=int, default=0, help="Output image height (0 = maintain/auto based on image)")
    parser.add_argument("--steps", type=int, default=0, help="Inference steps (0 = auto based on model)")
    parser.add_argument("--guidance-scale", type=float, default=-1.0, help="Guidance scale (-1.0 = auto)")
    parser.add_argument("--seed", type=int, default=-1, help="Random seed (-1 = random)")
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto", help="Compute device (auto, cuda, cpu)")

    # LoRA options
    parser.add_argument("--lora", default=None, help="Optional path to a LoRA .safetensors file or HF repo")
    parser.add_argument("--lora-scale", type=float, default=0.8, help="LoRA influence weight (default: 0.8)")

    # ControlNet options
    parser.add_argument("--controlnet-image", default=None, help="Guidance source image path for ControlNet")
    parser.add_argument("--controlnet-type", choices=["canny", "depth", "pose"], default=None, help="Optional ControlNet conditioning type")
    parser.add_argument("--controlnet-scale", type=float, default=0.8, help="ControlNet conditioning scale (default: 0.8)")
    parser.add_argument("--controlnet-save-edge", default=None, help="Optional path to save preprocessed control edge map")
    return parser.parse_args()

def main():
    args = parse_args()

    try:
        import torch
        if not hasattr(torch, "xpu"):
            class _DummyXpu:
                @staticmethod
                def is_available(): return False
                @staticmethod
                def device_count(): return 0
                @staticmethod
                def empty_cache(): pass
                def __getattr__(self, name): return lambda *args, **kwargs: None
            torch.xpu = _DummyXpu()
        from diffusers import AutoPipelineForImage2Image, AutoPipelineForInpainting
    except ImportError:
        print(
            "[ERROR] PyTorch or Diffusers is not installed.\n"
            "Please run: pip install -r requirements-local-gpu.txt\n"
            "Or: pip install torch diffusers transformers accelerate safetensors pillow",
            file=sys.stderr,
        )
        sys.exit(1)

    if not os.path.exists(args.image):
        print(f"[ERROR] Source image not found: {args.image}", file=sys.stderr)
        sys.exit(1)

    has_mask = bool(args.mask and os.path.exists(args.mask))

    # Determine compute device
    if args.device == "cuda":
        if not torch.cuda.is_available():
            print("[WARN] CUDA requested but not available. Falling back to CPU.", file=sys.stderr)
            device = "cpu"
        else:
            device = "cuda"
    elif args.device == "cpu":
        device = "cpu"
    else:  # auto
        device = "cuda" if torch.cuda.is_available() else "cpu"

    if device == "cuda":
        gpu_name = torch.cuda.get_device_name(0)
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        print(f"[INFO] Using GPU acceleration on '{gpu_name}' ({vram_gb:.1f} GB VRAM) with FP16 precision.")
        dtype = torch.float16
    else:
        print("[INFO] Running on CPU with FP32 precision (for best speed, run on a machine with CUDA GPU).")
        dtype = torch.float32

    # Load and prepare source image
    init_image = Image.open(args.image).convert("RGB")
    orig_w, orig_h = init_image.size

    target_w = args.width if args.width > 0 else orig_w
    target_h = args.height if args.height > 0 else orig_h

    # Ensure multiple of 8
    target_w = (target_w // 8) * 8
    target_h = (target_h // 8) * 8

    # Limit maximum dimension for 8GB VRAM safety
    max_dim = 1024 if device == "cuda" else 512
    if target_w > max_dim or target_h > max_dim:
        ratio = min(max_dim / target_w, max_dim / target_h)
        target_w = (int(target_w * ratio) // 8) * 8
        target_h = (int(target_h * ratio) // 8) * 8

    init_image = init_image.resize((target_w, target_h), Image.LANCZOS)

    mask_image = None
    if has_mask:
        print(f"[INFO] Mask provided: {args.mask}. Loading in Inpainting mode.")
        mask_image = Image.open(args.mask).convert("RGB").resize((target_w, target_h), Image.NEAREST)

    # Determine optimal parameters based on model type
    model_lower = args.model.lower()
    is_turbo = "turbo" in model_lower
    is_lightning = "lightning" in model_lower

    steps = args.steps
    if steps <= 0:
        if is_turbo:
            steps = 4
        elif is_lightning:
            steps = 6
        else:
            steps = 25

    guidance_scale = args.guidance_scale
    if guidance_scale < 0:
        if is_turbo:
            guidance_scale = 0.0  # SDXL-Turbo doesn't use CFG guidance
        elif is_lightning:
            guidance_scale = 1.5
        else:
            guidance_scale = 7.5

    strength = max(0.05, min(1.0, args.strength))

    # Seed
    if args.seed >= 0:
        seed = args.seed
    else:
        seed = int(time.time() * 1000) % (2**31)

    generator = torch.Generator(device=device).manual_seed(seed)

    # Preprocess ControlNet image if requested
    has_controlnet = bool(args.controlnet_type)
    control_image = None
    controlnet = None

    if has_controlnet:
        import cv2
        import numpy as np
        from diffusers import ControlNetModel

        ref_source = args.controlnet_image if (args.controlnet_image and os.path.exists(args.controlnet_image)) else args.image
        print(f"[INFO] Initializing ControlNet (Type: '{args.controlnet_type}', Scale: {args.controlnet_scale}) from '{ref_source}'...")
        raw_control = Image.open(ref_source).convert("RGB")
        raw_control = raw_control.resize((target_w, target_h), Image.Resampling.LANCZOS)
        np_control = np.array(raw_control)

        if args.controlnet_type == "canny":
            print("[INFO] Computing Canny edges from control image...")
            canny_edges = cv2.Canny(np_control, 100, 200)
            canny_edges = np.stack([canny_edges] * 3, axis=2)
            control_image = Image.fromarray(canny_edges)
            control_model_id = "diffusers/controlnet-canny-sdxl-1.0"
        elif args.controlnet_type == "depth":
            print("[INFO] Using ControlNet Depth model...")
            control_image = raw_control
            control_model_id = "diffusers/controlnet-depth-sdxl-1.0"
        else:
            control_image = raw_control
            control_model_id = "diffusers/controlnet-canny-sdxl-1.0"

        if args.controlnet_save_edge:
            try:
                control_image.save(args.controlnet_save_edge)
                print(f"[INFO] Control map saved to: {args.controlnet_save_edge}")
            except Exception as e:
                print(f"[WARN] Could not save control map: {e}")

        print(f"[INFO] Loading ControlNet model weights: '{control_model_id}'...")
        controlnet = ControlNetModel.from_pretrained(
            control_model_id,
            torch_dtype=dtype,
            variant="fp16" if dtype == torch.float16 else None,
            use_safetensors=True,
        )

    mode_label = "Inpainting (Masked)" if has_mask else ("ControlNet Img2Img" if has_controlnet else "Image-to-Image")
    print(f"[INFO] Loading model '{args.model}' for {mode_label}...")
    start_load = time.time()

    if has_controlnet:
        from diffusers import StableDiffusionXLControlNetImg2ImgPipeline
        base_sdxl = "stabilityai/stable-diffusion-xl-base-1.0" if not is_sdxl else args.model
        pipe = StableDiffusionXLControlNetImg2ImgPipeline.from_pretrained(
            base_sdxl,
            controlnet=controlnet,
            torch_dtype=dtype,
            variant="fp16" if dtype == torch.float16 else None,
            use_safetensors=True,
        )
    elif is_lightning and ("bytedance" in model_lower or args.model == "ByteDance/SDXL-Lightning"):
        from diffusers import StableDiffusionXLImg2ImgPipeline, StableDiffusionXLInpaintPipeline, UNet2DConditionModel, EulerDiscreteScheduler
        from huggingface_hub import hf_hub_download
        from safetensors.torch import load_file

        base = "stabilityai/stable-diffusion-xl-base-1.0"
        step_str = f"{steps}step" if steps in [2, 4, 8] else "4step"
        ckpt_name = f"sdxl_lightning_{step_str}_unet.safetensors"
        print(f"[INFO] Loading SDXL-Lightning UNet '{ckpt_name}' on top of '{base}'...")

        unet_config = UNet2DConditionModel.load_config(base, subfolder="unet")
        unet = UNet2DConditionModel.from_config(unet_config).to(dtype=dtype)
        ckpt_file = hf_hub_download("ByteDance/SDXL-Lightning", ckpt_name)
        state_dict = load_file(ckpt_file, device="cpu")
        unet.load_state_dict(state_dict)
        del state_dict

        pipe_lightning_class = StableDiffusionXLInpaintPipeline if has_mask else StableDiffusionXLImg2ImgPipeline
        pipe = pipe_lightning_class.from_pretrained(
            base,
            unet=unet,
            torch_dtype=dtype,
            variant="fp16" if dtype == torch.float16 else None,
            use_safetensors=True,
        )
        pipe.scheduler = EulerDiscreteScheduler.from_config(pipe.scheduler.config, timestep_spacing="trailing")
    else:
        pipe_class = AutoPipelineForInpainting if has_mask else AutoPipelineForImage2Image
        try:
            pipe = pipe_class.from_pretrained(
                args.model,
                torch_dtype=dtype,
                variant="fp16" if dtype == torch.float16 else None,
                use_safetensors=True,
            )
        except Exception as e:
            print(f"[WARN] Standard load failed ({e}), attempting fallback load without variant='fp16'...", file=sys.stderr)
            pipe = pipe_class.from_pretrained(
                args.model,
                torch_dtype=dtype,
                use_safetensors=True,
            )

    # Load custom LoRA if provided
    if args.lora:
        lora_target = args.lora.strip()
        if os.path.exists(lora_target):
            print(f"[INFO] Loading custom LoRA weights from '{lora_target}' (Scale: {args.lora_scale})...")
            try:
                if os.path.isfile(lora_target):
                    lora_dir = os.path.dirname(os.path.abspath(lora_target))
                    lora_file = os.path.basename(lora_target)
                    pipe.load_lora_weights(lora_dir, weight_name=lora_file)
                else:
                    pipe.load_lora_weights(lora_target)

                if hasattr(pipe, "fuse_lora"):
                    pipe.fuse_lora(lora_scale=args.lora_scale)
                print("[INFO] LoRA weights successfully merged into pipeline.")
            except Exception as e:
                print(f"[WARN] Failed to load LoRA weights: {e}", file=sys.stderr)
        else:
            print(f"[WARN] Specified LoRA file '{lora_target}' was not found.", file=sys.stderr)

    # Memory optimizations for CUDA GPUs
    if device == "cuda":
        try:
            pipe.enable_model_cpu_offload()
            print("[INFO] Model CPU offloading active (optimal for 8GB VRAM).")
        except Exception:
            pipe.to("cuda")

        try:
            pipe.enable_vae_slicing()
            pipe.enable_vae_tiling()
        except Exception:
            pass
    else:
        pipe.to("cpu")

    load_time = time.time() - start_load
    print(f"[INFO] Model loaded in {load_time:.2f}s.")
    print(f"[INFO] Processing: {target_w}x{target_h}, strength: {strength}, {steps} steps, CFG: {guidance_scale}, Seed: {seed}")
    if has_controlnet:
        print(f"[INFO] ControlNet Active: Type={args.controlnet_type}, Scale={args.controlnet_scale}")
    print(f"[INFO] Prompt: '{args.prompt}'")

    # Step callback for streaming progress
    def progress_callback(pipe_obj, step_index, timestep, callback_kwargs):
        pct = ((step_index + 1) / max(1, steps)) * 100
        print(f"[PROGRESS] Step {step_index + 1}/{steps} ({pct:.0f}%)", flush=True)
        return callback_kwargs

    start_gen = time.time()

    # Run inference
    call_kwargs = {
        "prompt": args.prompt,
        "image": init_image,
        "strength": strength,
        "num_inference_steps": steps,
        "guidance_scale": guidance_scale,
        "generator": generator,
        "callback_on_step_end": progress_callback,
    }

    if has_controlnet and control_image is not None:
        call_kwargs["control_image"] = control_image
        call_kwargs["controlnet_conditioning_scale"] = args.controlnet_scale

    if has_mask and mask_image is not None:
        call_kwargs["mask_image"] = mask_image

    image = pipe(**call_kwargs).images[0]

    gen_time = time.time() - start_gen
    print(f"[INFO] Transformation completed in {gen_time:.2f}s.")

    # Ensure output directory exists
    out_dir = os.path.dirname(os.path.abspath(args.output))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    image.save(args.output)
    print(f"[SUCCESS] Result saved successfully to: {args.output}")

if __name__ == "__main__":
    main()
