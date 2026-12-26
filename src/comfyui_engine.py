import argparse
import base64
import json
import mimetypes
import os
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid

try:
    import websocket
except ImportError:
    print("[WARN] websocket-client not installed. Using fallback polling.", flush=True)
    websocket = None


def queue_prompt(prompt, client_id, server_address):
    p = {"prompt": prompt, "client_id": client_id}
    data = json.dumps(p).encode("utf-8")
    req = urllib.request.Request(
        f"http://{server_address}/prompt",
        data=data,
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req) as resp:
            return json.loads(resp.read())
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {e.code} from ComfyUI /prompt: {body}") from e


def get_image(filename, subfolder, folder_type, server_address):
    data = {"filename": filename, "subfolder": subfolder, "type": folder_type}
    url_values = urllib.parse.urlencode(data)
    with urllib.request.urlopen(f"http://{server_address}/view?{url_values}") as response:
        return response.read()


def upload_image(filepath, server_address):
    filename = os.path.basename(filepath)
    mime_type = mimetypes.guess_type(filename)[0] or "application/octet-stream"
    boundary = f"----ComfyUIBoundary{uuid.uuid4().hex}"

    with open(filepath, "rb") as f:
        file_bytes = f.read()

    parts = [
        f"--{boundary}\r\n".encode("utf-8"),
        f'Content-Disposition: form-data; name="image"; filename="{filename}"\r\n'.encode("utf-8"),
        f"Content-Type: {mime_type}\r\n\r\n".encode("utf-8"),
        file_bytes,
        b"\r\n",
        f"--{boundary}\r\n".encode("utf-8"),
        b'Content-Disposition: form-data; name="overwrite"\r\n\r\n',
        b"true\r\n",
        f"--{boundary}--\r\n".encode("utf-8"),
    ]
    body = b"".join(parts)

    req = urllib.request.Request(
        f"http://{server_address}/upload/image",
        data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
    )
    try:
        with urllib.request.urlopen(req) as resp:
            return json.loads(resp.read())
    except urllib.error.HTTPError as e:
        err_body = e.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {e.code} from ComfyUI /upload/image: {err_body}") from e


def get_history(prompt_id, server_address):
    with urllib.request.urlopen(f"http://{server_address}/history/{prompt_id}") as response:
        return json.loads(response.read())


def prepare_and_upload_media(media_input, server_address, label="media"):
    """Resolve a local path, URL, or data URI and upload it to ComfyUI's input directory."""
    temp_file = None
    path_to_upload = media_input

    if media_input.startswith(("http://", "https://")):
        parsed = urllib.parse.urlparse(media_input)
        ext = os.path.splitext(parsed.path)[1] or ".png"
        temp_file = os.path.join(tempfile.gettempdir(), f"downloaded_{uuid.uuid4().hex}{ext}")
        print(f"Downloading {label} from {media_input}...", flush=True)
        urllib.request.urlretrieve(media_input, temp_file)
        path_to_upload = temp_file
    elif media_input.startswith("data:") and ";base64," in media_input:
        header, b64_data = media_input.split(";base64,", 1)
        mime = header[5:].split(";")[0]
        ext = mimetypes.guess_extension(mime) or ".bin"
        if ext == ".jpe":
            ext = ".jpg"
        temp_file = os.path.join(tempfile.gettempdir(), f"decoded_{uuid.uuid4().hex}{ext}")
        with open(temp_file, "wb") as f:
            f.write(base64.b64decode(b64_data))
        path_to_upload = temp_file

    try:
        if not os.path.exists(path_to_upload):
            raise FileNotFoundError(f"Input {label} file not found: {path_to_upload}")
        print(f"Uploading {label} {path_to_upload} to ComfyUI...", flush=True)
        up_res = upload_image(path_to_upload, server_address)
        uploaded_name = up_res.get("name")
        if not uploaded_name:
            raise RuntimeError(f"ComfyUI /upload/image returned no filename: {up_res}")
        return uploaded_name
    finally:
        if temp_file and os.path.exists(temp_file):
            os.remove(temp_file)


def _resolve_positive_clip_ids(workflow, start_id, visited=None):
    """Follow 'positive' links upstream (e.g. SamplerCustom -> LTXVConditioning -> CLIPTextEncode)."""
    if visited is None:
        visited = set()
    node_id = str(start_id)
    if node_id in visited or node_id not in workflow:
        return set()
    visited.add(node_id)
    node = workflow[node_id]
    if node.get("class_type") == "CLIPTextEncode":
        return {node_id}
    pos_link = node.get("inputs", {}).get("positive")
    if isinstance(pos_link, list) and len(pos_link) >= 1:
        return _resolve_positive_clip_ids(workflow, pos_link[0], visited)
    return set()


def inject_workflow_params(workflow, args):
    positive_clip_ids = set()

    for node_id, node in workflow.items():
        class_type = node.get("class_type", "")
        inputs = node.get("inputs", {})

        if class_type in ("KSampler", "KSamplerAdvanced", "SamplerCustom", "SamplerCustomAdvanced"):
            if "seed" in inputs:
                inputs["seed"] = args.seed
            if "noise_seed" in inputs and inputs.get("add_noise") != "disable":
                inputs["noise_seed"] = args.seed
            if args.steps is not None and "steps" in inputs:
                inputs["steps"] = args.steps
                if class_type == "KSamplerAdvanced":
                    start_at = inputs.get("start_at_step", 0)
                    end_at = inputs.get("end_at_step", 0)
                    split_step = max(1, args.steps // 2)
                    if start_at == 0 and 0 < end_at < 1000:
                        inputs["end_at_step"] = split_step
                    elif start_at > 0:
                        inputs["start_at_step"] = split_step
            if args.strength is not None and "denoise" in inputs:
                inputs["denoise"] = args.strength
            pos_link = inputs.get("positive")
            if isinstance(pos_link, list) and len(pos_link) >= 1:
                positive_clip_ids.update(_resolve_positive_clip_ids(workflow, pos_link[0]))
        elif class_type == "RandomNoise":
            if "noise_seed" in inputs:
                inputs["noise_seed"] = args.seed
        elif class_type == "LTXVScheduler":
            if args.steps is not None and "steps" in inputs:
                inputs["steps"] = args.steps
        elif class_type == "SplitSigmasDenoise":
            if args.strength is not None and "denoise" in inputs:
                inputs["denoise"] = args.strength
        elif class_type == "CheckpointLoaderSimple" and args.model is not None:
            inputs["ckpt_name"] = args.model
        elif class_type == "EmptyLatentImage":
            if args.width is not None:
                inputs["width"] = args.width
            if args.height is not None:
                inputs["height"] = args.height
        elif class_type in ("LTXVImgToVideo", "WanImageToVideo", "WanFirstLastFrameToVideo"):
            if args.width is not None:
                inputs["width"] = args.width
            if args.height is not None:
                inputs["height"] = args.height
            if getattr(args, "length", None) is not None:
                inputs["length"] = args.length
        elif class_type == "LTXVConditioning":
            if getattr(args, "fps", None) is not None:
                inputs["frame_rate"] = float(args.fps)
        elif class_type == "VHS_VideoCombine":
            if getattr(args, "fps", None) is not None:
                inputs["frame_rate"] = int(args.fps)

    # Inject positive prompt into CLIPTextEncode nodes connected to sampler positive input
    prompt_injected = False
    for pos_id in positive_clip_ids:
        node = workflow.get(pos_id)
        if node and node.get("class_type") == "CLIPTextEncode" and "text" in node.get("inputs", {}):
            node["inputs"]["text"] = args.prompt
            prompt_injected = True

    if not prompt_injected:
        for node_id, node in workflow.items():
            if node.get("class_type") == "CLIPTextEncode":
                title = node.get("_meta", {}).get("title", "").lower()
                if "negative" not in title:
                    node["inputs"]["text"] = args.prompt
                    break


def main():
    parser = argparse.ArgumentParser(description="ComfyUI Headless Engine")
    parser.add_argument("--prompt", type=str, required=True)
    parser.add_argument("--output", type=str, required=True)
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--width", type=int, default=None)
    parser.add_argument("--height", type=int, default=None)
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workflow", type=str, required=True, help="Path to JSON workflow API file")
    parser.add_argument("--server", type=str, default="127.0.0.1:8188", help="ComfyUI Server Address")
    parser.add_argument("--input_image", type=str, default=None, help="Input image/video for LoadImage or VHS_LoadVideo nodes")
    parser.add_argument("--input_image2", type=str, default=None, help="Second input image (Source Face for FaceSwap or End Frame for Transitions)")
    parser.add_argument("--strength", type=float, default=None, help="Denoise strength for Img2Img / Vid2Vid")
    parser.add_argument("--length", type=int, default=None, help="Video frame count for LTXVImgToVideo (must be 8n+1, e.g. 33, 49, 73)")
    parser.add_argument("--fps", type=int, default=None, help="Output frame rate for video workflows")

    args = parser.parse_args()

    with open(args.workflow, "r", encoding="utf-8") as f:
        workflow = json.load(f)

    inject_workflow_params(workflow, args)

    uploaded_image_name = None
    if args.input_image:
        try:
            uploaded_image_name = prepare_and_upload_media(args.input_image, args.server, label="input")
        except Exception as e:
            print(f"[ERROR] Failed to upload input media '{args.input_image}': {e}", flush=True)
            sys.exit(1)

    uploaded_image2_name = None
    if args.input_image2:
        try:
            uploaded_image2_name = prepare_and_upload_media(args.input_image2, args.server, label="input 2")
        except Exception as e:
            print(f"[ERROR] Failed to upload input media 2 '{args.input_image2}': {e}", flush=True)
            sys.exit(1)

    # Assign uploaded media to LoadImage / LoadVideo nodes
    load_image_nodes = []
    load_video_nodes = []
    for node_id, node in workflow.items():
        class_type = node.get("class_type")
        if class_type == "LoadImage":
            load_image_nodes.append(node)
        elif class_type in ("VHS_LoadVideo", "VHS_LoadVideoFFmpeg", "LoadVideo"):
            load_video_nodes.append(node)

    if uploaded_image_name and not uploaded_image2_name:
        for node in load_image_nodes:
            node["inputs"]["image"] = uploaded_image_name
        for node in load_video_nodes:
            if "video" in node["inputs"]:
                node["inputs"]["video"] = uploaded_image_name
    elif uploaded_image_name and uploaded_image2_name:
        for node in load_image_nodes:
            title = node.get("_meta", {}).get("title", "").lower()
            if "source" in title or "face" in title or "end" in title or "last" in title:
                node["inputs"]["image"] = uploaded_image2_name
            elif "target" in title or "base" in title or "start" in title or "first" in title:
                node["inputs"]["image"] = uploaded_image_name
            else:
                if node == load_image_nodes[0]:
                    node["inputs"]["image"] = uploaded_image_name
                else:
                    node["inputs"]["image"] = uploaded_image2_name

    client_id = str(uuid.uuid4())

    ws = None
    try:
        if websocket is not None:
            ws = websocket.WebSocket()
            ws.connect(f"ws://{args.server}/ws?clientId={client_id}")
    except Exception as e:
        print(f"[WARN] WebSocket connection failed. Using polling. {e}", flush=True)
        ws = None

    print(f"Queueing prompt to ComfyUI at {args.server}...", flush=True)
    try:
        response = queue_prompt(workflow, client_id, args.server)
        prompt_id = response["prompt_id"]
    except Exception as e:
        if ws:
            ws.close()
        print(f"[ERROR] Could not queue prompt to ComfyUI at {args.server}: {e}", flush=True)
        sys.exit(1)

    print(f"Prompt queued, ID: {prompt_id}", flush=True)

    execution_failed = False
    if ws:
        try:
            while True:
                out = ws.recv()
                if isinstance(out, str):
                    message = json.loads(out)
                    msg_type = message.get("type")
                    data = message.get("data", {})
                    if msg_type == "executing":
                        if data.get("node") is None and data.get("prompt_id") == prompt_id:
                            break
                    elif msg_type == "execution_success":
                        if data.get("prompt_id") == prompt_id:
                            break
                    elif msg_type == "execution_error":
                        if data.get("prompt_id") == prompt_id:
                            node_type = data.get("node_type", "unknown")
                            exc_msg = data.get("exception_message", "Unknown execution error")
                            print(f"[ERROR] ComfyUI node '{node_type}' failed: {exc_msg}", flush=True)
                            execution_failed = True
                            break
                    elif msg_type == "progress":
                        print(f"Progress: {data.get('value')}/{data.get('max')}", flush=True)
        finally:
            ws.close()
    else:
        print("Polling for history...", flush=True)
        while True:
            time.sleep(2)
            history = get_history(prompt_id, args.server)
            if prompt_id in history:
                break

    if execution_failed:
        sys.exit(1)

    history = get_history(prompt_id, args.server)
    prompt_history = history.get(prompt_id, {})
    status = prompt_history.get("status", {})
    if status.get("status_str") == "error":
        print(f"[ERROR] ComfyUI execution reported error: {status}", flush=True)
        sys.exit(1)

    media_data = None
    output_ext = os.path.splitext(args.output)[1].lower()
    if output_ext in (".mp4", ".webm", ".mov", ".gif"):
        media_keys = ("gifs", "videos", "images")
    else:
        media_keys = ("images", "gifs", "videos")

    try:
        outputs = prompt_history.get("outputs", {})
        for media_key in media_keys:
            for node_id, node_output in outputs.items():
                if media_key in node_output:
                    for media in node_output[media_key]:
                        media_data = get_image(
                            media["filename"],
                            media.get("subfolder", ""),
                            media.get("type", "output"),
                            args.server,
                        )
                        break
                if media_data:
                    break
            if media_data:
                break
    except Exception as e:
        print(f"[ERROR] Failed to extract output media from history: {e}", flush=True)
        sys.exit(1)

    if media_data:
        with open(args.output, "wb") as f:
            f.write(media_data)
        print(f"Saved generated output to {args.output}", flush=True)
    else:
        print(f"[ERROR] No media data found in ComfyUI output. History outputs: {prompt_history.get('outputs')}", flush=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
