"""OpenAI-compatible streaming server for OpenVINO GenAI on one device (CPU, GPU or NPU).

It plays the same role llama-server played in Phase 1: ecpipe talks to it over HTTP, so the
measurement code stays identical and only the device behind the URL changes.

One server = one model on one device. Requests are served one at a time (a lock around the
pipeline), so waiting requests queue up exactly like they would on a single busy device.

Examples:
  python scripts/ov_server.py --model models/qwen25vl_3b_int4_sym --vlm --device GPU --port 8001
  python scripts/ov_server.py --model /data/models/qwen25_1_5b_ov_int8 --device NPU --port 8002 \
      --npu-max-prompt-len 4096
"""
import argparse
import base64
import io
import json
import queue
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import openvino as ov
import openvino_genai as ov_genai
from PIL import Image

PIPE = None             # the loaded pipeline (LLMPipeline or VLMPipeline)
IS_VLM = False
LOCK = threading.Lock()  # one request on the device at a time
INFO = {}                # load/compile time etc., returned by GET /v1/models


def load_pipeline(args):
    global PIPE, IS_VLM
    IS_VLM = args.vlm
    config = {}
    if args.cache_dir:
        config["CACHE_DIR"] = args.cache_dir      # compiled-model cache (warm vs cold compile)
    if args.device == "NPU":
        config["MAX_PROMPT_LEN"] = args.npu_max_prompt_len
        config["MIN_RESPONSE_LEN"] = args.npu_min_response_len

    start = time.time()
    if IS_VLM:
        PIPE = ov_genai.VLMPipeline(args.model, args.device, **config)
    else:
        PIPE = ov_genai.LLMPipeline(args.model, args.device, **config)
    load_s = time.time() - start

    INFO.update(model=args.model, device=args.device, vlm=IS_VLM, load_s=round(load_s, 3),
                config={k: str(v) for k, v in config.items()},
                openvino=ov.__version__, genai=ov_genai.__version__)
    print(f"[ov_server] loaded {args.model} on {args.device} in {load_s:.1f}s", flush=True)


def split_messages(messages):
    """Turn OpenAI chat messages into (prompt text, list of image tensors)."""
    texts, images = [], []
    for msg in messages:
        content = msg.get("content")
        if isinstance(content, str):
            texts.append(content)
            continue
        for part in content or []:
            if part.get("type") == "text":
                texts.append(part["text"])
            elif part.get("type") == "image_url":
                url = part["image_url"]["url"]
                raw = base64.b64decode(url.split(",", 1)[1])
                img = Image.open(io.BytesIO(raw)).convert("RGB")
                images.append(ov.Tensor(np.array(img)[None]))
    return "\n".join(texts), images


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):   # keep the console quiet
        pass

    def handle(self):
        # the client closes its connection after [DONE]; that is normal, not an error
        try:
            super().handle()
        except (ConnectionResetError, BrokenPipeError):
            pass

    def do_GET(self):
        body = json.dumps({"data": [INFO]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def send_event(self, obj):
        data = obj if isinstance(obj, str) else json.dumps(obj)
        chunk = f"data: {data}\n\n".encode()
        self.wfile.write(f"{len(chunk):x}\r\n".encode() + chunk + b"\r\n")
        self.wfile.flush()

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        req = json.loads(self.rfile.read(length))
        prompt, images = split_messages(req.get("messages", []))

        config = ov_genai.GenerationConfig()
        config.max_new_tokens = int(req.get("max_tokens", 128))
        config.do_sample = False                    # greedy, same as temperature 0

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()

        # generation runs in a worker thread; the streamer hands tokens to this thread
        pieces = queue.Queue()
        result = {}

        def streamer(subword):
            pieces.put(subword)
            return ov_genai.StreamingStatus.RUNNING

        def run():
            t_wait = time.perf_counter()
            with LOCK:                               # queue behind other requests
                result["queue_s"] = time.perf_counter() - t_wait
                try:
                    if IS_VLM:
                        out = PIPE.generate(prompt, images=images, generation_config=config,
                                            streamer=streamer)
                    else:
                        out = PIPE.generate(prompt, config, streamer)
                    result["perf"] = out.perf_metrics
                except Exception as e:  # noqa: BLE001 - report the failure to the client
                    result["error"] = f"{type(e).__name__}: {e}"[:300]
            pieces.put(None)

        threading.Thread(target=run, daemon=True).start()

        while True:
            piece = pieces.get()
            if piece is None:
                break
            self.send_event({"choices": [{"index": 0, "delta": {"content": piece}}]})

        final = {"choices": [], "timings": {"queue_s": result.get("queue_s")}}
        perf = result.get("perf")
        if perf is not None:
            final["usage"] = {"prompt_tokens": perf.get_num_input_tokens(),
                              "completion_tokens": perf.get_num_generated_tokens()}
            final["timings"].update(ttft_ms=perf.get_ttft().mean,
                                    tpot_ms=perf.get_tpot().mean,
                                    generate_ms=perf.get_generate_duration().mean)
        if "error" in result:
            final["error"] = result["error"]
            print(f"[ov_server] request failed: {result['error']}", flush=True)
        self.send_event(final)
        self.send_event("[DONE]")
        self.wfile.write(b"0\r\n\r\n")
        self.wfile.flush()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, help="OpenVINO model folder")
    p.add_argument("--device", required=True, choices=["CPU", "GPU", "NPU"])
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--vlm", action="store_true", help="vision-language model (grounding)")
    p.add_argument("--cache-dir", default=None, help="OpenVINO compiled-model cache folder")
    p.add_argument("--npu-max-prompt-len", type=int, default=1024)
    p.add_argument("--npu-min-response-len", type=int, default=128)
    args = p.parse_args()

    load_pipeline(args)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"[ov_server] listening on http://127.0.0.1:{args.port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
