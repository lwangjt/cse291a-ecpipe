import time
import numpy as np
import openvino as ov
import openvino_genai as ov_genai
from PIL import Image, ImageDraw

MODEL_DIR = "models/qwen25vl_3b_int4_sym"
PROMPT = "Where is the Submit button? Answer with (x, y) pixel coordinates."

# simple synthetic screenshot: a blue "Submit" button on a white page
image = Image.new("RGB", (1280, 720), "white")
draw = ImageDraw.Draw(image)
draw.rectangle([900, 40, 1100, 100], fill="blue")
draw.text((970, 62), "Submit", fill="white")
image = image.resize((640, 360))
image_tensor = ov.Tensor(np.array(image)[None])

for device in ["NPU"]:
    try:
        start = time.time()
        pipe = ov_genai.VLMPipeline(MODEL_DIR, device, MAX_PROMPT_LEN=1024) if device == "NPU" else ov_genai.VLMPipeline(MODEL_DIR, device)
        load_s = time.time() - start

        config = ov_genai.GenerationConfig()
        config.max_new_tokens = 32

        start = time.time()
        output = pipe.generate(PROMPT, image=image_tensor, generation_config=config)
        gen_s = time.time() - start

        print(f"{device}: OK  load {load_s:.1f}s  generate {gen_s:.2f}s  -> {str(output)[:60]!r}")
    except Exception as e:
        print(f"{device}: FAILED  {type(e).__name__}: {str(e)[:200]}")
