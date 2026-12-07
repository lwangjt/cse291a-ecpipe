import time
import openvino_genai as ov_genai

MODEL_DIR = "models/qwen25_3b_int4"
PROMPT = "What is the capital of France?"

for device in ["CPU", "GPU", "NPU"]:
    try:
        # loading includes compiling the model for this device
        start = time.time()
        pipe = ov_genai.LLMPipeline(MODEL_DIR, device)
        load_s = time.time() - start

        config = ov_genai.GenerationConfig()
        config.max_new_tokens = 32

        start = time.time()
        output = pipe.generate(PROMPT, config)
        gen_s = time.time() - start

        print(f"{device}: OK  load {load_s:.1f}s  generate {gen_s:.2f}s  -> {str(output)[:60]!r}")
    except Exception as e:
        print(f"{device}: FAILED  {type(e).__name__}: {str(e)[:200]}")
