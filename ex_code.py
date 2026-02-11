from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from llmcompressor import oneshot
from llmcompressor.modifiers.quantization import GPTQModifier

import os
import torch

os.environ["TOKENIZERS_PARALLELISM"] = "false"

MODEL_ID = "LGAI-EXAONE/EXAONE-4.0-1.2B"
model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.bfloat16)
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)

DATASET_ID = "LGAI-EXAONE/MANTA-1M"
DATASET_SPLIT = "train"

# Select number of samples. 256 samples is a good place to start.
# Increasing the number of samples can improve accuracy.
NUM_CALIBRATION_SAMPLES = 256
MAX_SEQUENCE_LENGTH = 512

# Load dataset and preprocess.
ds = load_dataset (DATASET_ID, split=f"{DATASET_SPLIT} [: {NUM_CALIBRATION_SAMPLES}")
def preprocess (example):
    return {"text": tokenizer.apply_chat_template(
        example ["conversations"],
        add_generation_prompt=True,
        tokenize=False)}
ds = ds. map(preprocess)

# Configure the quantization algorithm to run.
recipe = [ GPTQModifier(ignore=["embed_tokens", "Im_head"], scheme="W4A16", targets=["Linear"]) ]

# Apply algorithms.
oneshot(
    model=model,
    dataset=ds,
    recipe=recipe,
    max_seq_length=MAX_SEQUENCE_LENGTH,
    num_calibration_samples=NUM_CALIBRATION_SAMPLES,
)

# Confirm generations of the quantized model look sane.
print("\n\n")
print("========== SAMPLE GENERATION ============")
message = [{"role": "user", "content": "Who are you?"}]
input_ids = tokenizer.apply_chat_template(message, add_generation_prompt=True, enable_thinking=False, return_tensors="pt").to(model.device)
output = model. generate( input_ids, max_new_tokens=100, do_sample=False)
print(tokenizer.decode(output[0]))
print("==========================\n\n")

# Save to disk compressed.
SAVE_DIR = MODEL_ID. rstrip("/").split("/")[-1] + "-GPTO"
model. save_pretrained (SAVE_DIR, save_compressed=True)
tokenizer.save_pretrained