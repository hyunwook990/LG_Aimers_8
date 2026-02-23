import os
import gc
import shutil
import zipfile
import random
import torch
import torch.nn as nn
from datasets import load_dataset, Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from llmcompressor import oneshot
from llmcompressor.modifiers.quantization import GPTQModifier
from huggingface_hub import hf_hub_download
from compressed_tensors.quantization import (
    QuantizationScheme,
    QuantizationArgs,
    QuantizationStrategy,
    QuantizationType,
)

MODEL_ID = "LGAI-EXAONE/EXAONE-4.0-1.2B"
MANTA_ID = "LGAI-EXAONE/MANTA-1M"
WIKI_ID  = "wikitext"  # wikitext-2-v1

OUT_DIR = "model"
SUBMIT_ZIP_NAME = "baseline_submit"
FINAL_ZIP_NAME  = "open"

NUM_CALIBRATION_SAMPLES = 192
MAX_SEQUENCE_LENGTH = 768

# GPTQ 하이퍼파라미터
DAMPENING_FRAC = 0.02
BLOCK_SIZE     = 128

def cleanup_memory():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    try:
        import ctypes
        libc = ctypes.CDLL("libc.so.6")
        libc.malloc_trim(0)
    except:
        pass

def detect_block_prefix(model):
    """
    모델 블록 리스트가 있는 prefix를 찾아서:
    - 예: "model.layers", "transformer.h", "layers", "blocks" 등
    """
    names = [n for n, _ in model.named_modules()]
    candidates = ["model.layers", "transformer.h", "gpt_neox.layers", "layers", "blocks"]

    for cand in candidates:
        if any(n.startswith(cand + ".0") for n in names):
            return cand

    # fallback
    last = getattr(model.config, "num_hidden_layers", None)
    if last is not None:
        last = last - 1
        for n in names:
            if n.endswith(".0"):
                pref = n[:-2]
                if any(x.startswith(pref + f".{last}") for x in names):
                    return pref
    return None

print(f"[Step 1] 모델 로드: {MODEL_ID}")
cleanup_memory()

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "right"

model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    device_map="auto",
    torch_dtype=torch.float16,
    trust_remote_code=True,
    offload_folder="offload"
)

print("[Step 1-1] 민감 레이어 보호 설정")
prefix = detect_block_prefix(model)
print(" -> detected block prefix:", prefix)

if prefix:
    last_idx = model.config.num_hidden_layers - 1
    print(f" -> first/last block: {prefix}.0, {prefix}.{last_idx}")
else:
    print(" -> prefix 탐지 실패: 첫/끝 블록 W8 분리는 스킵됩니다.")


print("[Step 2] 데이터 믹싱 (MANTA + WikiText)")
cleanup_memory()

half = NUM_CALIBRATION_SAMPLES // 2

ds_chat = load_dataset(MANTA_ID, split="train", streaming=True).shuffle(seed=42).take(half)
ds_wiki = load_dataset(WIKI_ID, "wikitext-2-v1", split="train", streaming=True).shuffle(seed=42).take(half)

def process_chat(example):
    if hasattr(tokenizer, "apply_chat_template"):
        return tokenizer.apply_chat_template(
            example["conversations"],
            add_generation_prompt=False,
            tokenize=False
        )
    return str(example)

def process_wiki(example):
    return example.get("text", "")

mixed_texts = []

print(" -> MANTA 처리 중...")
for x in ds_chat:
    t = process_chat(x)
    if isinstance(t, str) and len(t) > 100:
        mixed_texts.append(t)

print(" -> WikiText 처리 중...")
for x in ds_wiki:
    t = process_wiki(x)
    if isinstance(t, str) and len(t) > 100:
        mixed_texts.append(t)

random.shuffle(mixed_texts)
mixed_texts = mixed_texts[:NUM_CALIBRATION_SAMPLES]

calibration_dataset = Dataset.from_dict({"text": mixed_texts})
print(f" -> 최종 calibration_dataset: {len(calibration_dataset)}개")

print("[Step 3] GPTQ 양자화 시작")
cleanup_memory()

# 1️⃣ 모든 Linear 모듈 이름 수집
linear_names = [n for n, m in model.named_modules() if isinstance(m, nn.Linear)]

# 2️⃣ W8 대상 정의 (첫 블록 + 마지막 블록)
w8_targets = []

if prefix:
    last_idx = model.config.num_hidden_layers - 1
    for n in linear_names:
        if n == "lm_head":
            continue
        elif n.startswith(f"{prefix}.0."):
            w8_targets.append(n)
        elif n.startswith(f"{prefix}.{last_idx}."):
            w8_targets.append(n)

w8_targets = list(set(w8_targets))
w8_set = set(w8_targets)

# 3️⃣ 나머지 Linear는 W4
w4_targets = [n for n in linear_names if n not in w8_set and n != "lm_head"]


print("W8 layers:", len(w8_targets))
print("W4 layers:", len(w4_targets))

# 4️⃣ Mixed Precision Recipe
recipe = GPTQModifier(
    config_groups={
        "group_w8": QuantizationScheme(
            targets=w8_targets,
            weights=QuantizationArgs(
                num_bits=8,
                type=QuantizationType.INT,
                strategy=QuantizationStrategy.GROUP,
                group_size=BLOCK_SIZE,
                symmetric=True,
                dynamic=False,
            ),
        ),
        "group_w4": QuantizationScheme(
            targets=w4_targets,
            weights=QuantizationArgs(
                num_bits=4,
                type=QuantizationType.INT,
                strategy=QuantizationStrategy.GROUP,
                group_size=BLOCK_SIZE,
                symmetric=True,
                dynamic=False,
            ),
        ),
    },
    ignore=["lm_head"],
    actorder="weight",
    dampening_frac=DAMPENING_FRAC,
    block_size=BLOCK_SIZE,
)

oneshot(
    model=model,
    dataset=calibration_dataset,
    recipe=recipe,
    max_seq_length=MAX_SEQUENCE_LENGTH,
    num_calibration_samples=NUM_CALIBRATION_SAMPLES,
)
cleanup_memory()

print(f"[Step 4] 모델 저장: ./{OUT_DIR}")
if os.path.exists(OUT_DIR):
    shutil.rmtree(OUT_DIR)
os.makedirs(OUT_DIR, exist_ok=True)

model.save_pretrained(OUT_DIR, save_compressed=True)
tokenizer.save_pretrained(OUT_DIR)

if os.path.exists("offload"):
    shutil.rmtree("offload")

print("[Step 5] baseline_submit.zip 생성")
shutil.make_archive(SUBMIT_ZIP_NAME, "zip", root_dir=".", base_dir=OUT_DIR)

OPEN_DIR = "open"
if os.path.exists(OPEN_DIR):
    shutil.rmtree(OPEN_DIR)
os.makedirs(OPEN_DIR, exist_ok=True)

shutil.move(f"{SUBMIT_ZIP_NAME}.zip", os.path.join(OPEN_DIR, f"{SUBMIT_ZIP_NAME}.zip"))

print("[Step 6] base_model 파일 다운로드(필요 최소)")
BASE_MODEL_DIR = os.path.join(OPEN_DIR, "base_model")
os.makedirs(BASE_MODEL_DIR, exist_ok=True)

need_files = [
    "assets",
    ".gitattributes",
    "chat_template.jinja",
    "config.json",
    "generation_config.json",
    "LICENSE",
    "merges.txt",
    "model.safetensors",
    "README.md",
    "special_tokens_map.json",
    "tokenizer_config.json",
    "tokenizer.json",
    "vocab.json",
]

for f in need_files:
    try:

        hf_hub_download(repo_id=MODEL_ID, filename=f, local_dir=BASE_MODEL_DIR)
        print("  - ok:", f)
    except Exception as e:

        print("  - skip:", f)

print("[Step 7] open.zip 생성")
shutil.make_archive(FINAL_ZIP_NAME, "zip", root_dir=OPEN_DIR)

check_zip_path = "./open/baseline_submit.zip"
print(f"[검증] {check_zip_path} 내부 구조 확인")

if os.path.exists(check_zip_path):
    with zipfile.ZipFile(check_zip_path, "r") as z:
        file_list = z.namelist()
        first_file = file_list[0] if file_list else ""
        print(" -> 최상위 경로:", first_file)
        if first_file.startswith("model/") or "model/" in first_file:
            print("\n✅ [검증 성공] baseline_submit.zip 구조 OK")
        else:
            print("\n❌ [검증 실패] baseline_submit.zip 최상위에 model/ 폴더가 없습니다.")
else:
    print("\n❌ baseline_submit.zip이 생성되지 않았습니다.")

print("\n✅ 완료: open.zip 생성됨 -> ./open.zip")