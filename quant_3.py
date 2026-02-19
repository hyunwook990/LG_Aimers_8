import os, shutil
import torch
from datasets import load_dataset, Dataset
from transformers import AutoTokenizer, AutoModelForCausalLM
from llmcompressor.modifiers.quantization import GPTQModifier
from llmcompressor import oneshot

# MODEL_ID = "LGAI-EXAONE/EXAONE-/.0-1.2B"/
MODEL_ID = "/home/xumeink/quant/exaone-4.0-1.2B"
DATASET_ID = "LGAI-EXAONE/MANTA-1M"
DATASET_SPLIT = "train"

METHOD = "gptq_w4a16_keep_ak_fp16"
SAVE_DIR = "model"

SCHEME = "W4A16"
IGNORE = [
    "re:.*embed_tokens.*",
    "re:.*lm_head.*",
    "re:.*q_proj.*",
    "re:.*k_proj.*",
    "re:.*v_proj.*",
    "re:.*model\.layers\.(2[0-9])\.mlp\.(gate_proj|up_proj).*", # last 10 layers (20~29) MLP gate/up는 FP16 유지
]
TARGETS = [
    "Linear"
]

MAX_SEQUENCE_LENGTH = 512
NUM_CALIBRATION_SAMPLES = 1024

##########
print(f"[INFO] 모델 로드 -> {MODEL_ID}")

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_ID,
    trust_remote_code=True,
    local_files_only=True,
)

model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    torch_dtype=torch.bfloat16,
    device_map="auto",
    trust_remote_code=True,
    local_files_only=True,
)

model.eval()
try:
    model.config.use_cache = False
except Exception:
    pass

device = next(model.parameters()).device
print("[INFO] 모델/토크나이저 로드 완료")

###########
print(f"[INFO] 캘리브레이션 데이터셋 로드 -> {DATASET_ID}")

# ds = load_dataset(
#    DATASET_ID,
#    split=f"{DATASET_SPLIT}[:{NUM_CALIBRATION_SAMPLES}]",
#)

# def preprocess(example):
    #return {
#        "text": tokenizer.apply_chat_template(
#            example["conversations"],
#            add_generation_prompt=True,
#            tokenize=False
#        )
#-    }

# ds = ds.map(preprocess)

# 1) streaming 로드
ds_stream = load_dataset(
    DATASET_ID, 
    split=DATASET_SPLIT, 
    streaming=True
)

# 2) 512개만 뽑아서 preprocess 적용
rows = []
for ex in ds_stream.take(NUM_CALIBRATION_SAMPLES):
    rows.append({
        "text": tokenizer.apply_chat_template(
            ex["conversations"],
            add_generation_prompt=True,
            tokenize=False
        )
    })

# 3) list -> Dataset 변환 (핵심)
ds = Dataset.from_list(rows)

print(ds, ds.column_names) 

print("[INFO] 데이터 전처리 완료")

###########
print(f"[INFO] GPTQ 시작 -> scheme={SCHEME}")

recipe = [
    GPTQModifier(
        scheme=SCHEME,
        targets="Linear",
        ignore=IGNORE,
        offload_hessians=True, # OOM 방지
    )
]

oneshot(
    model=model,
    dataset=ds,
    recipe=recipe,
    max_seq_length=MAX_SEQUENCE_LENGTH,
    num_calibration_samples=NUM_CALIBRATION_SAMPLES,
    output_dir=SAVE_DIR,
    save_compressed=True,
)

print("[INFO] GPTQ 완료")

###########
# print("[INFO] 저장 중...")

# if os.path.exists(SAVE_DIR):
#   shutil.rmtree(SAVE_DIR)
# os.makedirs(SAVE_DIR, exist_ok=True)

# model.save_pretrained(SAVE_DIR, save_compressed=True)
# tokenizer.save_pretrained(SAVE_DIR)

print("[INFO] 제출용 zip 생성 중...")

zip_name = "submit"
shutil.make_archive(
    zip_name,
    "zip", 
    root_dir=".", 
    base_dir="model"
)

print(f"[DONE] {zip_name}.zip 생성 완료")
