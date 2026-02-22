import os, shutil
import torch
from datasets import load_dataset, Dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, TrainingArguments, Trainer, DataCollatorForLanguageModeling
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from llmcompressor.modifiers.quantization import QuantizationModifier
from llmcompressor import oneshot

# 상수 설정
MODEL_ID = "/home/xumeink/quant/exaone-4.0-1.2B"
SAVE_DIR = "model"
DATASET_ID = "LGAI-EXAONE/MANTA-1M"

# 데이터 관련 상수 
DATASET_SPLIT = "train"
MIN_CHARS = 100
N_MANTA = 256
N_WIKI = 256
MAX_SEQUENCE_LENGTH = 512
NUM_CALIBRATION_SAMPLES = 512

# 1. 모델 및 토크나이저 로드
print(f"[INFO] 모델 로드 -> {MODEL_ID}")
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    torch_dtype=torch.bfloat16,
    device_map="auto",
    trust_remote_code=True
)

# 2. 데이터셋 준비
print("[INFO] 데이터셋 로드 및 전처리 시작")
rows = []

# MANTA-1M 수집
manta_stream = load_dataset(DATASET_ID, split=DATASET_SPLIT, streaming=True)
manta_added = 0
for ex in manta_stream:
    try:
        text = tokenizer.apply_chat_template(ex["conversations"], add_generation_prompt=True, tokenize=False)
    except: continue
    if text and len(text) >= MIN_CHARS:
        rows.append({"text": text})
        manta_added += 1
        if manta_added >= N_MANTA: break

# WikiText-2 수집
wiki = load_dataset("wikitext", "wikitext-2-v1", split="train")
wiki_added = 0
for ex in wiki:
    text = ex.get("text", "")
    if text and len(text) >= MIN_CHARS:
        rows.append({"text": text})
        wiki_added += 1
        if wiki_added >= N_WIKI: break

ds = Dataset.from_list(rows).shuffle(seed=42)
tokenized_ds = ds.map(lambda x: tokenizer(x["text"], truncation=True, max_length=MAX_SEQUENCE_LENGTH), batched=True, remove_columns=["text"])

# 3. 1단계: Layer-wise 양자화 (W8A8 추천)
print(f"[INFO] 1단계: 레이어별 양자화 적용")

DYNAMIC_IGNORE = [
    "re:.*embed_tokens.*", 
    "re:.*lm_head.*",
    "re:model.layers.0*",
    "re:model.layers.29*" 
]

recipe = QuantizationModifier(
    targets="Linear",
    scheme="W8A8", 
    ignore=DYNAMIC_IGNORE
)

oneshot(
    model=model,
    dataset=ds, 
    recipe=recipe,
    max_seq_length=MAX_SEQUENCE_LENGTH,
    num_calibration_samples=NUM_CALIBRATION_SAMPLES,
)

# 4. 2단계: LoRA Recovery 
print(f"[INFO] 2단계: LoRA 설정")
LORA_CONFIG = LoraConfig(
    r=16, lora_alpha=32,
    target_modules=["gate_proj", "up_proj", "down_proj"],
    lora_dropout=0.05, bias="none", task_type="CAUSAL_LM"
)

model = prepare_model_for_kbit_training(model)
model = get_peft_model(model, LORA_CONFIG)

trainer = Trainer(
    model=model,
    args=TrainingArguments(
        output_dir="./lora_checkpoints",
        per_device_train_batch_size=4,
        gradient_accumulation_steps=4,
        max_steps=50, 
        learning_rate=1e-4, 
        bf16=True,
        logging_steps=10,
        report_to="none"
    ),
    train_dataset=tokenized_ds,
    data_collator=DataCollatorForLanguageModeling(tokenizer, mlm=False),
)
trainer.train()

# 5. 병합 및 저장
print("[INFO] LoRA 가중치 병합 및 최종 저장")
model = model.merge_and_unload()

model.save_pretrained(SAVE_DIR, save_compressed=True)
tokenizer.save_pretrained(SAVE_DIR)

shutil.make_archive("submit", "zip", root_dir=".", base_dir=SAVE_DIR)
print("[DONE] submit.zip 생성이 완료되었습니다.")
