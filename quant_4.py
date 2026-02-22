import os, shutil
import torch
from datasets import load_dataset, Dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, TrainingArguments, Trainer, DataCollatorForLanguageModeling
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from llmcompressor.modifiers.quantization import QuantizationModifier
from llmcompressor import oneshot

MODEL_ID = "/home/xumeink/quant/exaone-4.0-1.2B"
SAVE_DIR = "model"
DATASET_ID = "LGAI-EXAONE/MANTA-1M"

SCHEME = "FP8" 
IGNORE = [
    "re:.*embed_tokens.*", 
    "re:.*lm_head.*"
] 

# LoRA 설정
LORA_CONFIG = LoraConfig(
    r=16,
    lora_alpha=32,
    target_modules=["gate_proj", "up_proj", "down_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM"
)

MAX_SEQUENCE_LENGTH = 512
NUM_CALIBRATION_SAMPLES = 512 
LORA_EPOCHS = 1 

##########
print(f"[INFO] 모델 로드 -> {MODEL_ID}")
tokenizer = AutoTokenizer.from_pretrained(
    MODEL_ID, 
    trust_remote_code=True
)

model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    torch_dtype=torch.bfloat16,
    device_map="auto",
    trust_remote_code=True
)

###########
print("[INFO] 캘리브레이션 데이터셋 로드 및 혼합 (MANTA-1M + WikiText-2)")

rows = []

# 1) MANTA-1M (streaming)
manta_stream = load_dataset(
    DATASET_ID,
    split=DATASET_SPLIT,
    streaming=True
)

manta_added = 0
for ex in manta_stream:
    try:
        text = tokenizer.apply_chat_template(
            ex["conversations"],
            add_generation_prompt=True,
            tokenize=False
        )
    except Exception:
        continue

    if text and len(text) >= MIN_CHARS:
        rows.append({"text": text})
        manta_added += 1
        if manta_added >= N_MANTA:
            break

print(f"[INFO] MANTA-1M 수집: {manta_added}/{N_MANTA}")

# 2) WikiText-2 (일반 텍스트)
wiki = load_dataset("wikitext", "wikitext-2-v1", split="train")

wiki_added = 0
for ex in wiki:
    text = ex.get("text", "")
    if text and len(text) >= MIN_CHARS:
        rows.append({"text": text})
        wiki_added += 1
        if wiki_added >= N_WIKI:
            break

print(f"[INFO] WikiText-2 수집: {wiki_added}/{N_WIKI}")

# 3) Dataset 변환 + shuffle
ds = Dataset.from_list(rows)

ds = ds.shuffle(seed=42)

print(f"[INFO] 최종 캘리브레이션 샘플 수: {len(ds)} (목표 {NUM_CALIBRATION_SAMPLES})")
print(ds, ds.column_names)
print("[INFO] 데이터 전처리 완료")

def tokenize_function(examples):
    return tokenizer(
        examples["text"], 
        truncation=True, 
        max_length=MAX_SEQUENCE_LENGTH
    )

tokenized_ds = ds.map(
    tokenize_function, 
    batched=True, 
    remove_columns=["text"]
)
print("[INFO] 데이터 토크나이징 완료")

###########
print(f"[INFO] 1단계: FP8 One-shot 양자화 시작")

recipe = [
    QuantizationModifier(
        targets="Linear",
        scheme=SCHEME,
        ignore=IGNORE,
    )
]

oneshot(
    model=model,
    dataset=ds, 
    recipe=recipe,
    max_seq_length=MAX_SEQUENCE_LENGTH,
    num_calibration_samples=NUM_CALIBRATION_SAMPLES,
)
print("[INFO] FP8 양자화 완료")

###########
print(f"[INFO] 2단계: LoRA Recovery 학습 시작")

model = prepare_model_for_kbit_training(model)
model = get_peft_model(model, LORA_CONFIG)

training_args = TrainingArguments(
    output_dir="./lora_checkpoints",
    per_device_train_batch_size=4,
    gradient_accumulation_steps=4,
    warmup_steps=10,
    max_steps=100, 
    learning_rate=2e-4,
    bf16=True,
    logging_steps=10,
    save_strategy="no",
    report_to="none"
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_ds,
    data_collator=DataCollatorForLanguageModeling(tokenizer, mlm=False),
)

trainer.train()

print("[INFO] LoRA 가중치 병합 중...")
model = model.merge_and_unload()

###########
print(f"[INFO] 최종 모델 저장 -> {SAVE_DIR}")

model.save_pretrained(SAVE_DIR, save_compressed=True)
tokenizer.save_pretrained(SAVE_DIR)

# 제출용 Zip 생성
shutil.make_archive("submit", "zip", root_dir=".", base_dir=SAVE_DIR)
print("[DONE] 모든 공정 완료 및 zip 생성 완료")
