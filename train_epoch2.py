"""
Epoch2训练: 基于baseline权重继续训练1个epoch
"""

import json
import os
import torch
from datasets import Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling
)
from peft import PeftModel, LoraConfig
import swanlab
from swanlab.integration.transformers import SwanLabCallback

MODEL_NAME = "/mnt/d/project/lora/modelscope/Qwen/Qwen3-0___6B"
DATA_DIR = "alpaca-chinese-dataset"
BASELINE_CHECKPOINT = "./output/baseline/checkpoint-50"
OUTPUT_DIR = "./output/epoch2"

def format_prompt(example):
    instruction = example["instruction"]
    input_text = example["input"]
    output = example["output"]
    if input_text:
        prompt = f"<|im_start|>user\n{instruction}\n{input_text}<|im_end|>\n<|im_start|>assistant\n{output}<|im_end|>\n"
    else:
        prompt = f"<|im_start|>user\n{instruction}<|im_end|>\n<|im_start|>assistant\n{output}<|im_end|>\n"
    return {"text": prompt}

def load_data():
    data_files = [
        os.path.join(DATA_DIR, "zh-data-part-00.json"),
        os.path.join(DATA_DIR, "zh-data-part-01.json")
    ]
    all_data = []
    for f in data_files:
        if os.path.exists(f):
            with open(f, "r", encoding="utf-8") as file:
                all_data.extend(json.load(file))
    print(f"    总数据量: {len(all_data)}")
    formatted_data = [format_prompt(d) for d in all_data]
    return Dataset.from_list(formatted_data)

def tokenize_function(examples, tokenizer, max_length=512):
    result = tokenizer(
        examples["text"],
        truncation=True,
        max_length=max_length,
        padding="max_length"
    )
    result["labels"] = result["input_ids"].copy()
    return result

def main():
    print("="*60)
    print("Epoch2训练: 基于baseline继续训练1个epoch")
    print("="*60)

    print("\n[1/5] 加载tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME,
        trust_remote_code=True,
        use_fast=False
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print("[2/5] 加载数据集...")
    dataset = load_data()

    print("[3/5] Tokenize数据集...")
    dataset = dataset.map(
        lambda x: tokenize_function(x, tokenizer),
        batched=False,
        remove_columns=["text"]
    )

    split_dataset = dataset.train_test_split(test_size=0.1, shuffle=True, seed=42)
    train_dataset = split_dataset["train"]
    eval_dataset = split_dataset["test"]
    print(f"    训练集: {len(train_dataset)}, 验证集: {len(eval_dataset)}")

    print("[4/5] 加载baseline模型...")
    # 加载原始模型
    base_model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        device_map="auto",
        torch_dtype=torch.bfloat16,
        trust_remote_code=True
    )
    # 加载LoRA权重
    model = PeftModel.from_pretrained(
        base_model,
        BASELINE_CHECKPOINT,
        device_map="auto",
        is_trainable=True
    )
    model.print_trainable_parameters()

    swanlab.login(os.environ.get("SWANLAB_API_KEY"))
    swanlab_callback = SwanLabCallback(
        project="lora-experiment",
        experiment_name="epoch2-continuation",
        config={
            "model": MODEL_NAME,
            "baseline_checkpoint": BASELINE_CHECKPOINT,
            "num_epochs": 1,
            "batch_size": 8,
            "learning_rate": 2e-4,
            "lora_r": 8,
            "lora_alpha": 16,
            "max_length": 512,
            "train_size": len(train_dataset),
            "eval_size": len(eval_dataset)
        }
    )

    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        num_train_epochs=1,
        per_device_train_batch_size=8,
        gradient_accumulation_steps=4,
        learning_rate=2e-4,
        warmup_steps=10,
        logging_steps=10,
        eval_steps=50,
        save_steps=50,
        save_total_limit=3,
        eval_strategy="steps",
        save_strategy="steps",
        bf16=True,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        report_to="none"
    )

    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=False
    )

    print("[5/5] 开始训练...")
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=data_collator,
        callbacks=[swanlab_callback]
    )
    trainer.train()

    model.save_pretrained(os.path.join(OUTPUT_DIR, "final_model"))
    tokenizer.save_pretrained(os.path.join(OUTPUT_DIR, "final_model"))
    print(f"\n模型已保存到: {OUTPUT_DIR}/final_model")

    print("训练完成!")

if __name__ == "__main__":
    main()
