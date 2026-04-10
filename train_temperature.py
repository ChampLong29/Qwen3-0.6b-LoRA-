"""
Temperature参数实验
测试temperature=0.5和0.8的生成效果
"""

import json
import os
import torch
import swanlab
from datasets import Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling
)
from peft import LoraConfig, get_peft_model, TaskType
from swanlab.integration.transformers import SwanLabCallback

MODEL_NAME = "/mnt/d/project/lora/modelscope/Qwen/Qwen3-0___6B"
DATA_DIR = "alpaca-chinese-dataset"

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

def main(temp):
    print(f"="*60)
    print(f"Temperature实验: temperature={temp}")
    print(f"="*60)

    OUTPUT_DIR = f"./output/temp_{temp}"
    exp_name = f"temperature-{temp}"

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

    print("[4/5] 加载模型...")
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        device_map="auto",
        torch_dtype=torch.bfloat16,
        trust_remote_code=True
    )

    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=8,
        lora_alpha=16,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    swanlab.login(os.environ.get("SWANLAB_API_KEY"))
    swanlab_callback = SwanLabCallback(
        project="lora-experiment",
        experiment_name=exp_name,
        config={
            "model": MODEL_NAME,
            "num_epochs": 1,
            "temperature": temp,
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
    import sys
    temp = float(sys.argv[1]) if len(sys.argv) > 1 else 0.5
    main(temp)
