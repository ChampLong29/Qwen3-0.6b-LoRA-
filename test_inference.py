"""
问答测试脚本 - 对比baseline checkpoint-50的效果
"""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

MODEL_PATH = "/mnt/d/project/lora/modelscope/Qwen/Qwen3-0___6B"
CHECKPOINT_PATH = "./output/baseline/checkpoint-50"

def load_model():
    """加载模型"""
    print("加载tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_PATH,
        trust_remote_code=True,
        use_fast=False
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print("加载基础模型...")
    base_model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH,
        device_map="auto",
        torch_dtype=torch.bfloat16,
        trust_remote_code=True
    )

    print("加载LoRA权重...")
    model = PeftModel.from_pretrained(
        base_model,
        CHECKPOINT_PATH,
        device_map="auto"
    )
    model.eval()

    return model, tokenizer

def generate_response(model, tokenizer, question, max_length=512):
    """生成回答"""
    prompt = f"<|im_start|>user\n{question}<|im_end|>\n<|im_start|>assistant\n"

    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_length=max_length,
            temperature=0.7,
            top_p=0.9,
            do_sample=True
        )

    response = tokenizer.decode(outputs[0], skip_special_tokens=True)
    # 提取assistant的回答
    if "<|im_start|>assistant\n" in response:
        response = response.split("<|im_start|>assistant\n")[-1]
    return response

def main():
    print("="*60)
    print("问答测试 - Baseline Checkpoint-50")
    print("="*60)

    model, tokenizer = load_model()

    # 测试问题
    questions = [
        "请介绍一下北京的历史",
        "什么是机器学习？",
        "写一首关于春天的诗",
        "解释一下什么是大语言模型",
        "如何学习编程？"
    ]

    print("\n" + "="*60)
    print("测试结果")
    print("="*60)

    for i, q in enumerate(questions, 1):
        print(f"\n【问题{i}】{q}")
        print("-"*40)
        response = generate_response(model, tokenizer, q)
        print(f"回答: {response}")
        print()

if __name__ == "__main__":
    main()
