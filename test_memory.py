"""测试显存占用"""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model, TaskType

MODEL_PATH = "/mnt/d/project/lora/modelscope/Qwen/Qwen3-0___6B"

print("加载tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(
    MODEL_PATH,
    trust_remote_code=True,
    use_fast=False
)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

print("加载模型...")
model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH,
    device_map="auto",
    torch_dtype=torch.bfloat16,
    trust_remote_code=True
)

# 统计显存
if torch.cuda.is_available():
    allocated = torch.cuda.memory_allocated() / 1024**3
    reserved = torch.cuda.memory_reserved() / 1024**3
    print(f"\n显存占用:")
    print(f"  allocated: {allocated:.2f} GB")
    print(f"  reserved: {reserved:.2f} GB")
else:
    print("\n没有可用GPU")

# 配置LoRA测试
print("\n配置LoRA...")
lora_config = LoraConfig(
    task_type=TaskType.CAUSAL_LM,
    r=8,
    lora_alpha=16,
    lora_dropout=0.05,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]
)
model = get_peft_model(model, lora_config)

if torch.cuda.is_available():
    allocated = torch.cuda.memory_allocated() / 1024**3
    reserved = torch.cuda.memory_reserved() / 1024**3
    print(f"\n配置LoRA后显存:")
    print(f"  allocated: {allocated:.2f} GB")
    print(f"  reserved: {reserved:.2f} GB")

model.print_trainable_parameters()

print("\n显存测试完成!")
