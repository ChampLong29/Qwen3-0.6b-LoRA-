# Qwen3-0.6B LoRA微调实验

基于LoRA方法对Qwen3-0.6B模型进行指令微调的实验项目。

## 项目简介

本项目使用PEFT库中的LoRA技术对Qwen3-0.6B大语言模型进行中文指令微调，验证LoRA方法在中文指令数据集上的效果。

## 环境要求

- Python 3.12+
- NVIDIA GPU (建议16GB+显存)
- CUDA 12.1+

## 安装依赖

```bash
python -m venv venv
source venv/bin/activate  # Linux/Mac
# 或 venv\Scripts\activate  # Windows

pip install --upgrade pip
pip install peft transformers datasets accelerate bitsandbytes swanlab
```

## 项目结构

```
.
├── train_baseline.py        # Baseline训练脚本
├── train_epoch2.py         # 继续训练脚本(基于checkpoint)
├── train_temperature.py     # Temperature参数实验
├── train_epochs.py          # 训练轮数实验
├── test_inference.py        # 问答推理测试
├── test_memory.py           # 显存测试
├── README.md                # 本文件
├── 实验文档.md              # 详细实验报告
└── output/                 # 模型输出目录
    └── baseline/
        └── checkpoint-50/  # 训练checkpoint
```

## 数据集

使用alpaca-chinese-dataset数据集：
- 来源: https://github.com/carbonz0/alpaca-chinese-dataset
- 总数据量: 20,465条中文指令数据

## 模型

- 基础模型: Qwen/Qwen3-0.6B
- 下载: 从ModelScope镜像下载
- 缓存位置: ./modelscope/

## 训练

### 1. Baseline训练 (1 epoch)

```bash
source venv/bin/activate
python train_baseline.py
```

### 2. 基于checkpoint继续训练

```bash
python train_epoch2.py
```

### 3. 问答测试

```bash
python test_inference.py
```

## 实验配置

### LoRA配置
- r: 8
- lora_alpha: 16
- lora_dropout: 0.05
- target_modules: q_proj, k_proj, v_proj, o_proj

### 训练配置
- num_train_epochs: 1
- per_device_train_batch_size: 8
- learning_rate: 2e-4
- max_length: 512
- bf16: True

## 监控

使用SwanLab进行训练监控：

```bash
# 设置API Key环境变量
export SWANLAB_API_KEY="your-api-key"

# 登录SwanLab（如需要）
swanlab login
```

## 实验结果

详见 [实验文档.md](./实验文档.md)

## 注意事项

1. 首次运行会自动下载模型和数据
2. 确保网络畅通以便下载模型
3. 建议使用GPU进行训练
4. 如遇API问题，检查swanlab配置

## License

MIT License
