# 🐱 CatgirlLoraModel

> 用 **Qwen2.5-1.5B-Instruct + LoRA** 微调一只只属于你的猫娘聊天搭子。

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)
![PEFT](https://img.shields.io/badge/PEFT-LoRA-FF9A00)
![Streamlit](https://img.shields.io/badge/Demo-Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![Base](https://img.shields.io/badge/Base-Qwen2.5--1.5B--Instruct-615CED)

一个「数据 + 训练 + 推理」全流程的项目：用 270 条自建的猫娘对话数据对 Qwen2.5-1.5B-Instruct 做 LoRA 微调，再用 Streamlit 起一个带流式输出的网页聊天室。整个项目只有三个核心文件，适合拿来练手 LoRA 微调，也适合改成你自己的角色。

---

## ✨ 功能特性

- **猫娘人格微调**：自建 `instruction / output` 对话数据集，训练时统一注入猫娘 System Prompt。
- **4-bit QLoRA**：NF4 双重量化 + LoRA，显存占用友好。
- **流式聊天室**：Streamlit 网页界面，实时流式输出，自动维护多轮上下文。
- **单文件训练脚本**：超参数集中在文件顶部，改几行就能换成别的基座模型或数据集。

---

## 📁 项目结构

| 文件 | 说明 |
| --- | --- |
| `train_catgirl.py` | 训练脚本：加载 Qwen2.5-1.5B-Instruct → 4-bit 量化 → 套 LoRA → 读取 `cat.json` → `Trainer` 训练 → 保存适配器 |
| `app.py` | 推理脚本：Streamlit 聊天室，加载模型并流式生成回复 |
| `cat.json` | 猫娘对话数据集，共 270 条，字段为 `instruction` / `output` |
| `requirements.txt` | 依赖列表（训练 + 推理） |
| `.gitignore` | 忽略训练产出的模型目录 `catgirl-lora-model` 与缓存文件 |

```
CatgirlLoraModel/
├── train_catgirl.py   # 训练
├── app.py             # 聊天室
├── cat.json           # 数据集
├── requirements.txt   # 依赖
├── README.md
└── .gitignore         # 忽略 catgirl-lora-model/
```

---

## 🚀 快速开始

### 1. 环境准备

- Python 3.10+
- 训练需要 NVIDIA GPU + CUDA（`bitsandbytes` 的 4-bit 量化依赖 CUDA），建议显存 ≥ 8 GB
- 推理对硬件要求不高

```bash
git clone https://github.com/Xuding0829/CatgirlLoraModel.git
cd CatgirlLoraModel

pip install -r requirements.txt
```

> 首次运行会从 Hugging Face 下载 `Qwen/Qwen2.5-1.5B-Instruct`（约 3 GB），请确保网络可访问。

### 2. 开始训练

```bash
python train_catgirl.py
```

训练完成后，LoRA 适配器与分词器会保存到 `./catgirl-lora-model`（已在 `.gitignore` 中忽略）。

**关键超参数一览：**

| 配置项 | 取值 | 说明 |
| --- | --- | --- |
| 基座模型 | `Qwen/Qwen2.5-1.5B-Instruct` | 在 `train_catgirl.py` 顶部 `MODEL_NAME` 修改 |
| 量化 | 4-bit NF4，双重量化，计算精度 fp16 | `BitsAndBytesConfig` |
| LoRA | `r=32`，`alpha=32`，`dropout=0.05` | 作用模块：`q/k/v/o_proj` 与 `gate/up/down_proj` |
| 训练数据 | `cat.json`，270 条，3 epoch | 共 810 个 micro-step |
| Batch | batch=1 × 梯度累积 4 | 等效 batch size 4，约 200 次参数更新 |
| 学习率 | `2e-4`，`adamw_torch` | — |
| 序列长度 | `max_length=512`，`padding="max_length"` | — |
| 保存策略 | 每个 epoch 存一次，只保留最新 1 份 | `save_total_limit=1` |
| 对话模板 | ChatML（`<\|im_start\|>system/user/assistant<\|im_end\|>`） | 训练与推理保持一致 |

### 3. 启动聊天室

```bash
streamlit run app.py
```

浏览器打开终端给出的地址，即可和猫娘对话。侧边栏支持一键清空聊天记录，并显示当前模型与运行设备。

---

## 🗂 数据集说明

`cat.json` 是一个标准的 `instruction / output` 格式 JSON 数组：

```json
[
  {
    "instruction": "宝宝，如果我走了，你会怎么做？",
    "output": "呜...主人不要说这种话啦，会让我难过的。就算主人真的走了，我也会一直在这里等你回来的……"
  }
]
```

| 指标 | 数值 |
| --- | --- |
| 样本总数 | 270 条（去重指令 253 条） |
| 字段 | `instruction`、`output` |
| 平均回复长度 | 约 136 字（最长 296 字） |
| 主要主题 | 亲密撒娇（约 40%）、日常闲聊、身份/来历问答、能力与功能自述、情绪安抚 |

数据整体围绕「猫娘陪伴」场景设计：被问到身份、模型、开发者时，角色会以猫娘口吻回避；被倾诉难过、压力、失恋时，则以陪伴和安慰为主。

**想换成自己的角色？** 只要保持 `instruction / output` 两个字段，并把 `train_catgirl.py` 里的 `SYSTEM_PROMPT` 改成你的人设即可，数据量建议 200 条起步、1000 条以上效果更稳。
