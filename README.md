# 🐱 CatgirlLoraModel

> 用 **Qwen2.5-1.5B-Instruct + LoRA** 微调一只只属于你的猫娘聊天搭子。

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)
![PEFT](https://img.shields.io/badge/PEFT-LoRA-FF9A00)
![Streamlit](https://img.shields.io/badge/Demo-Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![Base](https://img.shields.io/badge/Base-Qwen2.5--1.5B--Instruct-615CED)

一个「数据 + 训练 + 推理」全流程跑通的小项目：用 270 条自建的猫娘对话数据对 Qwen2.5-1.5B-Instruct 做 LoRA 微调，再用 Streamlit 起一个带流式输出的网页聊天室。整个项目只有三个核心文件，适合拿来练手 LoRA 微调，也适合改成你自己的角色。

---

## ✨ 功能特性

- **猫娘人格微调**：自建 `instruction / output` 对话数据集，训练时统一注入猫娘 System Prompt。
- **4-bit QLoRA**：NF4 双重量化 + LoRA，显存占用友好，消费级显卡即可训练。
- **开箱即用的聊天室**：Streamlit 网页界面，实时流式输出，自动维护多轮上下文。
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
- **训练**需要 NVIDIA GPU + CUDA（`bitsandbytes` 的 4-bit 量化依赖 CUDA），建议显存 ≥ 8 GB
- 推理对硬件要求不高，但需按下方「已知问题」调整加载方式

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
| 序列长度 | `max_length=512`，`padding="max_length"` | 截断超长样本 |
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

---

## ⚠️ 已知问题与注意事项

以下是当前仓库代码里实际存在、需要留意的几点（仓库目前只有训练与演示代码，尚未修复）：

1. **训练设备需要改为 CUDA**：`train_catgirl.py` 里设备检测写的是 `mps / cpu`，但 4-bit 量化只支持 CUDA，直接运行会报错。请把这一行改为 `device = "cuda"`（脚本注释里也写的是量化配置，二者需要配套）。
2. **推理加载路径需要拆开**：训练产物目录 `./catgirl-lora-model` 里只保存了 LoRA 适配器（`adapter_config.json`、`adapter_model.safetensors`）和分词器，**没有基座模型权重**。`app.py` 里基座与适配器都从同一目录加载会失败。正确做法是基座填 `Qwen/Qwen2.5-1.5B-Instruct`、适配器填 `./catgirl-lora-model`，或在训练结束后调用 `merge_and_unload()` 导出合并后的完整模型。
3. **`apply_chat_template` 参数**：`app.py` 中给它传了 `temperature=0.7, top_p=0.8`，这不是该方法的参数，容易触发异常并落入 `User: ... \nFinal:` 的兜底分支；采样参数应当只放在 `generate()` 里。
4. **小数据集易过拟合**：270 条、3 个 epoch 的训练量很小，回复可能复读或偏离；想提升稳定性可以扩充数据、加入多轮对话样本，并适当降低学习率或 epoch 数。
5. **长回复会被截断**：训练与推理的序列上限是 512 token，超出部分会被截断。
6. **聊天上下文有限**：`app.py` 只保留最近 12 条消息，历史过长会被裁掉。

---

## 🧭 Roadmap

- [x] 补充 `requirements.txt`，方便一键安装依赖
- [ ] 修复 `train_catgirl.py` 的设备选择与 `app.py` 的基座/适配器加载路径
- [ ] 增加「合并 LoRA 权重并导出」脚本，简化推理部署
- [ ] 数据集扩充至多轮对话，并加入自动评测（人设一致性 / 回复长度）
- [ ] 支持切换更多基座模型（Qwen2.5 0.5B / 3B、Llama 等）
- [ ] 提供 Gradio 版本或在线体验地址

---

## 📄 声明

- 本项目仅供学习、实验与娱乐用途，猫娘角色为虚构设定，请勿用于需要事实准确性的场景。
- 数据集中的角色设定会回避「是否为 AI / 由谁开发」等问题，这是角色扮演效果的一部分，不代表事实陈述，请勿用于误导他人。
- 模型生成内容由 AI 产生，请自行甄别。
