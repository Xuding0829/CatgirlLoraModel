import torch
from datasets import load_dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM, 
    AutoTokenizer, 
    TrainingArguments, 
    BitsAndBytesConfig,
    DataCollatorForLanguageModeling,
    Trainer
)
import os

# =================配置区域=================
MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"
DATA_PATH = "cat.json"
OUTPUT_DIR = "./catgirl-lora-model"
# =========================================

def main():
    # 1. 检测设备
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"🚀 正在使用设备: {device}")

    # 2. 配置量化
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16
    )

    # 3. 加载模型
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        quantization_config=bnb_config,
        device_map=device,
        trust_remote_code=True
    )
    
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    tokenizer.pad_token = tokenizer.eos_token

    # 4. 配置 LoRA
    peft_config = LoraConfig(
        lora_alpha=32,
        lora_dropout=0.05,
        r=32,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    )

    model = prepare_model_for_kbit_training(model)
    model = get_peft_model(model, peft_config)

    # 5. 数据预处理
    print(f"📚 正在加载数据集: {DATA_PATH}")
    if not os.path.exists(DATA_PATH):
        print(f"❌ 错误: 找不到文件 {DATA_PATH}")
        return

    dataset = load_dataset('json', data_files=DATA_PATH, split='train')
    
    SYSTEM_PROMPT = "你现在是一只可爱的猫娘，请用撒娇、可爱的语气回答主人的问题。"

    def formatting_prompts_func(examples):
        instructions = examples["instruction"]
        outputs      = examples["output"]
        texts = []
        
        for instruction, output in zip(instructions, outputs):
            # 构建 Qwen2.5 标准对话格式
            text = f"<\|im_start\|>system\n{SYSTEM_PROMPT}<\|im_end\|>\n<\|im_start\|>user\n{instruction}<\|im_end\|>\n<\|im_start\|>assistant\n{output}<\|im_end\|>"
            texts.append(text)
            
        # 直接在这里进行分词，返回 input_ids
        tokenized_inputs = tokenizer(
            texts,
            truncation=True,
            padding="max_length",
            max_length=512,
            return_tensors="pt"
        )
        return tokenized_inputs

    # 应用格式化并分词
    print("⚙️ 正在处理数据...")
    dataset = dataset.map(formatting_prompts_func, batched=True, remove_columns=dataset.column_names)
    dataset = dataset.shuffle() # 打乱数据

    # 6. 开始训练
    print("🔥 开始训练...")
    
    # 使用原生 Trainer，兼容性最好
    trainer = Trainer(
        model=model,
        args=TrainingArguments(
            output_dir=OUTPUT_DIR,
            per_device_train_batch_size=1,
            gradient_accumulation_steps=4,
            learning_rate=2e-4,
            num_train_epochs=3,
            logging_steps=1,
            optim="adamw_torch",
            save_strategy="epoch",
            save_total_limit=1,
            report_to="none", # 关闭 wandb 报告
        ),
        train_dataset=dataset,
        data_collator=DataCollatorForLanguageModeling(tokenizer, mlm=False),
    )

    trainer.train()

    # 7. 保存
    print("💾 保存模型...")
    model.save_pretrained(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    print(f"✅ 完成！模型保存在: {OUTPUT_DIR}")

if __name__ == "__main__":
    main()