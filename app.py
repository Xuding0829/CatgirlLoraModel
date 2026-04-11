import streamlit as st
from transformers import AutoTokenizer, AutoModelForCausalLM, TextIteratorStreamer
from peft import PeftModel
import torch
import threading
import os

# --- 配置区域 ---
MODEL_PATH = "./catgirl-lora-model"  # 训练好的模型路径

# --- 网页初始化 ---
st.set_page_config(
    page_title="专属猫娘聊天室",
    page_icon="🐱",
    layout="centered"
)

# --- 模型加载函数 ---
@st.cache_resource
def load_model():
    """加载模型和分词器"""
    st.write("🚀 正在加载模型，请稍候...")

    # 加载分词器
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, local_files_only=True)

    # 加载基础模型
    base_model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH,
        device_map="auto",
        trust_remote_code=True
    )

    # 包装LoRA模型
    model = PeftModel.from_pretrained(
        base_model,
        MODEL_PATH,
        device_map="auto"
    )

    model.eval()
    st.write("✅ 模型加载成功！开始和猫娘聊天吧~")
    return model, tokenizer

# --- 主程序 ---
def main():
    st.title("🐱 专属猫娘聊天室")
    st.markdown("与你的专属AI猫娘进行实时对话")

    # 加载模型
    model, tokenizer = load_model()

    # 初始化聊天历史
    if "messages" not in st.session_state:
        st.session_state.messages = []

    # 显示聊天记录
    chat_container = st.container()
    with chat_container:
        for message in st.session_state.messages:
            avatar = "🐱" if message["role"] == "assistant" else "👤"
            with st.chat_message(message["role"], avatar=avatar):
                st.markdown(message["content"])

    # 聊天输入框
    if prompt := st.chat_input("对猫娘说点什么吧..."):
        # 显示用户输入
        with st.chat_message("user", avatar="👤"):
            st.markdown(prompt)
        st.session_state.messages.append({"role": "user", "content": prompt})

        # 显示AI回复占位符
        with st.chat_message("assistant", avatar="🐱"):
            message_placeholder = st.empty()
            full_response = ""

            # 构造对话历史
            try:
                text = tokenizer.apply_chat_template(
                    st.session_state.messages,
                    tokenize=False,
                    add_generation_prompt=True,
                    temperature=0.7,
                    top_p=0.8
                )
            except:
                # 备用方案
                text = "User: " + prompt + "\nFinal:"

            inputs = tokenizer(text, return_tensors="pt").to(model.device)

            # 流式生成
            streamer = TextIteratorStreamer(
                tokenizer, 
                skip_prompt=True, 
                skip_special_tokens=True
            )

            generation_kwargs = {
                "input_ids": inputs["input_ids"],
                "max_new_tokens": 512,
                "temperature": 0.7,
                "do_sample": True,
                "streamer": streamer
            }

            thread = threading.Thread(target=model.generate, kwargs=generation_kwargs)
            thread.start()

            # 实时显示生成的文本
            for new_text in streamer:
                full_response += new_text
                message_placeholder.markdown(full_response + "▌")
            
            thread.join()
            
            # 移除光标并保存最终结果
            message_placeholder.markdown(full_response)
        
        st.session_state.messages.append({"role": "assistant", "content": full_response})
        
        # 限制聊天记录数量
        if len(st.session_state.messages) > 12:
            st.session_state.messages = st.session_state.messages[-12:]
    
    # 侧边栏操作
    with st.sidebar:
        st.header("⚙️ 控制台")
        if st.button("🧹 清空聊天记录"):
            st.session_state.messages = []
            st.rerun()
        
        st.markdown("---")
        st.write("当前模型: Qwen2.5-1.5B (LoRA微调)")
        st.write(f"设备: {next(model.parameters()).device}")

if __name__ == "__main__":
    main()