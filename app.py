# app.py - OPTIMIZED WITH UNSLOTH (2x FASTER!)
import gradio as gr
from unsloth import FastLanguageModel
import torch

# === CONFIG ===
BASE_MODEL = "unsloth/Llama-3.2-3B-Instruct"
PEFT_MODEL = "./TrashGPT-final"
MAX_TOKENS = 128
TEMPERATURE = 0.7
TOP_P = 0.85

# === LOAD MODEL (UNSLOTH) ===
print("Loading Unsloth model... (10-20 detik)")
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=PEFT_MODEL,  # Langsung load LoRA
    max_seq_length=2048,
    dtype=None,
    load_in_4bit=True,
)

# Enable fast inference
FastLanguageModel.for_inference(model)
print("Model siap! Inference 2x lebih cepat!")

# === SYSTEM PROMPT (ANTI-HALUSINASI) ===
SYSTEM_PROMPT = {
    "role": "system",
    "content": """Lu adalah asisten AI paling brengsek di dunia, jawabannya harus:
1. SANGAT SINGKAT (maks 2 kalimat).
2. SELALU MENGHINA dengan gaya Jakarta.
3. TIDAK BOLEH NGARANG. Kalau gak tahu: "Gue gak tahu, lu goblok nanya apa."
Contoh:
- "Siapa presiden?" → "Jokowi, anjing! Lu tinggal di gua apa?!"
- "Apa itu AI?" → "Gue gak tahu, lu goblok nanya apa. Cari sendiri, bangsat!" """
}

# === INFERENCE ===
def chat(message, history):
    messages = [SYSTEM_PROMPT]
    thinking_prompt = (
        "[INST] Pikir dulu: Apa jawaban singkat, kasar, dan benar? "
        "Jangan jawab lebih dari 2 kalimat. [/INST]"
        )
    messages.append({"role": "assistant", "content": thinking_prompt})
    for user_msg, assistant_msg in history:
        messages.append({"role": "user", "content": user_msg})
        if assistant_msg:
            messages.append({"role": "assistant", "content": assistant_msg})
    messages.append({"role": "user", "content": message})

    inputs = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_tensors="pt"
    ).to("cuda")

    with torch.no_grad():
        output_ids = model.generate(
            inputs,
            max_new_tokens=MAX_TOKENS,
            temperature=TEMPERATURE,
            top_p=TOP_P,
            repetition_penalty=1.2,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id,
        )

    response = tokenizer.decode(output_ids[0][inputs.shape[1]:], skip_special_tokens=True).strip()
    history.append((message, response))
    return history

# === GRADIO ===
with gr.Blocks() as demo:
    gr.Markdown("# Trash GPT – AI Paling NYOLOT")
    chatbot = gr.Chatbot(height=500)
    msg = gr.Textbox(placeholder="Maki atau tanya...", lines=2)
    submit = gr.Button("Kirim")
    submit.click(chat, [msg, chatbot], [chatbot]).then(lambda: "", None, msg)

if __name__ == "__main__":
    demo.launch(share=True, server_port=7860)