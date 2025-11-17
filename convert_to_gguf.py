from transformers import AutoModelForCausalLM, AutoTokenizer
import os

model_name = "Qwen/Qwen2.5-0.5B-Instruct"
model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype="auto")
tokenizer = AutoTokenizer.from_pretrained(model_name)

# Save locally
model.save_pretrained("./ngumpatgpt-hf")
tokenizer.save_pretrained("./ngumpatgpt-hf")

# Convert to GGUF
os.system("python ../llama.cpp/convert_hf_to_gguf.py ./ngumpatgpt-hf --outfile Qwen2.5-0.5B-Instruct.gguf --outtype f16")