# merge_lora.py
import os
os.system("""
python ../llama.cpp/convert_lora_to_gguf.py \
  ./ngumpatgpt-final \
  --base ngumpatgpt-hf \
  --outfile NgumpatGPT-0.1.gguf
""")