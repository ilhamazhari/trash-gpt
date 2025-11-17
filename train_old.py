# train.py
from transformers import (
    AutoTokenizer, AutoModelForCausalLM, TrainingArguments, Trainer,
    DataCollatorForLanguageModeling, BitsAndBytesConfig
)
from peft import LoraConfig, get_peft_model
from datasets import load_dataset
import torch

def main():
    # === MODEL & TOKENIZER ===
    model_name = "unsloth/Llama-3.2-3B-Instruct"

    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        use_auth_token=True,
        trust_remote_code=True
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    quantization_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",          # NormalFloat4 for better accuracy
        bnb_4bit_compute_dtype=torch.float16,  # Use float16 for compute (faster than bfloat16 on most GPUs)
        bnb_4bit_use_double_quant=True,     # Nested quantization for ~0.4 bits/param savings
        llm_int8_enable_fp32_cpu_offload=True  # ← KEY FIX: Allows CPU offload for overflow modules in 32-bit
    )

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float16,
        device_map="auto",
        quantization_config=quantization_config,
        use_auth_token=True,
        trust_remote_code=True
    )

    # === LoRA ===
    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        target_modules=["q_proj", "v_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM"
    )
    model = get_peft_model(model, lora_config)

    # === DATASET ===
    dataset = load_dataset("json", data_files="ngumpat_dataset.json", split="train")

    def format_chat(example):
        messages = example["messages"]
        text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=False
        )
        return {"text": text}

    dataset = dataset.map(format_chat, num_proc=1)  # Avoid nested multiprocessing

    def tokenize_function(examples):
        return tokenizer(
            examples["text"],
            truncation=True,
            max_length=512,
            padding=False
        )

    tokenized_dataset = dataset.map(tokenize_function, batched=True, num_proc=1)

    # === TRAINING ARGS ===
    training_args = TrainingArguments(
        output_dir="./TrashGPT",
        num_train_epochs=3,
        per_device_train_batch_size=4,
        gradient_accumulation_steps=4,
        learning_rate=2e-4,
        fp16=True,
        save_steps=500,
        logging_steps=100,
        warmup_steps=100,
        dataloader_num_workers=0,  # ← CRITICAL: Set to 0 on Windows
        report_to=[],
        disable_tqdm=False
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_dataset,
        data_collator=DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False),
    )

    trainer.train()
    trainer.save_model("./TrashGPT-final")
    print("Training complete! Model saved to ./TrashGPT-final")

# ============ WINDOWS MULTIPROCESSING FIX ============
if __name__ == '__main__':
    import multiprocessing
    multiprocessing.freeze_support()  # Optional, but safe
    main()