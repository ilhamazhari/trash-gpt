from unsloth import FastLanguageModel
from trl import SFTTrainer
from transformers import TrainingArguments
from datasets import load_dataset
import torch
import multiprocessing

multiprocessing.freeze_support()

def main():
    print(f"PyTorch CUDA: {torch.cuda.is_available()} | GPU: {torch.cuda.get_device_name(0)}")

    # 1. MODEL (4bit + double quant untuk hemat VRAM)
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name="unsloth/Llama-3.2-3B-Instruct",  # Atau llama-3.1-3b
        max_seq_length=1024,  # Turunin dari 2048 untuk 6GB VRAM
        dtype=None,
        load_in_4bit=True,
    )

    # 2. LoRA (r=32 untuk hemat)
    model = FastLanguageModel.get_peft_model(
        model,
        r=32,  # Lebih kecil dari 64
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_alpha=16,
        lora_dropout=0,
        bias="none",
        use_gradient_checkpointing="unsloth",  # Hemat 30% VRAM
        random_state=3407,
    )

    # 3. DATASET
    dataset = load_dataset("json", data_files="ngumpat_dataset.json", split="train")

    # 4. FORMAT (Chat template)
    def format_alpaca(example):
        instruction = example["instruction"]
        input_text = example["input"]
        output = example["output"]
        messages = [{"role": "user", "content": f"{instruction}\n\n{input_text}"} if input_text else {"role": "user", "content": instruction}]
        messages.append({"role": "assistant", "content": output})
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
        return {"text": text}

    dataset = dataset.map(format_alpaca, remove_columns=dataset.column_names)

    # 5. ARGS (RTX 3050 optimized)
    training_args = TrainingArguments(
        output_dir="./TrashGPT",
        num_train_epochs=3,
        per_device_train_batch_size=1,  # Aman untuk 6GB
        gradient_accumulation_steps=8,  # Effective batch 8
        learning_rate=2e-4,
        fp16=False,
        bf16=True,
        logging_steps=10,
        save_steps=200,
        warmup_steps=50,
        optim="adamw_8bit",
        weight_decay=0.01,
        lr_scheduler_type="linear",
        seed=3407,
        report_to="none",
        dataloader_num_workers=0,  # Windows safe
        gradient_checkpointing=True,  # Extra hemat
    )

    # 6. TRAINER
    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=dataset,
        dataset_text_field="text",
        max_seq_length=256,
        args=training_args,
        packing=False,
    )

    # 7. TRAIN
    trainer.train()

    # 8. SAVE
    model.save_pretrained("./TrashGPT-final")
    tokenizer.save_pretrained("./TrashGPT-final")
    print("Training selesai! Cek VRAM di Task Manager.")

if __name__ == "__main__":
    main()