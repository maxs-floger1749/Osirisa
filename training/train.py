import json
import os
from pathlib import Path

import torch
from torch.utils.data import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments
from peft import LoraConfig, get_peft_model

MODEL_ID = os.getenv("OSIRIS_BASE_MODEL", "Qwen/Qwen2.5-0.5B-Instruct")
MAX_STEPS = int(os.getenv("OSIRIS_MAX_STEPS", "100"))
DATA_PATH = Path("training/train.jsonl")
OUT = Path("output/adapter")

class JsonlDataset(Dataset):
    def __init__(self, tokenizer, rows, max_length=1024):
        self.items = []
        for row in rows:
            instruction = row.get("instruction") or row.get("prompt") or ""
            extra = row.get("input", "")
            answer = row.get("output") or row.get("response") or ""
            prompt = f"<|im_start|>user\n{instruction}\n{extra}<|im_end|>\n<|im_start|>assistant\n"
            full = prompt + answer + "<|im_end|>"
            encoded = tokenizer(full, truncation=True, max_length=max_length)
            prompt_ids = tokenizer(prompt, truncation=True, max_length=max_length)["input_ids"]
            labels = encoded["input_ids"].copy()
            labels[:len(prompt_ids)] = [-100] * min(len(prompt_ids), len(labels))
            encoded["labels"] = labels
            self.items.append({k: torch.tensor(v) for k, v in encoded.items()})

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        return self.items[idx]

def collate(batch, pad_id):
    keys = batch[0].keys()
    result = {}
    for key in keys:
        values = [item[key] for item in batch]
        padding = -100 if key == "labels" else (pad_id if key in ("input_ids",) else 0)
        result[key] = torch.nn.utils.rnn.pad_sequence(values, batch_first=True, padding_value=padding)
    return result

def main():
    rows = [json.loads(x) for x in DATA_PATH.read_text(encoding="utf-8").splitlines() if x.strip()]
    if not rows:
        raise SystemExit("No training examples found.")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
    )
    model.config.use_cache = False
    model = get_peft_model(model, LoraConfig(
        r=8, lora_alpha=16, lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        task_type="CAUSAL_LM",
    ))
    model.print_trainable_parameters()
    dataset = JsonlDataset(tokenizer, rows)
    args = TrainingArguments(
        output_dir="output/checkpoints",
        max_steps=MAX_STEPS,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=4,
        learning_rate=2e-4,
        logging_steps=5,
        save_strategy="no",
        report_to="none",
        fp16=torch.cuda.is_available(),
        dataloader_pin_memory=torch.cuda.is_available(),
        remove_unused_columns=False,
    )
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=dataset,
        data_collator=lambda batch: collate(batch, tokenizer.pad_token_id),
    )
    result = trainer.train()
    OUT.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(OUT)
    tokenizer.save_pretrained(OUT)
    Path("output").mkdir(exist_ok=True)
    Path("output/training-report.json").write_text(json.dumps({
        "base_model": MODEL_ID,
        "examples": len(rows),
        "max_steps": MAX_STEPS,
        "global_step": result.global_step,
        "train_loss": result.training_loss,
        "device": "cuda" if torch.cuda.is_available() else "cpu",
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Adapter saved to output/adapter")

if __name__ == "__main__":
    main()
