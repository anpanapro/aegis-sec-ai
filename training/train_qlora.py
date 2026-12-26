#!/usr/bin/env python3
"""Zero-waste QLoRA fine-tuning pipeline for Aegis Sec AI.

Default base model: huihui-ai/Huihui-Qwen3.5-9B-abliterated (4-bit NF4, fits 16GB T4).
Supports --dry-run on CPU to validate config & dataset before touching any GPU.
"""

import argparse
import json
from pathlib import Path
import yaml


def load_config(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def main():
    parser = argparse.ArgumentParser(description="Train Aegis Sec AI with QLoRA.")
    parser.add_argument("--config", type=Path, default=Path("config/training_config.yaml"))
    parser.add_argument("--base-model", type=str, default=None, help="Override base_model_id")
    parser.add_argument("--dry-run", action="store_true", help="Validate config & dataset on CPU without GPU")
    parser.add_argument("--push-to-hub", type=str, default=None, help="Optional HF repo ID to push LoRA adapter")
    args = parser.parse_args()

    cfg = load_config(args.config)
    model_id = args.base_model or cfg["model"]["base_model_id"]
    train_file = Path(cfg["dataset"]["train_file"])
    if not train_file.exists():
        raise FileNotFoundError(f"Training file missing: {train_file}")

    rows = [json.loads(line) for line in train_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    if args.dry_run:
        print(json.dumps({
            "status": "dry_run_ok",
            "base_model_id": model_id,
            "train_examples": len(rows),
            "lora_r": cfg["lora"]["r"],
            "load_in_4bit": cfg["model"]["load_in_4bit"],
            "output_dir": cfg["training"]["output_dir"],
        }, indent=2))
        return

    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from trl import SFTConfig, SFTTrainer

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for training. Use --dry-run on CPU or run on Kaggle/Colab GPU.")

    use_bf16 = torch.cuda.is_bf16_supported()
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=cfg["model"]["load_in_4bit"],
        bnb_4bit_quant_type=cfg["model"]["bnb_4bit_quant_type"],
        bnb_4bit_use_double_quant=cfg["model"]["bnb_4bit_use_double_quant"],
        bnb_4bit_compute_dtype=torch.bfloat16 if use_bf16 else torch.float16,
    )

    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
    )

    lora_cfg = LoraConfig(
        r=cfg["lora"]["r"],
        lora_alpha=cfg["lora"]["lora_alpha"],
        lora_dropout=cfg["lora"]["lora_dropout"],
        bias=cfg["lora"]["bias"],
        task_type=cfg["lora"]["task_type"],
        target_modules=cfg["lora"]["target_modules"],
    )

    def format_row(example):
        return {"text": tokenizer.apply_chat_template(example["messages"], tokenize=False, add_generation_prompt=False)}

    ds = Dataset.from_list(rows).map(format_row, remove_columns=["messages"])
    tcfg = cfg["training"]

    sft_args = SFTConfig(
        output_dir=tcfg["output_dir"],
        num_train_epochs=tcfg["num_train_epochs"],
        per_device_train_batch_size=tcfg["per_device_train_batch_size"],
        gradient_accumulation_steps=tcfg["gradient_accumulation_steps"],
        learning_rate=tcfg["learning_rate"],
        lr_scheduler_type=tcfg["lr_scheduler_type"],
        warmup_ratio=tcfg["warmup_ratio"],
        logging_steps=tcfg["logging_steps"],
        save_strategy=tcfg["save_strategy"],
        optim=tcfg["optim"],
        gradient_checkpointing=tcfg["gradient_checkpointing"],
        max_grad_norm=tcfg["max_grad_norm"],
        bf16=use_bf16,
        fp16=not use_bf16,
        max_seq_length=cfg["dataset"]["max_seq_length"],
        dataset_text_field="text",
        report_to=tcfg["report_to"],
    )

    trainer = SFTTrainer(
        model=model,
        args=sft_args,
        train_dataset=ds,
        peft_config=lora_cfg,
        processing_class=tokenizer,
    )
    trainer.train()
    trainer.save_model(tcfg["output_dir"])
    tokenizer.save_pretrained(tcfg["output_dir"])
    print(f"Training complete. LoRA adapter saved to {tcfg['output_dir']}")

    if args.push_to_hub:
        trainer.model.push_to_hub(args.push_to_hub)
        tokenizer.push_to_hub(args.push_to_hub)
        print(f"Pushed adapter to Hugging Face Hub: {args.push_to_hub}")


if __name__ == "__main__":
    main()
