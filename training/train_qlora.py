#!/usr/bin/env python3
"""Zero-waste QLoRA fine-tuning pipeline for Aegis Sec AI.

Supports both text-only CausalLM and multimodal ConditionalGeneration models
such as huihui-ai/Huihui-Qwen3.5-9B-abliterated (4-bit NF4, fits 15/16GB T4).
Supports --dry-run on CPU to validate config & dataset before touching any GPU.
"""

import argparse
import gc
import inspect
import json
import math
import os
from pathlib import Path
import shutil
import yaml

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")


def load_config(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_language_target_modules(model, desired: list[str]) -> list[str] | str:
    """Target only text/language-model projection layers, skipping any vision tower."""
    matched_lang = set()
    matched_any = set()
    for name, _ in model.named_modules():
        leaf = name.split(".")[-1]
        if leaf not in desired:
            continue
        matched_any.add(leaf)
        low = name.lower()
        if "vision" in low or "visual" in low:
            continue
        if "language_model" in low:
            matched_lang.add(leaf)

    if matched_lang:
        # Use a regex so PEFT skips vision encoder modules with identical leaf names.
        leaves = "|".join(sorted(matched_lang))
        return rf".*language_model.*\.({leaves})$"
    if matched_any:
        return sorted(matched_any)
    raise RuntimeError(f"None of the target LoRA modules {desired} were found in model.")


def format_chat_text(tokenizer, messages: list[dict]) -> str:
    if hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=False,
        )
    parts = []
    for m in messages:
        parts.append(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>")
    return "\n".join(parts) + "\n"


def load_base_model(model_id: str, bnb_config, compute_dtype):
    from transformers import AutoConfig, AutoModelForCausalLM

    cfg = AutoConfig.from_pretrained(model_id, trust_remote_code=True)
    archs = cfg.architectures or []
    is_multimodal = (
        any("ConditionalGeneration" in a for a in archs)
        or getattr(cfg, "model_type", "") == "qwen3_5"
        or hasattr(cfg, "vision_config")
    )

    loader_cls = AutoModelForCausalLM
    if is_multimodal:
        try:
            from transformers import AutoModelForImageTextToText
            loader_cls = AutoModelForImageTextToText
        except ImportError:
            loader_cls = AutoModelForCausalLM

    print(f"Loading {model_id} with {loader_cls.__name__} (architectures={archs})")
    common_kwargs = {
        "quantization_config": bnb_config,
        # Pin to GPU 0 for single-model QLoRA to avoid bitsandbytes/Trainer device mismatch on 2xT4
        "device_map": {"": 0},
        "low_cpu_mem_usage": True,
        "trust_remote_code": True,
    }
    try:
        model = loader_cls.from_pretrained(model_id, dtype=compute_dtype, **common_kwargs)
    except TypeError:
        model = loader_cls.from_pretrained(model_id, torch_dtype=compute_dtype, **common_kwargs)
    return model


def build_sft_config(tcfg: dict, max_seq_length: int, use_bf16: bool, num_examples: int):
    from trl import SFTConfig

    params = set(inspect.signature(SFTConfig.__init__).parameters.keys())
    eff_batch = max(1, tcfg["per_device_train_batch_size"] * tcfg["gradient_accumulation_steps"])
    total_steps = max(1, math.ceil(num_examples / eff_batch) * int(tcfg["num_train_epochs"]))
    warmup_ratio = float(tcfg.get("warmup_ratio", 0.05))
    warmup_steps = max(1, int(round(total_steps * warmup_ratio)))

    kwargs = {
        "output_dir": tcfg["output_dir"],
        "num_train_epochs": tcfg["num_train_epochs"],
        "per_device_train_batch_size": tcfg["per_device_train_batch_size"],
        "gradient_accumulation_steps": tcfg["gradient_accumulation_steps"],
        "learning_rate": float(tcfg["learning_rate"]),
        "lr_scheduler_type": tcfg["lr_scheduler_type"],
        "logging_steps": tcfg["logging_steps"],
        "save_strategy": tcfg["save_strategy"],
        "optim": tcfg["optim"],
        "gradient_checkpointing": bool(tcfg["gradient_checkpointing"]),
        "max_grad_norm": float(tcfg["max_grad_norm"]),
        "bf16": use_bf16,
        "fp16": not use_bf16,
        "report_to": tcfg["report_to"],
    }
    if "gradient_checkpointing_kwargs" in params and kwargs["gradient_checkpointing"]:
        kwargs["gradient_checkpointing_kwargs"] = {"use_reentrant": False}
    if "max_length" in params:
        kwargs["max_length"] = max_seq_length
    elif "max_seq_length" in params:
        kwargs["max_seq_length"] = max_seq_length
    if "dataset_text_field" in params:
        kwargs["dataset_text_field"] = "text"
    if "warmup_steps" in params:
        kwargs["warmup_steps"] = warmup_steps
    elif "warmup_ratio" in params:
        kwargs["warmup_ratio"] = warmup_ratio
    if "packing" in params:
        kwargs["packing"] = False
    if "save_total_limit" in params:
        kwargs["save_total_limit"] = 2

    return SFTConfig(**kwargs)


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
    tcfg = cfg["training"]
    eff_batch = max(1, tcfg["per_device_train_batch_size"] * tcfg["gradient_accumulation_steps"])
    est_steps = max(1, math.ceil(len(rows) / eff_batch) * int(tcfg["num_train_epochs"]))

    if args.dry_run:
        print(json.dumps({
            "status": "dry_run_ok",
            "base_model_id": model_id,
            "train_examples": len(rows),
            "estimated_steps": est_steps,
            "max_seq_length": cfg["dataset"]["max_seq_length"],
            "lora_r": cfg["lora"]["r"],
            "load_in_4bit": cfg["model"]["load_in_4bit"],
            "output_dir": tcfg["output_dir"],
        }, indent=2))
        return

    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoTokenizer, BitsAndBytesConfig
    from trl import SFTTrainer

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for training. Use --dry-run on CPU or run on Kaggle/Colab GPU.")

    free_disk_gb = shutil.disk_usage(".").free / (1024 ** 3)
    free_vram_gb, total_vram_gb = (x / (1024 ** 3) for x in torch.cuda.mem_get_info(0))
    major, minor = torch.cuda.get_device_capability(0)
    use_bf16 = major >= 8  # True hardware bf16 (Ampere+); Tesla T4 (sm_75) uses fp16
    compute_dtype = torch.bfloat16 if use_bf16 else torch.float16
    print(
        f"GPU: {torch.cuda.get_device_name(0)} (sm_{major}{minor}) | "
        f"VRAM free/total: {free_vram_gb:.1f}/{total_vram_gb:.1f} GB | "
        f"Disk free: {free_disk_gb:.1f} GB | compute_dtype={compute_dtype}"
    )

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=cfg["model"]["load_in_4bit"],
        bnb_4bit_quant_type=cfg["model"]["bnb_4bit_quant_type"],
        bnb_4bit_use_double_quant=cfg["model"]["bnb_4bit_use_double_quant"],
        bnb_4bit_compute_dtype=compute_dtype,
    )

    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    model = load_base_model(model_id, bnb_config, compute_dtype)
    if hasattr(model, "config"):
        model.config.use_cache = False
    if hasattr(model, "text_config"):
        model.text_config.use_cache = False

    # Memory-safe k-bit setup: avoid PEFT's prepare_model_for_kbit_training upcasting
    # Qwen3.5's huge embed_tokens/lm_head (~3.8 GiB) to float32 on 15GB Tesla T4 GPUs.
    for param in model.parameters():
        param.requires_grad = False
    if tcfg["gradient_checkpointing"]:
        if hasattr(model, "gradient_checkpointing_enable"):
            try:
                model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            except TypeError:
                model.gradient_checkpointing_enable()
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
        else:
            def _make_inputs_require_grad(_module, _inp, output):
                if hasattr(output, "requires_grad_"):
                    output.requires_grad_(True)
            model.get_input_embeddings().register_forward_hook(_make_inputs_require_grad)

    target_modules = resolve_language_target_modules(model, list(cfg["lora"]["target_modules"]))
    print(f"LoRA target_modules: {target_modules}")

    lora_cfg = LoraConfig(
        r=cfg["lora"]["r"],
        lora_alpha=cfg["lora"]["lora_alpha"],
        lora_dropout=cfg["lora"]["lora_dropout"],
        bias=cfg["lora"]["bias"],
        task_type=cfg["lora"]["task_type"],
        target_modules=target_modules,
    )

    ds = Dataset.from_list(rows).map(
        lambda ex: {"text": format_chat_text(tokenizer, ex["messages"])},
        remove_columns=list(rows[0].keys()),
    )

    sft_args = build_sft_config(tcfg, int(cfg["dataset"]["max_seq_length"]), use_bf16, len(rows))
    trainer_params = set(inspect.signature(SFTTrainer.__init__).parameters.keys())
    trainer_kwargs = {
        "model": model,
        "args": sft_args,
        "train_dataset": ds,
        "peft_config": lora_cfg,
    }
    if "processing_class" in trainer_params:
        trainer_kwargs["processing_class"] = tokenizer
    else:
        trainer_kwargs["tokenizer"] = tokenizer

    trainer = SFTTrainer(**trainer_kwargs)
    trainer.model.print_trainable_parameters()
    trainer.train()

    out_dir = Path(tcfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(out_dir))
    tokenizer.save_pretrained(str(out_dir))
    print(f"Training complete. LoRA adapter saved to {out_dir}")

    if args.push_to_hub:
        trainer.model.push_to_hub(args.push_to_hub)
        tokenizer.push_to_hub(args.push_to_hub)
        print(f"Pushed adapter to Hugging Face Hub: {args.push_to_hub}")

    del trainer, model
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
