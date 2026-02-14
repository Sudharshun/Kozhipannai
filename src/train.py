"""
Fine-tune the starter model (Open-Insurance-LLM-Llama3-8B) on your documents using LoRA.
"""
from pathlib import Path

import torch
import yaml
from datasets import load_from_disk
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling,
)
from peft import LoraConfig, get_peft_model

try:
    from peft import prepare_model_for_kbit_training
except ImportError:
    prepare_model_for_kbit_training = None

from .prepare_dataset import build_dataset


def get_dtype(dtype_str: str):
    if dtype_str == "bfloat16":
        return torch.bfloat16
    if dtype_str == "float16":
        return torch.float16
    return torch.float32


def load_config(config_path: str = "config.yaml") -> dict:
    with open(config_path) as f:
        return yaml.safe_load(f)


def train(
    config_path: str = "config.yaml",
    raw_docs_dir: str | None = None,
    skip_data_prep: bool = False,
):
    config = load_config(config_path)
    model_cfg = config["model"]
    data_cfg = config["data"]
    train_cfg = config["training"]

    raw_docs_dir = raw_docs_dir or data_cfg["raw_docs_dir"]
    processed_dir = Path(data_cfg["processed_dir"])

    # 1) Prepare dataset (ingest PDF/Word -> chunks -> instruction dataset)
    train_data_path = processed_dir / "train_data"
    if skip_data_prep and train_data_path.exists():
        dataset = load_from_disk(str(train_data_path))
    else:
        dataset = build_dataset(
            raw_docs_dir=raw_docs_dir,
            processed_dir=data_cfg["processed_dir"],
            chunk_size=data_cfg["chunk_size"],
            chunk_overlap=data_cfg["chunk_overlap"],
            format=data_cfg.get("format", "instruction"),
        )

    # 2) Load tokenizer and model
    model_name = model_cfg["name_or_path"]
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # On Mac MPS, device_map="auto" can trigger "expected device meta but got mps:0" in backward.
    # Use CPU for training when use_cpu is set (recommended in config.mac.yaml).
    use_cpu = train_cfg.get("use_cpu", False)
    device_map = "cpu" if use_cpu else "auto"

    dtype = get_dtype(model_cfg.get("torch_dtype", "bfloat16"))
    load_kwargs = {
        "torch_dtype": dtype,
        "trust_remote_code": True,
        "device_map": device_map,
    }
    if model_cfg.get("load_in_4bit"):
        load_kwargs["load_in_4bit"] = True
    elif model_cfg.get("load_in_8bit"):
        load_kwargs["load_in_8bit"] = True
    else:
        load_kwargs["low_cpu_mem_usage"] = True

    model = AutoModelForCausalLM.from_pretrained(model_name, **load_kwargs)

    if train_cfg.get("gradient_checkpointing"):
        model.gradient_checkpointing_enable()

    # 3) LoRA
    if train_cfg.get("use_lora", True):
        lora_config = LoraConfig(
            r=train_cfg.get("lora_r", 16),
            lora_alpha=train_cfg.get("lora_alpha", 32),
            lora_dropout=train_cfg.get("lora_dropout", 0.05),
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=train_cfg.get(
                "lora_target_modules",
                ["q_proj", "v_proj", "k_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            ),
        )
        if (getattr(model, "is_loaded_in_4bit", False) or getattr(model, "is_loaded_in_8bit", False)) and prepare_model_for_kbit_training:
            model = prepare_model_for_kbit_training(model)
        model = get_peft_model(model, lora_config)
        model.print_trainable_parameters()

    # 4) Tokenize dataset (use "text" column)
    max_len = train_cfg.get("max_seq_length", 2048)

    def tokenize(examples):
        return tokenizer(
            examples["text"],
            truncation=True,
            max_length=max_len,
            padding="max_length",
            return_tensors=None,
        )

    tokenized = dataset.map(
        tokenize,
        batched=True,
        remove_columns=dataset.column_names,
        desc="Tokenizing",
    )

    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=False,
    )

    # 5) Training args
    output_dir = train_cfg["output_dir"]
    # CPU training: disable bf16 (use fp32) and pin_memory (not supported on MPS/CPU)
    bf16 = train_cfg.get("bf16", True) and not use_cpu
    dataloader_pin_memory = not use_cpu  # False on Mac when using CPU to avoid MPS warning
    if "dataloader_pin_memory" in train_cfg:
        dataloader_pin_memory = train_cfg["dataloader_pin_memory"]

    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=train_cfg.get("num_epochs", 3),
        per_device_train_batch_size=train_cfg.get("per_device_train_batch_size", 2),
        gradient_accumulation_steps=train_cfg.get("gradient_accumulation_steps", 8),
        learning_rate=train_cfg.get("learning_rate", 2e-5),
        warmup_ratio=train_cfg.get("warmup_ratio", 0.03),
        logging_steps=train_cfg.get("logging_steps", 10),
        save_steps=train_cfg.get("save_steps", 100),
        save_total_limit=train_cfg.get("save_total_limit", 2),
        bf16=bf16,
        fp16=False,
        gradient_checkpointing=train_cfg.get("gradient_checkpointing", True),
        dataloader_pin_memory=dataloader_pin_memory,
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized,
        data_collator=data_collator,
    )

    trainer.train()
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)
    return output_dir
