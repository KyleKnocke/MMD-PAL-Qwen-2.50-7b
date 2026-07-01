"""
QLoRA fine-tuning entry point for MMD2PAL-7b.

Usage:
    python src/train.py
    python src/train.py --epochs 5 --lr 1e-4
"""

import argparse
import sys
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    DataCollatorForSeq2Seq,
    TrainingArguments,
    Trainer,
)

sys.path.insert(0, str(Path(__file__).parent))
from config import ModelConfig, QLoRAConfig, TrainingConfig, DataConfig
from dataset import load_dataset


def build_bnb_config(cfg: QLoRAConfig) -> BitsAndBytesConfig:
    return BitsAndBytesConfig(
        load_in_4bit=cfg.load_in_4bit,
        bnb_4bit_quant_type=cfg.bnb_4bit_quant_type,
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=cfg.bnb_4bit_use_double_quant,
    )


def build_lora_config(cfg: QLoRAConfig) -> LoraConfig:
    return LoraConfig(
        r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout,
        target_modules=cfg.target_modules,
        bias=cfg.bias,
        task_type=cfg.task_type,
    )


def train(args: argparse.Namespace) -> None:
    model_cfg    = ModelConfig()
    qlora_cfg    = QLoRAConfig()
    train_cfg    = TrainingConfig()
    data_cfg     = DataConfig()

    # CLI overrides
    if args.epochs:
        train_cfg.num_train_epochs = args.epochs
    if args.lr:
        train_cfg.learning_rate = args.lr
    if args.output_dir:
        train_cfg.output_dir = args.output_dir

    print(f"Loading tokenizer: {model_cfg.base_model}")
    tokenizer = AutoTokenizer.from_pretrained(
        model_cfg.base_model,
        trust_remote_code=True,
        padding_side="right",
    )
    tokenizer.pad_token = tokenizer.eos_token

    print("Loading model in 4-bit...")
    model = AutoModelForCausalLM.from_pretrained(
        model_cfg.base_model,
        quantization_config=build_bnb_config(qlora_cfg),
        device_map="auto",
        trust_remote_code=True,
    )
    model = prepare_model_for_kbit_training(model)
    model = get_peft_model(model, build_lora_config(qlora_cfg))
    model.print_trainable_parameters()

    print("Loading dataset...")
    train_ds, eval_ds = load_dataset(
        data_cfg.data_dir,
        data_cfg.train_file,
        data_cfg.eval_file,
        tokenizer,
        model_cfg.max_seq_length,
        data_cfg.max_samples,
    )

    training_args = TrainingArguments(
        output_dir=train_cfg.output_dir,
        num_train_epochs=train_cfg.num_train_epochs,
        per_device_train_batch_size=train_cfg.per_device_train_batch_size,
        per_device_eval_batch_size=train_cfg.per_device_eval_batch_size,
        gradient_accumulation_steps=train_cfg.gradient_accumulation_steps,
        gradient_checkpointing=train_cfg.gradient_checkpointing,
        learning_rate=train_cfg.learning_rate,
        weight_decay=train_cfg.weight_decay,
        warmup_ratio=train_cfg.warmup_ratio,
        lr_scheduler_type=train_cfg.lr_scheduler_type,
        logging_steps=train_cfg.logging_steps,
        save_strategy=train_cfg.save_strategy,
        eval_strategy=train_cfg.eval_strategy,
        load_best_model_at_end=train_cfg.load_best_model_at_end,
        fp16=train_cfg.fp16,
        max_grad_norm=train_cfg.max_grad_norm,
        group_by_length=train_cfg.group_by_length,
        report_to=train_cfg.report_to,
    )

    collator = DataCollatorForSeq2Seq(tokenizer, model=model, padding=True)

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        data_collator=collator,
    )

    print("Starting training...")
    trainer.train()
    trainer.save_model(train_cfg.output_dir)
    tokenizer.save_pretrained(train_cfg.output_dir)
    print(f"Model saved to {train_cfg.output_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune MMD2PAL-7b with QLoRA")
    parser.add_argument("--epochs",     type=int,   default=None)
    parser.add_argument("--lr",         type=float, default=None)
    parser.add_argument("--output_dir", type=str,   default=None)
    train(parser.parse_args())


if __name__ == "__main__":
    main()
