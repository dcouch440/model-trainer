#!/usr/bin/env python3
import os
import math
import torch
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoTokenizer,
    DataCollatorForSeq2Seq
)
from datasets import load_dataset
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from loguru import logger

# Optional: tune this for memory/performance tradeoffs
os.environ["PYTORCH_MPS_HIGH_WATERMARK_RATIO"] = "0.0"


class ModelTrainer:
    def __init__(
        self,
        model_folder_name: str,
        result_model_folder_name: str,
        dataset_filename: str,
        num_epochs: int = 3,
        batch_size: int = 1,
        gradient_accumulation_steps: int = 8,
        learning_rate: float = 1e-5,
        max_length: int = 512,
    ):
        """
        Initialize the ModelTrainer with paths and training parameters.

        Args:
            model_folder_name: Path to the pretrained model.
            result_model_folder_name: Path to save the fine-tuned model.
            dataset_filename: JSONL file with {"prompt","completion"} lines.
        """
        self.model_folder_name = os.path.expanduser(model_folder_name)
        self.result_model_folder_name = os.path.expanduser(result_model_folder_name)
        self.dataset_filename = dataset_filename
        self.num_epochs = num_epochs
        self.batch_size = batch_size
        self.grad_accum = gradient_accumulation_steps
        self.learning_rate = learning_rate
        self.max_length = max_length
        self.logger = logger

    def train(self):
        self.logger.info("🛠️  Starting training")

        # 1. Load config, tokenizer and model with optimized settings
        self.logger.info(f"Loading config, tokenizer and model from {self.model_folder_name}")
        # Load custom config first to register architecture
        config = AutoConfig.from_pretrained(
            self.model_folder_name,
            trust_remote_code=True,
            local_files_only=True,
        )
        tokenizer = AutoTokenizer.from_pretrained(
            self.model_folder_name,
            trust_remote_code=True,
            use_fast=False,
            local_files_only=True,
        )
        model = AutoModelForCausalLM.from_pretrained(
            self.model_folder_name,
            config=config,
            trust_remote_code=True,
            local_files_only=True,
            device_map="auto",
            torch_dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
        )

        # ensure padding token exists
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token

        # enable memory-saving features
        model.gradient_checkpointing_enable()
        model.config.use_cache = False

        # 2. Load dataset
        self.logger.info(f"Loading dataset from {self.dataset_filename}")
        dataset = load_dataset(
            "json",
            data_files=self.dataset_filename,
            split="train",
        )
        total_samples = len(dataset)
        self.logger.info(f"Dataset contains {total_samples} examples")

        # 3. Tokenize examples
        def tokenize_fn(example):
            p = tokenizer(
                example["prompt"],
                add_special_tokens=False,
                truncation=True,
                max_length=self.max_length,
            )
            c = tokenizer(
                example["completion"],
                add_special_tokens=False,
                truncation=True,
                max_length=self.max_length,
            )
            input_ids = p.input_ids + c.input_ids + [tokenizer.eos_token_id]
            labels = [-100] * len(p.input_ids) + c.input_ids + [tokenizer.eos_token_id]
            return {
                "input_ids": input_ids,
                "labels": labels,
                "attention_mask": [1] * len(input_ids),
            }

        self.logger.info("Tokenizing dataset and preparing labels")
        tokenized = dataset.map(
            tokenize_fn,
            remove_columns=["prompt", "completion"],
            batched=False,
        )

        # 4. DataLoader
        data_collator = DataCollatorForSeq2Seq(tokenizer, return_tensors="pt")
        loader = DataLoader(
            tokenized,
            batch_size=self.batch_size,
            shuffle=True,
            collate_fn=data_collator,
        )
        num_batches = math.ceil(total_samples / self.batch_size)

        # 5. Device & optimizer
        device = (
            "cuda" if torch.cuda.is_available() else
            "mps" if torch.backends.mps.is_available() else
            "cpu"
        )
        self.logger.info(f"Using device: {device}")
        model.to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=self.learning_rate)

        # 6. Training loop with grad accumulation and mixed precision
        for epoch in range(1, self.num_epochs + 1):
            self.logger.info(f"➡️  Epoch {epoch}/{self.num_epochs}")
            running_loss = 0.0
            progress_bar = tqdm(total=num_batches, desc=f"Epoch {epoch}", unit="batch")
            optimizer.zero_grad()

            for step, batch in enumerate(loader):
                batch = {k: v.to(device) for k, v in batch.items()}
                with torch.autocast(device_type=device, dtype=torch.bfloat16):
                    loss = model(**batch).loss
                (loss / self.grad_accum).backward()

                if (step + 1) % self.grad_accum == 0:
                    optimizer.step()
                    optimizer.zero_grad()

                running_loss += loss.item()
                progress_bar.update(1)

            progress_bar.close()
            avg_loss = running_loss / num_batches if num_batches > 0 else 0
            self.logger.info(f"✅ Epoch {epoch} avg loss: {avg_loss:.4f}")

        # 7. Save model & tokenizer
        os.makedirs(self.result_model_folder_name, exist_ok=True)
        self.logger.info(f"Saving model to {self.result_model_folder_name}")
        model.save_pretrained(self.result_model_folder_name)
        tokenizer.save_pretrained(self.result_model_folder_name)
        self.logger.info("🎉 Training complete")