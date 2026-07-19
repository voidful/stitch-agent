#!/usr/bin/env python3
"""Full-parameter Gemma 4 SFT on interleaved Taste codec conversations."""

from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
import types
from pathlib import Path
from typing import Any

import datasets
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from transformers import (
    AutoModelForImageTextToText,
    AutoTokenizer,
    Gemma4ForConditionalGeneration,
    Trainer,
    TrainingArguments,
)
from transformers.models.gemma4.modeling_gemma4 import Gemma4CausalLMOutputWithPast
from transformers.trainer_utils import get_last_checkpoint


class CodecSFTCollator:
    def __init__(
        self,
        pad_token_id: int,
        pad_to_multiple: int = 0,
        debug_batches: bool = False,
    ):
        self.pad_token_id = pad_token_id
        self.pad_to_multiple = pad_to_multiple
        self.debug_batches = debug_batches

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        lengths = [len(feature["input_ids"]) for feature in features]
        max_length = max(lengths)
        if self.pad_to_multiple:
            max_length = (
                (max_length + self.pad_to_multiple - 1) // self.pad_to_multiple
            ) * self.pad_to_multiple
        if self.debug_batches:
            print(
                f"[rank {os.environ.get('RANK', '0')}] batch lengths={lengths} "
                f"padded_length={max_length}",
                flush=True,
            )
        input_ids = []
        labels = []
        attention_mask = []
        for feature in features:
            length = len(feature["input_ids"])
            padding = max_length - length
            input_ids.append(feature["input_ids"] + [self.pad_token_id] * padding)
            labels.append(feature["labels"] + [-100] * padding)
            attention_mask.append([1] * length + [0] * padding)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
        }


def _codec_chunk_loss(
    model: Gemma4ForConditionalGeneration,
    hidden_states: torch.Tensor,
    targets: torch.Tensor,
) -> torch.Tensor:
    logits = model.lm_head(hidden_states)
    softcap = model.config.get_text_config().final_logit_softcapping
    if softcap is not None:
        logits = torch.tanh(logits / softcap) * softcap
    return F.cross_entropy(
        logits.float().reshape(-1, logits.shape[-1]),
        targets.reshape(-1),
        ignore_index=-100,
        reduction="sum",
    )


def _pad_to_global_sequence_length(
    model: Gemma4ForConditionalGeneration,
    input_ids: torch.LongTensor,
    labels: torch.LongTensor,
    attention_mask: torch.Tensor | None,
) -> tuple[torch.LongTensor, torch.LongTensor, torch.Tensor | None]:
    local_length = input_ids.shape[1]
    global_length = local_length
    if dist.is_available() and dist.is_initialized():
        length_tensor = torch.tensor(local_length, device=input_ids.device)
        dist.all_reduce(length_tensor, op=dist.ReduceOp.MAX)
        global_length = int(length_tensor.item())

    if getattr(model, "codec_debug_batches", False):
        print(
            f"[rank {dist.get_rank() if dist.is_initialized() else 0}] "
            f"forward local_length={local_length} global_length={global_length}",
            flush=True,
        )
    if local_length == global_length:
        return input_ids, labels, attention_mask

    padding = global_length - local_length
    if attention_mask is None:
        attention_mask = torch.ones_like(input_ids)
    input_ids = F.pad(
        input_ids,
        (0, padding),
        value=model.config.get_text_config().pad_token_id,
    )
    labels = F.pad(labels, (0, padding), value=-100)
    attention_mask = F.pad(attention_mask, (0, padding), value=0)
    return input_ids, labels, attention_mask


def chunked_text_forward(
    self: Gemma4ForConditionalGeneration,
    input_ids: torch.LongTensor | None = None,
    pixel_values: torch.FloatTensor | None = None,
    pixel_values_videos: torch.FloatTensor | None = None,
    input_features: torch.FloatTensor | None = None,
    attention_mask: torch.Tensor | None = None,
    input_features_mask: torch.Tensor | None = None,
    position_ids: torch.LongTensor | None = None,
    image_position_ids: torch.LongTensor | None = None,
    video_position_ids: torch.LongTensor | None = None,
    past_key_values: Any | None = None,
    mm_token_type_ids: torch.LongTensor | None = None,
    inputs_embeds: torch.FloatTensor | None = None,
    labels: torch.LongTensor | None = None,
    use_cache: bool | None = None,
    logits_to_keep: int | torch.Tensor = 0,
    per_layer_inputs: torch.Tensor | None = None,
    num_items_in_batch: torch.Tensor | int | None = None,
    **kwargs: Any,
) -> Gemma4CausalLMOutputWithPast:
    flex_kernel_options = getattr(self, "codec_flex_kernel_options", None)
    if flex_kernel_options is not None:
        kwargs.setdefault("kernel_options", flex_kernel_options)

    if labels is None:
        return Gemma4ForConditionalGeneration.forward(
            self,
            input_ids=input_ids,
            pixel_values=pixel_values,
            pixel_values_videos=pixel_values_videos,
            input_features=input_features,
            attention_mask=attention_mask,
            input_features_mask=input_features_mask,
            position_ids=position_ids,
            image_position_ids=image_position_ids,
            video_position_ids=video_position_ids,
            past_key_values=past_key_values,
            mm_token_type_ids=mm_token_type_ids,
            inputs_embeds=inputs_embeds,
            labels=None,
            use_cache=use_cache,
            logits_to_keep=logits_to_keep,
            per_layer_inputs=per_layer_inputs,
            **kwargs,
        )

    if any(
        value is not None
        for value in (
            pixel_values,
            pixel_values_videos,
            input_features,
            input_features_mask,
            image_position_ids,
            video_position_ids,
            mm_token_type_ids,
        )
    ):
        raise ValueError("Codec SFT training accepts text-token inputs only")
    if input_ids is None or inputs_embeds is not None or per_layer_inputs is not None:
        raise ValueError("Codec SFT training requires input_ids")

    input_ids, labels, attention_mask = _pad_to_global_sequence_length(
        self,
        input_ids,
        labels,
        attention_mask,
    )

    # The multimodal wrapper performs an unnecessary torch.where for text-only
    # batches. With an untied LM head under FSDP2, that mixes Tensor and DTensor.
    outputs = self.model.language_model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        position_ids=position_ids,
        past_key_values=past_key_values,
        inputs_embeds=inputs_embeds,
        use_cache=False,
        per_layer_inputs=per_layer_inputs,
        return_dict=True,
        **kwargs,
    )

    hidden_states = outputs.last_hidden_state[:, :-1, :]
    targets = labels[:, 1:].contiguous()
    total_loss = hidden_states.new_zeros((), dtype=torch.float32)
    chunk_size = self.codec_loss_chunk_size

    for start in range(0, hidden_states.shape[1], chunk_size):
        end = min(start + chunk_size, hidden_states.shape[1])
        chunk_hidden = hidden_states[:, start:end, :]
        chunk_targets = targets[:, start:end]

        def loss_fn(h: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
            return _codec_chunk_loss(self, h, t)

        if self.training and torch.is_grad_enabled():
            chunk_loss = checkpoint(
                loss_fn,
                chunk_hidden,
                chunk_targets,
                use_reentrant=False,
                preserve_rng_state=False,
            )
        else:
            chunk_loss = loss_fn(chunk_hidden, chunk_targets)
        total_loss = total_loss + chunk_loss

    if num_items_in_batch is None:
        denominator = targets.ne(-100).sum().clamp_min(1)
    else:
        denominator = torch.as_tensor(num_items_in_batch, device=total_loss.device).clamp_min(1)
    loss = total_loss / denominator

    empty_logits = hidden_states.new_empty((hidden_states.shape[0], 0, self.config.get_text_config().vocab_size))
    return Gemma4CausalLMOutputWithPast(
        loss=loss,
        logits=empty_logits,
        past_key_values=outputs.past_key_values,
        hidden_states=outputs.hidden_states,
        attentions=outputs.attentions,
        image_hidden_states=None,
        audio_hidden_states=None,
        shared_kv_states=outputs.shared_kv_states,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="gemma4_e2b_taste_codec")
    parser.add_argument("--data", default="gemma4_e2b_codec_multiturn_full/sft")
    parser.add_argument("--output", default="ckpt_e2b_taste_codec_sft_36k")
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--per-device-batch", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--warmup-ratio", type=float, default=0.03)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--save-steps", type=int, default=200)
    parser.add_argument("--save-total-limit", type=int, default=1)
    parser.add_argument("--save-strategy", choices=("no", "steps", "epoch"), default="steps")
    parser.add_argument("--logging-steps", type=int, default=1)
    parser.add_argument("--loss-chunk-size", type=int, default=256)
    parser.add_argument("--attn", default="flex_attention")
    parser.add_argument("--num-workers", type=int, default=1)
    parser.add_argument("--pad-to-multiple", type=int, default=0)
    parser.add_argument("--debug-batches", action="store_true")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--longest", type=int, default=0)
    parser.add_argument("--skip-final-save", action="store_true")
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument(
        "--sync-each-batch",
        action="store_true",
        help="Synchronize FSDP gradients for every microbatch during accumulation.",
    )
    return parser.parse_args()


def load_training_data(path: str, limit: int, longest: int) -> datasets.Dataset:
    files = sorted(glob.glob(os.path.join(path, "*.parquet")))
    if not files:
        raise FileNotFoundError(f"No parquet files found under {path}")
    dataset = datasets.load_dataset(
        "parquet",
        data_files={"train": files},
        split="train",
        keep_in_memory=False,
    )
    required = {"input_ids", "labels", "length"}
    missing = required.difference(dataset.column_names)
    if missing:
        raise ValueError(f"Dataset is missing columns: {sorted(missing)}")
    if longest:
        lengths = dataset["length"]
        indices = sorted(range(len(lengths)), key=lengths.__getitem__, reverse=True)[:longest]
        dataset = dataset.select(indices)
    elif limit:
        dataset = dataset.select(range(min(limit, len(dataset))))
    return dataset


def trainable_text_parameters(model: torch.nn.Module) -> tuple[int, int]:
    trainable = 0
    frozen = 0
    for name, parameter in model.named_parameters():
        is_text = name.startswith("model.language_model.") or name.startswith("lm_head.")
        parameter.requires_grad_(is_text)
        if is_text:
            trainable += parameter.numel()
        else:
            frozen += parameter.numel()
    return trainable, frozen


def write_manifest(output_dir: Path, args: argparse.Namespace, dataset: datasets.Dataset) -> None:
    manifest = {
        "base_model": str(Path(args.model).resolve()),
        "dataset": str(Path(args.data).resolve()),
        "dataset_rows": len(dataset),
        "input_tokens": sum(dataset["length"]),
        "epochs": args.epochs,
        "learning_rate": args.lr,
        "world_size": int(os.environ.get("WORLD_SIZE", "1")),
        "per_device_batch": args.per_device_batch,
        "gradient_accumulation_steps": args.grad_accum,
        "sync_each_batch": args.sync_each_batch,
        "pad_to_multiple": args.pad_to_multiple,
        "loss_chunk_size": args.loss_chunk_size,
        "format": "taste-codec-interleaved-v3",
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "training_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def main() -> None:
    args = parse_args()
    if args.pad_to_multiple < 0:
        raise ValueError("pad-to-multiple must be non-negative")
    rank = int(os.environ.get("RANK", "0"))

    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    if len(tokenizer) != 367_120:
        raise ValueError(f"Expected expanded vocabulary 367120, got {len(tokenizer)}")
    pad_token_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    dataset = load_training_data(args.data, args.limit, args.longest)
    model = AutoModelForImageTextToText.from_pretrained(
        args.model,
        dtype=torch.bfloat16,
        attn_implementation=args.attn,
        local_files_only=True,
    )
    if not isinstance(model, Gemma4ForConditionalGeneration):
        raise TypeError(f"Expected Gemma4ForConditionalGeneration, got {type(model).__name__}")
    if model.config.get_text_config().vocab_size != len(tokenizer):
        raise ValueError("Model and tokenizer vocabulary sizes differ")

    model.config.use_cache = False
    model.config.text_config.use_cache = False
    model.codec_loss_chunk_size = args.loss_chunk_size
    model.codec_debug_batches = args.debug_batches
    model.codec_flex_kernel_options = (
        {
            "fwd_BLOCK_M": 64,
            "fwd_BLOCK_N": 64,
            "fwd_num_stages": 1,
            "bwd_BLOCK_M1": 32,
            "bwd_BLOCK_N1": 32,
            "bwd_BLOCK_M2": 32,
            "bwd_BLOCK_N2": 32,
            "bwd_num_stages": 1,
        }
        if args.attn == "flex_attention"
        else None
    )
    model.accepts_loss_kwargs = True
    model.forward = types.MethodType(chunked_text_forward, model)
    trainable, frozen = trainable_text_parameters(model)

    if rank == 0:
        lengths = dataset["length"]
        print(
            f"Dataset: {len(dataset):,} rows | {sum(lengths):,} input tokens | "
            f"length {min(lengths):,}..{max(lengths):,}",
            flush=True,
        )
        print(
            f"Trainable text params: {trainable / 1e9:.3f}B | frozen multimodal params: {frozen / 1e9:.3f}B",
            flush=True,
        )

    training_args = TrainingArguments(
        output_dir=args.output,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        per_device_train_batch_size=args.per_device_batch,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=args.warmup_ratio,
        weight_decay=args.weight_decay,
        bf16=True,
        tf32=True,
        logging_steps=args.logging_steps,
        logging_first_step=True,
        save_strategy=args.save_strategy,
        save_steps=args.save_steps,
        save_total_limit=args.save_total_limit,
        report_to="none",
        dataloader_num_workers=args.num_workers,
        dataloader_persistent_workers=args.num_workers > 0,
        dataloader_prefetch_factor=2 if args.num_workers > 0 else None,
        remove_unused_columns=False,
        accelerator_config={
            "gradient_accumulation_kwargs": {
                "sync_each_batch": args.sync_each_batch,
            }
        },
        optim="adamw_torch_fused",
        train_sampling_strategy="group_by_length",
        length_column_name="length",
        average_tokens_across_devices=True,
        include_num_input_tokens_seen="non_padding",
        use_cache=False,
        fsdp=True,
        fsdp_config={
            "transformer_layer_cls_to_wrap": ["Gemma4TextDecoderLayer"],
            "backward_prefetch": "backward_pre",
            "forward_prefetch": False,
            "use_orig_params": True,
            "limit_all_gathers": True,
            "sync_module_states": True,
            "activation_checkpointing": True,
        },
        ddp_timeout=7200,
        seed=42,
        data_seed=42,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        data_collator=CodecSFTCollator(
            pad_token_id,
            pad_to_multiple=args.pad_to_multiple,
            debug_batches=args.debug_batches,
        ),
        processing_class=tokenizer,
    )
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    last_checkpoint = None if args.no_resume else get_last_checkpoint(output_dir)
    if rank == 0 and last_checkpoint:
        print(f"Resuming from {last_checkpoint}", flush=True)
    result = trainer.train(resume_from_checkpoint=last_checkpoint)

    if not args.skip_final_save:
        trainer.save_model(args.output)
        trainer.save_state()
        trainer.accelerator.wait_for_everyone()
        if rank == 0:
            vocab_metadata = Path(args.model) / "taste_codec_vocab.json"
            if vocab_metadata.exists():
                shutil.copy2(vocab_metadata, output_dir / vocab_metadata.name)
            write_manifest(output_dir, args, dataset)
            print(f"Saved final model to {output_dir.resolve()}", flush=True)

    if rank == 0:
        print(json.dumps(result.metrics, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
