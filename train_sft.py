# -*- coding: utf-8 -*-
"""
Full finetune google/gemma-4-E4B-it on the tokenized agent-sft-stitch-zh SFT data, with FSDP
across 4 GPUs. The vision tower / multimodal projector are frozen (text-only SFT); the full
language model is trained. Loss is already masked in the data (prompt + <TOOL_RESULT> = -100).

Launch:
  torchrun --nproc_per_node=4 train_sft.py --data sft_tokenized --output ckpt_e4b_stitch ...
"""
import os, argparse
import torch
import datasets
from transformers import (AutoTokenizer, AutoModelForImageTextToText, Trainer,
                          TrainingArguments)


class PadCollator:
    """Pad input_ids/labels/attention_mask to the longest in the batch."""
    def __init__(self, pad_id):
        self.pad_id = pad_id

    def __call__(self, feats):
        maxlen = max(len(f["input_ids"]) for f in feats)
        ids, labels, attn = [], [], []
        for f in feats:
            n = len(f["input_ids"])
            pad = maxlen - n
            ids.append(f["input_ids"] + [self.pad_id] * pad)
            labels.append(f["labels"] + [-100] * pad)
            attn.append([1] * n + [0] * pad)
        return {
            "input_ids": torch.tensor(ids, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
            "attention_mask": torch.tensor(attn, dtype=torch.long),
        }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="google/gemma-4-E4B-it")
    ap.add_argument("--data", default="sft_tokenized")
    ap.add_argument("--output", default="ckpt_e4b_stitch")
    ap.add_argument("--epochs", type=float, default=3.0)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--per-device-batch", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--warmup-ratio", type=float, default=0.03)
    ap.add_argument("--weight-decay", type=float, default=0.0)
    ap.add_argument("--max-steps", type=int, default=-1)
    ap.add_argument("--save-steps", type=int, default=500)
    ap.add_argument("--attn", default="sdpa")
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    model = AutoModelForImageTextToText.from_pretrained(
        args.model, dtype=torch.bfloat16, attn_implementation=args.attn,
    )
    model.config.use_cache = False
    if hasattr(model.config, "text_config"):
        model.config.text_config.use_cache = False
    # freeze the vision tower / projector: text-only SFT, full-FT the language model
    n_train, n_frozen = 0, 0
    for name, p in model.named_parameters():
        if any(k in name.lower() for k in ("vision", "multi_modal", "mm_projector", "vision_tower")):
            p.requires_grad_(False)
            n_frozen += p.numel()
        else:
            n_train += p.numel()
    if int(os.environ.get("RANK", "0")) == 0:
        print(f"Trainable params: {n_train/1e9:.2f}B | frozen (vision): {n_frozen/1e9:.2f}B")

    ds = datasets.load_from_disk(args.data)

    targs = TrainingArguments(
        output_dir=args.output,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        per_device_train_batch_size=args.per_device_batch,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_ratio=args.warmup_ratio,
        weight_decay=args.weight_decay,
        bf16=True,
        logging_steps=10,
        save_steps=args.save_steps,
        save_total_limit=2,
        report_to="none",
        dataloader_num_workers=4,
        remove_unused_columns=False,
        optim="adamw_torch",
        fsdp="full_shard auto_wrap",
        fsdp_config={
            "transformer_layer_cls_to_wrap": ["Gemma4TextDecoderLayer"],
            "backward_prefetch": "backward_pre",
            "forward_prefetch": False,
            "use_orig_params": True,
            "limit_all_gathers": True,
            "sync_module_states": True,
            "activation_checkpointing": True,
        },
        seed=42,
    )

    trainer = Trainer(
        model=model, args=targs, train_dataset=ds,
        data_collator=PadCollator(pad_id),
    )
    trainer.train(resume_from_checkpoint=_has_ckpt(args.output))
    trainer.save_model(args.output)
    tok.save_pretrained(args.output)
    if int(os.environ.get("RANK", "0")) == 0:
        print(f"Saved finetuned model -> {args.output}")


def _has_ckpt(d):
    import glob
    return bool(glob.glob(os.path.join(d, "checkpoint-*")))


if __name__ == "__main__":
    main()
