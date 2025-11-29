import argparse
from dataclasses import asdict

import torch
from transformers import AutoTokenizer
import wandb

from data import (
    FinewebRawDataset,
    DataExtractor,
    prepare_tokenizer_for_docs,
    get_doc_level_pretraining_dataset,
    make_collate_lm_padded,
    get_pretraining_dataloader,
    collate_lm_fixed_length,
)
from model import transformer, transformer_config, make_sliding_window_mask, init_weights, register_activation_hooks
from optim_sched import StepTrainConfig, create_optimizer, create_scheduler
from losses import lm_loss_from_doc_batch, lm_loss_from_batch
from evals import evaluate_hellaswag, evaluate_gpqa
from train_loop import train_lm_steps


def parse_args():
    parser = argparse.ArgumentParser()

    # model hyperparams (you can add more)
    parser.add_argument("--d_model", type=int, default=128)
    parser.add_argument("--n_layers", type=int, default=32)
    parser.add_argument("--n_heads", type=int, default=8)
    parser.add_argument("--n_kv_heads", type=int, default=4)
    parser.add_argument("--expansion_factor", type=int, default=4)
    parser.add_argument("--max_seq_len", type=int, default=64)
    parser.add_argument("--ffn_type", type=str, default="swiglu")
    parser.add_argument("--norm_type", type=str, default="rms_norm")
    parser.add_argument("--pos_encoding", type=str, default="rope")

    # training hyperparams
    parser.add_argument("--max_steps", type=int, default=5000)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--warmup_steps", type=int, default=500)
    parser.add_argument("--grad_accum_steps", type=int, default=4)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--log_interval", type=int, default=100)
    parser.add_argument("--eval_interval", type=int, default=1000)

    # data + loader
    parser.add_argument("--buffer_size", type=int, default=4)
    parser.add_argument("--max_segments_per_doc", type=int, default=64)
    parser.add_argument("--num_workers", type=int, default=4)

    # wandb
    parser.add_argument("--wandb_project", type=str, default="transformer-pretraining-fineweb")
    parser.add_argument("--wandb_run_name", type=str, default=None)
    parser.add_argument("--no_wandb", action="store_true", help="disable wandb logging")

    # misc
    parser.add_argument("--hellaswag_examples", type=int, default=500)
    parser.add_argument("--gpqa_examples", type=int, default=0)  # 0 = use full test set
    parser.add_argument("--gen_interval", type=int, default=500)
    parser.add_argument("--gen_temperature", type=float, default=0.8)
    parser.add_argument("--max_gen_tokens", type=int, default=64)

    return parser.parse_args()


def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tokenizer = AutoTokenizer.from_pretrained("gpt2")
    tokenizer, doc_start_id, doc_end_id, pad_id = prepare_tokenizer_for_docs(tokenizer)

    tokenizer.model_max_length = int(1e9)
    if hasattr(tokenizer, "init_kwargs"):
        tokenizer.init_kwargs["model_max_length"] = tokenizer.model_max_length

    vocab_size = len(tokenizer)

    model_cfg = transformer_config(
        model_name="test",
        vocab_size=vocab_size,
        d_model=args.d_model,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        n_kv_heads=args.n_kv_heads,
        expansion_factor=args.expansion_factor,
        max_seq_len=args.max_seq_len,
        norm_type=args.norm_type,
        ffn_type=args.ffn_type,
        pos_encoding=args.pos_encoding,
        rope_base=10_000.0,
        qk_norm_type="rms_norm",
        attn_impl="sdpa",
        attn_dropout=0.0,
        tie_emb=True,
    )

    use_rope = model_cfg.pos_encoding == "rope"

    model = transformer(model_cfg, use_rope=use_rope).to(device)
    model.apply(init_weights)
    register_activation_hooks(model)

    raw_train = FinewebRawDataset(config_name="sample-10BT", split="train", hf_streaming=True)
    raw_val = FinewebRawDataset(config_name="sample-10BT", split="train", hf_streaming=True)  # separate stream

    extractor = DataExtractor(tokenizer, "text", add_doc_start=True, min_tokens=8)
    doc_collate = make_collate_lm_padded(pad_token_id=pad_id, max_seq_len=model_cfg.max_seq_len)

    # train_loader = get_doc_level_pretraining_dataset(
    #     collate_fn=doc_collate,
    #     raw_dataset=raw_train,
    #     extractor=extractor,
    #     buffer_size=args.buffer_size,
    #     batch_size=args.batch_size,
    #     num_workers=args.num_workers,
    #     max_seq_len=model_cfg.max_seq_len,
    #     max_segments_per_doc=args.max_segments_per_doc,
    #     pin_memory=True,
    #     seed=17,
    # )

    # val_loader = get_doc_level_pretraining_dataset(
    #     collate_fn=doc_collate,
    #     raw_dataset=raw_val,
    #     extractor=extractor,
    #     buffer_size=args.buffer_size,
    #     batch_size=args.batch_size,
    #     num_workers=args.num_workers,
    #     max_seq_len=model_cfg.max_seq_len,
    #     max_segments_per_doc=args.max_segments_per_doc,
    #     pin_memory=True,
    #     seed=19,
    # )

    train_loader = get_pretraining_dataloader(
        collate_fn=collate_lm_fixed_length,
        raw_dataset=raw_train,
        extractor=extractor,
        buffer_size=args.buffer_size,
        seq_len=model_cfg.max_seq_len,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=True,
        seed=17,
    )

    val_loader = get_pretraining_dataloader(
        collate_fn=collate_lm_fixed_length,
        raw_dataset=raw_val,
        extractor=extractor,
        buffer_size=args.buffer_size,
        seq_len=model_cfg.max_seq_len,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=True,
        seed=17,
    )

    # sliding window structural mask
    structural_mask = make_sliding_window_mask(T=model_cfg.max_seq_len, window_size=16, device=device)

    train_cfg = StepTrainConfig(
        max_steps=args.max_steps,
        optimizer_type="adamw",
        scheduler_type="cosine",
        lr=args.lr,
        weight_decay=args.weight_decay,
        warmup_steps=args.warmup_steps,
        grad_accum_steps=args.grad_accum_steps,
        max_grad_norm=1.0,
        log_interval=args.log_interval,
        eval_interval=args.eval_interval,
        ckpt_interval=10_000,
        ckpt_dir="checkpoints_fineweb",
        batch_size=args.batch_size,
    )

    if not args.no_wandb:
        wandb.init(
            project=args.wandb_project,
            name=args.wandb_run_name,
            config={
                "model": asdict(model_cfg),
                "train": asdict(train_cfg),
            },
        )
        wandb.watch(model, log="gradients", log_freq=args.log_interval)

    optimizer = create_optimizer(model, train_cfg)
    scheduler = create_scheduler(optimizer, train_cfg)

    def hellaswag_eval_fn(model, tokenizer, device):
        if args.hellaswag_examples <= 0:
            return 0.0
        return evaluate_hellaswag(
            model=model,
            tokenizer=tokenizer,
            device=device,
            split="validation",
            max_examples=args.hellaswag_examples,
            max_seq_len=model_cfg.max_seq_len,
        )

    def gpqa_eval_fn(model, tokenizer, device):
        max_ex = None if args.gpqa_examples == 0 else args.gpqa_examples
        return evaluate_gpqa(
            model=model,
            tokenizer=tokenizer,
            device=device,
            split="test",
            max_examples=max_ex,
            max_seq_len=model_cfg.max_seq_len,
        )

    benchmarks = {
        "hellaswag_acc": hellaswag_eval_fn,
        "gpqa_acc": gpqa_eval_fn,
    }

    train_lm_steps(
        model=model,
        train_loader=train_loader,
        cfg=train_cfg,
        optimizer=optimizer,
        device=device,
        structural=structural_mask,
        structural_is_causal=True,
        scheduler=scheduler,
        val_loader=val_loader,
        loss_fn=lm_loss_from_batch,
        tokenizer=tokenizer,
        gen_interval=args.gen_interval,
        gen_prompts=[
            "What is the meaning of life?",
            "The following is a story about a robot that learns to think:",
            "In a recent scientific breakthrough, researchers discovered that",
        ],
        max_gen_tokens=args.max_gen_tokens,
        gen_temperature=args.gen_temperature,
        benchmarks=benchmarks,
    )


if __name__ == "__main__":
    args = parse_args()
    main(args)
