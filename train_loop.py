import math
import time
from typing import Callable

import torch
from torch.amp import autocast, GradScaler

import wandb

from optim_sched import StepTrainConfig
from losses import lm_loss_from_batch
from evals import eval_lm, generate_text_with_kv_cache
from model import ACTIVATION_STATS, get_block_grad_stats, get_global_param_norm


def train_lm_steps(
    model,
    train_loader,
    cfg: StepTrainConfig,
    optimizer,
    device,
    structural=None,
    structural_is_causal=False,
    scheduler=None,
    val_loader=None,
    loss_fn=lm_loss_from_batch,
    tokenizer=None,
    gen_interval: int | None = None,
    gen_prompts: list[str] | None = None,
    max_gen_tokens: int = 64,
    gen_temperature: float = 1.0,
    benchmarks: dict[str, Callable] | None = None,
):
    scaler = GradScaler()

    global_step = 0
    micro_step = 0

    # trackers for correct logging
    tokens_seen_this_step = 0
    accumulated_loss = 0.0  # sum of losses over the accumulation steps

    running_avg_loss = 0.0
    total_tokens_seen = 0
    running_pad_ratio = 0.0

    train_iter = iter(train_loader)
    model.train()

    while global_step < cfg.max_steps:
        try:
            batch = next(train_iter)
        except StopIteration:
            train_iter = iter(train_loader)
            batch = next(train_iter)

        micro_step += 1

        labels_for_stats = batch["labels"]
        pad_tokens = (labels_for_stats == -100).sum().item()
        real_tokens = (labels_for_stats != -100).sum().item()
        pad_ratio = pad_tokens / max(1, pad_tokens + real_tokens)

        step_start = time.time()

        with autocast(device_type=device.type, dtype=torch.float16):
            loss_sum, num_tokens = loss_fn(
                model, batch, device, structural=structural, structural_is_causal=structural_is_causal
            )

            loss_for_backward = loss_sum / (num_tokens * cfg.grad_accum_steps)

        scaler.scale(loss_for_backward).backward()

        accumulated_loss += loss_sum.item()
        tokens_seen_this_step += num_tokens

        if micro_step % cfg.grad_accum_steps == 0:
            scaler.unscale_(optimizer)

            grad_global_norm = None
            if cfg.max_grad_norm is not None:
                total_grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
                grad_global_norm = float(total_grad_norm.item())

            scale_before = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            scale_after = scaler.get_scale()
            if scheduler is not None and scale_after <= scale_before:
                scheduler.step()

            optimizer.zero_grad(set_to_none=True)
            global_step += 1

            step_time = time.time() - step_start
            tokens_this_step = tokens_seen_this_step
            total_tokens_seen += tokens_this_step
            tokens_per_sec = tokens_this_step / max(step_time, 1e-9)

            step_mean_loss = accumulated_loss / max(1, tokens_seen_this_step)

            if global_step == 1:
                running_avg_loss = step_mean_loss
                running_pad_ratio = pad_ratio
            else:
                running_avg_loss = 0.99 * running_avg_loss + 0.01 * step_mean_loss
                running_pad_ratio = 0.99 * running_pad_ratio + 0.01 * pad_ratio

            ppl = math.exp(running_avg_loss)
            lr = optimizer.param_groups[0]["lr"]
            param_global_norm = get_global_param_norm(model)

            block_stats = get_block_grad_stats(model)

            clip_flag = float(grad_global_norm is not None and grad_global_norm > cfg.max_grad_norm)

            gpu_mem_alloc = torch.cuda.memory_allocated() / 1e9 if torch.cuda.is_available() else 0.0
            gpu_mem_reserved = torch.cuda.memory_reserved() / 1e9 if torch.cuda.is_available() else 0.0

            if global_step % cfg.log_interval == 0:
                print(
                    f"[train] step {global_step} loss {running_avg_loss:.4f} ppl {ppl:.2f} lr {lr:.3e} "
                    f"grad_norm {grad_global_norm if grad_global_norm is not None else 0.0:.2f} "
                    f"param_norm {param_global_norm:.2f} tokens_seen {total_tokens_seen} "
                    f"pad_ratio {running_pad_ratio:.3f} tok/s {tokens_per_sec:.1f}"
                )

                if wandb.run is not None:
                    log_dict = {
                        "train/loss_step": step_mean_loss,
                        "train/loss_ema": running_avg_loss,
                        "train/ppl_ema": ppl,
                        "train/lr": lr,
                        "train/grad_global_norm": grad_global_norm if grad_global_norm is not None else 0.0,
                        "train/param_global_norm": param_global_norm,
                        "train/tokens_total": total_tokens_seen,
                        "train/pad_ratio": running_pad_ratio,
                        "train/grad_clipped": clip_flag,
                        "sys/step_time": step_time,
                        "sys/tokens_per_sec": tokens_per_sec,
                        "sys/gpu_mem_allocated_gb": gpu_mem_alloc,
                        "sys/gpu_mem_reserved_gb": gpu_mem_reserved,
                    }
                    log_dict.update(block_stats)
                    log_dict.update(ACTIVATION_STATS)
                    wandb.log(log_dict, step=global_step)

            ACTIVATION_STATS.clear()
            accumulated_loss = 0.0
            tokens_seen_this_step = 0

            if cfg.eval_interval and val_loader is not None and global_step % cfg.eval_interval == 0:
                val_loss, val_ppl = eval_lm(
                    model,
                    val_loader,
                    device,
                    max_batches=cfg.batch_size,
                    loss_fn=loss_fn,
                    structural=structural,
                    structural_is_causal=structural_is_causal,
                )
                if val_loss is not None:
                    print(f"[eval] step {global_step} val_loss {val_loss:.4f} val_ppl {val_ppl:.2f}")
                    if wandb.run is not None:
                        wandb.log(
                            {
                                "val/loss": val_loss,
                                "val/ppl": val_ppl,
                            },
                            step=global_step,
                        )

                if benchmarks is not None and tokenizer is not None:
                    for name, fn in benchmarks.items():
                        score = fn(model=model, tokenizer=tokenizer, device=device)
                        print(f"[bench] step {global_step} {name} {score:.3f}")
                        if wandb.run is not None:
                            wandb.log({f"bench/{name}": score}, step=global_step)

            if tokenizer is not None and gen_interval is not None and global_step % gen_interval == 0:
                prompts = gen_prompts or [
                    "What is the meaning of life?",
                    "The following is a story about a robot that learns to think:",
                    "In a recent scientific breakthrough, researchers discovered that",
                ]
                current_max_seq_len = batch["input_ids"].size(-1)

                print(f"[gen] step {global_step} ------------------------------")
                for p in prompts:
                    print(f"PROMPT: {repr(p)}")
                    sample = generate_text_with_kv_cache(
                        model=model,
                        tokenizer=tokenizer,
                        device=device,
                        prompt=p,
                        max_new_tokens=max_gen_tokens,
                        temperature=gen_temperature,
                        max_seq_len=current_max_seq_len,
                    )
                    print(sample)
                    print("-" * 80)
