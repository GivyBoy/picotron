import math
import torch
from torch.nn import functional as F

import datasets
from torch.amp import autocast
from losses import lm_loss_from_batch


@torch.no_grad()
def eval_lm(
    model,
    dataloader,
    device,
    max_batches: int | None = None,
    loss_fn=lm_loss_from_batch,
    structural=None,
    structural_is_causal=False,
):
    model.eval()
    total_loss = 0.0
    total_tokens = 0

    for i, batch in enumerate(dataloader):
        if max_batches is not None and i >= max_batches:
            break
        with autocast(device_type=device.type, dtype=torch.float16):
            loss, num_tokens = loss_fn(
                model, batch, device, structural=structural, structural_is_causal=structural_is_causal
            )
        total_loss += loss.item()
        total_tokens += num_tokens

    if total_tokens == 0:
        return None, None

    avg_loss = total_loss / total_tokens  # per-token nll
    ppl = math.exp(avg_loss)
    return avg_loss, ppl


@torch.no_grad()
def mc_option_logprob(
    model,
    tokenizer,
    device,
    context: str,
    option: str,
    max_seq_len: int = 512,
) -> float:
    """
    log p(option | context) under the lm
    """

    ctx_ids = tokenizer(context, add_special_tokens=False)["input_ids"]
    full_ids = tokenizer(context + " " + option, add_special_tokens=False)["input_ids"]

    ctx_len = len(ctx_ids)
    full_len = len(full_ids)

    if full_len > max_seq_len:
        overflow = full_len - max_seq_len
        full_ids = full_ids[overflow:]
        ctx_len = max(1, ctx_len - overflow)
        full_len = len(full_ids)

    input_ids = torch.tensor(full_ids, dtype=torch.long, device=device).unsqueeze(0)
    logits = model(input_ids, attn_mask=None, is_causal=True)

    shift_logits = logits[:, :-1, :]
    shift_labels = input_ids[:, 1:]

    log_probs = F.log_softmax(shift_logits, dim=-1)
    token_logprobs = log_probs.gather(dim=-1, index=shift_labels.unsqueeze(-1)).squeeze(-1)

    start_idx = max(0, ctx_len - 1)
    option_logprob = token_logprobs[:, start_idx:].sum(dim=1)
    return option_logprob.item()


@torch.no_grad()
def evaluate_hellaswag(
    model,
    tokenizer,
    device,
    split: str = "validation",
    max_examples: int | None = 1000,
    max_seq_len: int = 512,
) -> float:
    """
    basic hellaswag eval, multiple choice
    """
    ds = datasets.load_dataset("Rowan/hellaswag", split=split)

    model.eval()
    n_correct = 0
    n_total = 0

    for i, ex in enumerate(ds):
        if max_examples is not None and i >= max_examples:
            break

        ctx = ex["ctx"]
        endings = ex["endings"]
        gold = int(ex["label"])

        option_scores = []
        for opt in endings:
            lp = mc_option_logprob(
                model=model,
                tokenizer=tokenizer,
                device=device,
                context=ctx,
                option=opt,
                max_seq_len=max_seq_len,
            )
            option_scores.append(lp)

        pred = int(torch.tensor(option_scores).argmax().item())
        if pred == gold:
            n_correct += 1
        n_total += 1

    acc = n_correct / max(1, n_total)
    return acc


@torch.no_grad()
def evaluate_gpqa(
    model,
    tokenizer,
    device,
    split: str = "test",
    max_examples: int | None = None,
    max_seq_len: int = 512,
) -> float:
    """
    basic gpqa eval, multiple choice
    """
    ds = datasets.load_dataset("casimiir/gpqa", split=split)

    model.eval()
    n_correct = 0
    n_total = 0

    for i, ex in enumerate(ds):
        if max_examples is not None and i >= max_examples:
            break

        stem = ex["question"]
        options = ex["choices"]
        letter = ex["answer"]
        gold_idx = ord(letter) - ord("A")

        option_scores = []
        for opt in options:
            lp = mc_option_logprob(
                model=model,
                tokenizer=tokenizer,
                device=device,
                context=stem,
                option=opt,
                max_seq_len=max_seq_len,
            )
            option_scores.append(lp)

        pred = int(torch.tensor(option_scores).argmax().item())
        if pred == gold_idx:
            n_correct += 1
        n_total += 1

    acc = n_correct / max(1, n_total)
    return acc


@torch.no_grad()
def generate_text_with_kv_cache(
    model,
    tokenizer,
    device,
    prompt: str,
    max_new_tokens: int = 64,
    temperature: float = 1.0,
    top_k: int | None = 50,
    max_seq_len: int = 1024,
):
    """
    incremental generation with kv cache
    """
    was_training = model.training
    model.eval()

    input_ids = tokenizer(prompt, return_tensors="pt")["input_ids"].to(device)
    B, T = input_ids.shape

    if T > max_seq_len:
        input_ids = input_ids[:, -max_seq_len:]
        T = max_seq_len

    logits, past_kv = model(input_ids, attn_mask=None, is_causal=True, past_kv=None, use_cache=True)

    for _ in range(max_new_tokens):
        last_token = input_ids[:, -1:]

        logits, past_kv = model(last_token, attn_mask=None, is_causal=False, past_kv=past_kv, use_cache=True)
        logits = logits[:, -1, :]

        if temperature != 1.0:
            logits = logits / temperature

        if top_k is not None:
            values, _ = torch.topk(logits, k=top_k)
            min_values = values[:, -1, None]
            logits = torch.where(
                logits < min_values,
                torch.full_like(logits, -float("inf")),
                logits,
            )

        probs = torch.softmax(logits, dim=-1)
        next_token = torch.multinomial(probs, num_samples=1)

        input_ids = torch.cat([input_ids, next_token], dim=1)
        if input_ids.size(1) > max_seq_len:
            input_ids = input_ids[:, -max_seq_len:]

    text = tokenizer.decode(input_ids[0].tolist(), skip_special_tokens=False)

    if was_training:
        model.train()

    return text
