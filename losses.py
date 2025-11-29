import torch
from torch.nn import functional as F


def combine_padding_and_structural(pad_mask: torch.Tensor | None, structural: torch.Tensor | None):
    if pad_mask is None and structural is None:
        return None

    mask = None

    # this is already done by the collate fxns, but, just to be certain, we do it again :)
    if pad_mask is not None:
        pad_mask = (pad_mask != 0).bool()  # [B, T]
        pad_mask = pad_mask[:, None, None, :]  # [B, 1, 1, T]

    # normalize structural mask to fit required shape(s)
    if structural is not None:
        if structural.dim() == 2:  # [T, T]
            structural = structural[None, None, :, :]  # [1, 1, T, T]
        # if it's already 4D, assume it's correct

    if pad_mask is not None and structural is not None:
        mask = pad_mask & structural
    elif structural is not None:
        mask = structural
    else:
        mask = pad_mask
    return mask


def lm_loss_from_batch(model, batch, device, structural=None, structural_is_causal=False):
    """
    ntp loss for a single batch
    """
    input_ids = batch["input_ids"].to(device)
    labels = batch["labels"].to(device)
    pad_mask = batch.get(
        "attention_mask", None
    )  # ensure that we never get an error if a new collate fxn doesn't care abt attn masks

    if pad_mask is not None:
        pad_mask = pad_mask.to(device)
    if structural is not None:
        structural = structural.to(device)

    attn_mask = combine_padding_and_structural(pad_mask, structural)
    is_causal = (
        not structural_is_causal
    )  # set to False if True, since we already baked in causality, to remove redundancy

    logits = model(input_ids, attn_mask=attn_mask, is_causal=is_causal)  # [B, T, vocab_size]
    B, T, V = logits.shape

    # pred token token t+1 at position t
    logits_shifted = logits[:, :-1, :].contiguous().view(-1, V)
    labels_shifted = labels[:, 1:].contiguous().view(-1)

    loss = F.cross_entropy(logits_shifted, labels_shifted, reduction="sum", ignore_index=-100)
    num_tokens = (labels_shifted != -100).sum().item()
    return loss, num_tokens


def lm_loss_from_doc_batch(model, batch, device, structural=None, structural_is_causal=False):
    """
    NTP loss when batch["input_ids"] is shaped [B, S_max, T]
    (docs -> segments), as produced by collate_docs_to_segments.
    """

    input_ids = batch["input_ids"].to(device)  # [B, S_max, T]
    labels = batch["labels"].to(device)  # [B, S_max, T]
    pad_mask = batch.get("attention_mask", None)  # [B, S_max, T] or None
    segment_mask = batch.get("segment_mask", None)  # [B, S_max] or None

    if pad_mask is not None:
        pad_mask = pad_mask.to(device)
    if segment_mask is not None:
        segment_mask = segment_mask.to(device)
    if structural is not None:
        structural = structural.to(device)

    B, S_max, T = input_ids.shape

    # flatten (B, S_max) -> (B * S_max)
    input_flat = input_ids.view(B * S_max, T)
    labels_flat = labels.view(B * S_max, T)
    pad_flat = pad_mask.view(B * S_max, T) if pad_mask is not None else None

    # use segment_mask to drop completely fake segments if you want
    if segment_mask is not None:
        seg_mask = segment_mask.view(B * S_max)  # [B * S_max]
        # keep only "real" segments
        input_flat = input_flat[seg_mask]
        labels_flat = labels_flat[seg_mask]
        if pad_flat is not None:
            pad_flat = pad_flat[seg_mask]

    # combine padding + structural mask just like in token-level training
    attn_mask = combine_padding_and_structural(pad_flat, structural)
    is_causal = not structural_is_causal

    # forward pass
    logits = model(input_flat, attn_mask=attn_mask, is_causal=is_causal)  # [B_eff, T, V]
    B_eff, T, V = logits.shape

    # shift by one -> predict token t+1 at position t
    logits_shifted = logits[:, :-1, :].contiguous().view(-1, V)
    labels_shifted = labels_flat[:, 1:].contiguous().view(-1)

    loss = F.cross_entropy(
        logits_shifted,
        labels_shifted,
        reduction="sum",
        ignore_index=-100,
    )
    num_tokens = (labels_shifted != -100).sum().item()
    return loss, num_tokens
