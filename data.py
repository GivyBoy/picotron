import random

import torch
from torch.utils.data import IterableDataset, get_worker_info, DataLoader

import datasets


class FinewebRawDataset(IterableDataset):
    """
    streaming wrapper over fineweb
    """

    def __init__(
        self, config_name: str = "sample-10BT", split: str = "train", hf_streaming: bool = True, **load_kwargs
    ):
        super().__init__()

        self.config_name = config_name
        self.split = split
        self.hf_streaming = hf_streaming
        self.load_kwargs = load_kwargs

    def _get_hf_iter(self):
        "create newly streamed dataset over fineweb"
        ds = datasets.load_dataset(
            path="HuggingFaceFW/fineweb",
            name=self.config_name,
            split=self.split,
            streaming=self.hf_streaming,
            **self.load_kwargs,
        )
        return iter(ds)

    def __iter__(self):
        worker_info = get_worker_info()
        hf_iter = self._get_hf_iter()
        if worker_info is None:
            # single process, so yield directly
            for sample in hf_iter:
                yield sample
        else:
            worker_id = worker_info.id
            num_workers = worker_info.num_workers
            # simple sharding: each worker takes every k-th elem
            for idx, sample in enumerate(hf_iter):
                if idx % num_workers == worker_id:
                    yield sample


class DataExtractor:
    """
    generic raw -> token_ids extractor
    """

    def __init__(self, tokenizer, text_key: str, add_doc_start: bool = True, min_tokens: int = 1, template=None):
        self.tokenizer = tokenizer
        self.text_key = text_key
        self.add_doc_start = add_doc_start
        self.min_tokens = min_tokens
        self.template = template

        # get token ids for bos and eos tokens
        self.doc_start_id = self.tokenizer.convert_tokens_to_ids("<doc_start>") if add_doc_start else None
        self.doc_end_id = self.tokenizer.convert_tokens_to_ids("<doc_end>")

    def __call__(self, raw_example):
        if self.template is not None:
            text = self.template(raw_example)  # use template to do the fancy stuff you want/need to do
        else:
            text = raw_example[self.text_key]

        encoded = self.tokenizer(text, add_special_tokens=False)
        ids = list(encoded["input_ids"])
        if len(ids) < self.min_tokens:
            return []

        if self.doc_start_id is not None:
            ids = [self.doc_start_id] + ids
        ids = ids + [self.doc_end_id]
        return ids


class TokenizedDataset(IterableDataset):
    def __init__(self, raw_dataset: FinewebRawDataset, extractor: DataExtractor):
        super().__init__()

        self.raw_dataset = raw_dataset
        self.extractor = extractor

    def __iter__(self):
        for raw in self.raw_dataset:
            token_ids = self.extractor(raw)
            # skip very short / filtered-out examples
            if not token_ids:
                continue
            yield token_ids


class LengthFilteredTokenizedDataset(IterableDataset):
    def __init__(
        self,
        raw_dataset: FinewebRawDataset,
        extractor: DataExtractor,
        seq_len: int,
        max_segments_per_doc: int | None = None,
    ):
        super().__init__()
        self.raw_dataset = raw_dataset
        self.extractor = extractor
        self.seq_len = seq_len
        self.max_segments_per_doc = max_segments_per_doc

    def __iter__(self):
        max_tokens = None
        if self.max_segments_per_doc is not None:
            max_tokens = self.max_segments_per_doc * self.seq_len

        for raw in self.raw_dataset:
            token_ids = self.extractor(raw)
            if not token_ids:
                continue

            # length filter: drop very long docs
            if max_tokens is not None and len(token_ids) > max_tokens:
                # skip this doc
                continue

            yield token_ids


class ChunkedSequenceDataset(IterableDataset):
    def __init__(self, tokenized_dataset: IterableDataset, seq_len: int, drop_remainder: bool = True):
        super().__init__()

        self.tokenized_dataset = tokenized_dataset
        self.seq_len = seq_len
        self.drop_remainder = drop_remainder

    def __iter__(self):
        buffer = []

        for tokens in self.tokenized_dataset:
            if isinstance(tokens, torch.Tensor):
                tokens = tokens.tolist()
            buffer.extend(tokens)

            while len(buffer) >= self.seq_len:
                chunk = buffer[: self.seq_len]
                buffer = buffer[self.seq_len :]

                yield torch.tensor(chunk, dtype=torch.long)
        # end of stream
        if not self.drop_remainder and len(buffer) > 0:
            yield torch.tensor(buffer, dtype=torch.long)


class DocChunkedSequenceDataset(IterableDataset):
    def __init__(self, tokenized_dataset: IterableDataset, seq_len: int, drop_remainder: bool = False):
        super().__init__()

        self.tokenized_dataset = tokenized_dataset
        self.seq_len = seq_len
        self.drop_remainder = drop_remainder

    def __iter__(self):
        for tokens in self.tokenized_dataset:
            if isinstance(tokens, torch.Tensor):
                tokens = tokens.tolist()

            n = len(tokens)
            if n == 0:
                continue

            start = 0
            while start + self.seq_len <= n:
                chunk = tokens[start : start + self.seq_len]
                yield torch.tensor(chunk, dtype=torch.long)
                start += self.seq_len

            # handle leftover tokens from doc
            if not self.drop_remainder and start < n:
                yield torch.tensor(tokens[start:n], dtype=torch.long)


def prepare_tokenizer_for_docs(tokenizer):
    # ensure <doc_start> and <doc_end> exist
    special_tokens = {"additional_special_tokens": []}
    vocab = tokenizer.get_vocab()

    if "<doc_start>" not in vocab:
        special_tokens["additional_special_tokens"].append("<doc_start>")
    if "<doc_end>" not in vocab:
        special_tokens["additional_special_tokens"].append("<doc_end>")
    if "<pad>" not in vocab:
        special_tokens["additional_special_tokens"].append("<pad>")

    if special_tokens["additional_special_tokens"]:
        tokenizer.add_special_tokens(special_tokens)

    doc_start_id = tokenizer.convert_tokens_to_ids("<doc_start>")
    doc_end_id = tokenizer.convert_tokens_to_ids("<doc_end>")
    pad_id = tokenizer.convert_tokens_to_ids("<pad>")

    # if tokenizer has no eos_token yet, use <doc_end> as EOS
    if tokenizer.eos_token_id is None:
        tokenizer.eos_token = "<doc_end>"
        tokenizer.eos_token_id = doc_end_id

    return tokenizer, doc_start_id, doc_end_id, pad_id


class BufferedSuffleDataset(IterableDataset):
    def __init__(self, dataset: IterableDataset, buffer_size: int = 256, seed: int = 17):
        super().__init__()
        assert buffer_size > 0

        self.dataset = dataset
        self.buffer_size = buffer_size
        self.seed = seed

    def __iter__(self):
        worker_info = get_worker_info()

        if worker_info is None:
            rng = random.Random(self.seed)
        else:
            rng = random.Random(self.seed + worker_info.id)

        buffer = []

        # fill buffer then randomly emit
        for example in self.dataset:
            buffer.append(example)

            if len(buffer) >= self.buffer_size:
                idx = rng.randrange(len(buffer))
                yield buffer.pop(idx)

        # flush remaining examples at random
        while buffer:
            idx = rng.randrange(len(buffer))
            yield buffer.pop(idx)


def collate_lm_padded(batch, pad_token_id: int, max_seq_len: int | None):
    # each batch is a list of 1D tensors, whose lengths should all be <= max_seq_len but a check is done
    # to ensure that this invariant isn't violated
    lengths = [x.size(0) for x in batch]
    # print(lengths)
    max_len_in_batch = max(lengths)
    if max_seq_len is None:
        max_len = max_len_in_batch
    else:
        max_len = min(max_seq_len, max_len_in_batch)
    batch_size = len(batch)

    input_ids = batch[0].new_full((batch_size, max_len), pad_token_id)
    attn_mask = batch[0].new_zeros((batch_size, max_len), dtype=torch.bool)

    for i, seq in enumerate(batch):
        L = min(seq.size(0), max_len)
        input_ids[i, :L] = seq[:L]
        attn_mask[i, :L] = True

    labels = input_ids.clone()
    labels[input_ids == pad_token_id] = -100
    return {"input_ids": input_ids, "labels": labels, "attn_mask": attn_mask}


def collate_docs_to_segments(
    batch_docs,
    seq_len: int,
    pad_token_id: int,
):
    # turn everything into plain lists for easy slicing
    doc_tokens = []
    for doc in batch_docs:
        if isinstance(doc, torch.Tensor):
            doc_tokens.append(doc.tolist())
        else:
            doc_tokens.append(list(doc))

    B = len(doc_tokens)
    T = seq_len

    # split each doc into segments of length T, padding last segment if needed
    all_segments = []  # outer over docs, inner over segments
    num_segments = []  # number of segments per doc

    for tokens in doc_tokens:
        segments_for_doc = []
        n = len(tokens)
        start = 0
        while start < n:
            seg = tokens[start : start + T]
            if len(seg) < T:
                # pad within doc to keep doc_end in the last chunk
                seg = seg + [pad_token_id] * (T - len(seg))
            segments_for_doc.append(seg)
            start += T

        all_segments.append(segments_for_doc)
        num_segments.append(len(segments_for_doc))

    S_max = max(num_segments)

    # allocate tensors
    input_ids = torch.full((B, S_max, T), pad_token_id, dtype=torch.long)
    attention_mask = torch.zeros((B, S_max, T), dtype=torch.bool)
    labels = torch.full((B, S_max, T), -100, dtype=torch.long)  # -100 = ignore_index
    segment_mask = torch.zeros((B, S_max), dtype=torch.bool)

    # fill in real segments
    for i, segments_for_doc in enumerate(all_segments):
        for s, seg in enumerate(segments_for_doc):
            input_ids[i, s] = torch.tensor(seg, dtype=torch.long)
            seg_t = torch.tensor(seg, dtype=torch.long)
            non_pad = seg_t != pad_token_id

            attention_mask[i, s, non_pad] = True
            labels[i, s, non_pad] = seg_t[non_pad]
            segment_mask[i, s] = True

    return {
        "input_ids": input_ids,  # [B, S_max, T]
        "labels": labels,  # [B, S_max, T]
        "attention_mask": attention_mask,
        "segment_mask": segment_mask,  # [B, S_max]
    }


def collate_lm_fixed_length(batch):
    input_ids = torch.stack(batch, dim=0)  # [B, seq_len]
    attention_mask = torch.ones_like(input_ids, dtype=torch.bool)
    labels = input_ids.clone()  # shift handled in loss

    return {
        "input_ids": input_ids,
        "labels": labels,
        "attention_mask": attention_mask,
    }


def get_pretraining_dataloader(
    collate_fn,
    raw_dataset: FinewebRawDataset,
    extractor: DataExtractor,
    buffer_size: int,
    seq_len: int,
    batch_size: int,
    num_workers: int,
    pin_memory: bool = True,
    seed: int = 17,
    shuffle_before_chunk: bool = True,
    drop_remainder: bool = False,
):
    tokenized = TokenizedDataset(raw_dataset=raw_dataset, extractor=extractor)

    if shuffle_before_chunk:
        shuffled_ds = BufferedSuffleDataset(dataset=tokenized, buffer_size=buffer_size, seed=seed)
        chunked_shuffled_ds = ChunkedSequenceDataset(
            tokenized_dataset=shuffled_ds, seq_len=seq_len, drop_remainder=drop_remainder
        )
        return DataLoader(
            dataset=chunked_shuffled_ds,
            batch_size=batch_size,
            num_workers=num_workers,
            collate_fn=collate_fn,
            pin_memory=pin_memory,
        )
    else:
        chunked_ds = ChunkedSequenceDataset(tokenized_dataset=tokenized, seq_len=seq_len, drop_remainder=drop_remainder)
        shuffled_chunked_ds = BufferedSuffleDataset(dataset=chunked_ds, buffer_size=buffer_size, seed=seed)
        return DataLoader(
            dataset=shuffled_chunked_ds,
            batch_size=batch_size,
            num_workers=num_workers,
            collate_fn=collate_fn,
            pin_memory=pin_memory,
        )


def get_pretraining_dataloader(
    collate_fn,
    raw_dataset: FinewebRawDataset,
    extractor: DataExtractor,
    buffer_size: int,
    seq_len: int,
    batch_size: int,
    num_workers: int,
    pin_memory: bool = True,
    seed: int = 17,
    shuffle_before_chunk: bool = True,
    drop_remainder: bool = False,
):
    tokenized = TokenizedDataset(raw_dataset=raw_dataset, extractor=extractor)

    if shuffle_before_chunk:
        shuffled_ds = BufferedSuffleDataset(dataset=tokenized, buffer_size=buffer_size, seed=seed)
        chunked_shuffled_ds = ChunkedSequenceDataset(
            tokenized_dataset=shuffled_ds, seq_len=seq_len, drop_remainder=drop_remainder
        )
        return DataLoader(
            dataset=chunked_shuffled_ds,
            batch_size=batch_size,
            num_workers=num_workers,
            collate_fn=collate_fn,
            pin_memory=pin_memory,
        )
    else:
        chunked_ds = ChunkedSequenceDataset(tokenized_dataset=tokenized, seq_len=seq_len, drop_remainder=drop_remainder)
        shuffled_chunked_ds = BufferedSuffleDataset(dataset=chunked_ds, buffer_size=buffer_size, seed=seed)
        return DataLoader(
            dataset=shuffled_chunked_ds,
            batch_size=batch_size,
            num_workers=num_workers,
            collate_fn=collate_fn,
            pin_memory=pin_memory,
        )


def get_doc_level_pretraining_dataset(
    collate_fn,
    raw_dataset: FinewebRawDataset,
    extractor: DataExtractor,
    buffer_size: int,
    batch_size: int,
    num_workers: int,
    max_seq_len: int,
    max_segments_per_doc: int,
    pin_memory: bool = True,
    seed: int = 17,
):
    tokenized = LengthFilteredTokenizedDataset(
        raw_dataset=raw_dataset, extractor=extractor, seq_len=max_seq_len, max_segments_per_doc=max_segments_per_doc
    )
    shuffled_ds = BufferedSuffleDataset(dataset=tokenized, buffer_size=buffer_size, seed=seed)
    return DataLoader(
        dataset=shuffled_ds,
        batch_size=batch_size,
        num_workers=num_workers,
        collate_fn=collate_fn,
        pin_memory=pin_memory,
    )


def make_collate_lm_padded(pad_token_id, max_seq_len):
    def collate(batch):
        return collate_docs_to_segments(batch, seq_len=max_seq_len, pad_token_id=pad_token_id)

    return collate
