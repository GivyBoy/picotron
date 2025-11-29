import math
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F


@dataclass
class transformer_config:
    model_name: str = "custom"  # for book-keeping and naming wandb runs

    # core model dims
    vocab_size: int = 20_000
    d_model: int = 4096
    n_layers: int = 32
    n_heads: int = 32
    n_kv_heads: int = 4
    expansion_factor: int = 4
    max_seq_len: int = 1024

    # architecture knobs
    norm_type: str = "rms_norm"  # "rms_norm" or "layer_norm"
    ffn_type: str = "swiglu"  # "relu", "gelu", "glu", "geglu", "swiglu"
    pos_encoding: str = "rope"  # "rope", "sin", "learned", "none"
    rope_base: float = 10_000.0  # reope theta base

    # attn stuff
    qk_norm_type: str = "rms_norm"  # "none", "rms_norm" or "l2"
    attn_impl: str = "sdpa"
    attn_dropout: float = 0.0

    # others
    tie_emb: bool = True

    @classmethod
    def llama2_7b(cls, vocab_size, max_seq_len):
        return cls(
            model_name="llama2_7b",
            vocab_size=vocab_size,
            d_model=4096,
            n_layers=32,
            n_heads=32,
            n_kv_heads=32,  # mha, no mqa or gqa
            expansion_factor=4,
            max_seq_len=max_seq_len,
            norm_type="rms_norm",
            ffn_type="swiglu",
            pos_encoding="rope",
            rope_base=10_000.0,
            qk_norm_type="rms_norm",
            attn_impl="sdpa",
            attn_dropout=0.0,
            tie_emb=True,
        )


def make_causal_mask(T: int, device=None, dtype=torch.bool):
    return torch.ones((T, T), device=device, dtype=dtype).tril()


def make_sliding_window_mask(T: int, window_size: int, device=None, dtype=torch.bool):
    idx = torch.arange(T, device=device)
    i = idx[:, None]
    j = idx[None, :]
    diff = i - j
    # j <= i (causal) and (i-j) < window_size
    mask = (diff >= 0) & (diff < window_size)
    return mask.to(dtype)


class layer_norm(nn.Module):
    def __init__(self, d_model: int, eps: float = 1e-9):
        super().__init__()

        self.gamma = nn.Parameter(torch.ones((d_model,)))
        self.beta = nn.Parameter(torch.zeros((d_model,)))
        self.eps = eps

    def forward(self, x):
        x_mu = x.mean(dim=-1, keepdim=True)
        x_std = x.std(dim=-1, keepdim=True, unbiased=False)

        return self.gamma * ((x - x_mu) / (x_std + self.eps)) + self.beta


class rms_norm(nn.Module):
    def __init__(self, d_model, eps: float = 1e-9):
        super().__init__()

        self.eps = eps
        self.gamma = nn.Parameter(torch.ones(d_model))  # gamma

    def forward(self, x):
        rms = x.pow(2).mean(dim=-1, keepdims=True)
        inv_rms = torch.rsqrt(rms + self.eps)
        return self.gamma * (x * inv_rms)


def make_norm(norm_type: str, d_model: int):
    if norm_type.lower() == "layer_norm":
        return layer_norm(d_model)
    else:
        return rms_norm(d_model)


class qk_norm(nn.Module):
    def __init__(self, dim, eps: float = 1e-9, norm_type: str = "rms_norm", learned_scale: bool = True):
        super().__init__()

        self.eps = eps
        self.norm_type = norm_type
        self.gamma = nn.Parameter(torch.ones(dim)) if learned_scale else None

    def forward(self, x):
        if self.norm_type == "rms_norm":
            rms = x.pow(2).mean(dim=-1, keepdims=True)
            x_hat = x * torch.rsqrt(rms + self.eps)
        else:
            l2 = x.pow(2).sum(dim=-1, keepdims=True).sqrt()
            x_hat = x / (l2 + self.eps)

        if self.gamma is not None:
            x_hat = x_hat * self.gamma  # broadcast gamma over the last dim

        return x_hat


class sinusoidal_positional_encoding(nn.Module):
    def __init__(self, d_model, max_len):
        super().__init__()

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)  # [max_len, 1]
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10_000.0) / d_model))  # [d_model/2]

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        self.register_buffer("pe", pe)

    def forward(self, x):
        B, T, _ = x.shape
        return x + self.pe[None, :T, :]  # broadcast over batch


class learned_positional_encoding(nn.Module):
    def __init__(self, max_len, d_model):
        super().__init__()

        self.pos_emb = nn.Embedding(max_len, d_model)

    def forward(self, x):
        B, T, _ = x.shape
        positions = torch.arange(T, device=x.device).unsqueeze(0).expand(B, T)  # [B, T]
        return x + self.pos_emb(positions)


class rope(nn.Module):
    """
    "rotate your vectors by an angle that depends on the token position"

    rope:
        1. take each query/key vector in the attn layer
        2. view each pair of dims as a 2D plane
        3. for each token @ pos t, rotate that 2D vector by an angle theta_{t,d} that depends on:
            a. position @ t
            b. frequency tied to the dim idx d

    key idea: if you rotate queries and keys by angles that depnds on their positions, the dot prod between them
    encodes relative positions (difference between angles), even though the transform is purely multiplicative
    """

    def __init__(self, dim, base=10_000.0):
        super().__init__()

        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer("inv_freq", inv_freq)  # [dim/2]

    def forward(self, seq_len: int, offset: int = 0, device=None):
        if device is None:
            device = self.inv_freq.device
        t = torch.arange(offset, offset + seq_len, device=device, dtype=self.inv_freq.dtype)  # [T]
        freqs = torch.einsum("i,j->ij", t, self.inv_freq)  # [T, dim/2]
        emb = freqs.repeat_interleave(2, dim=-1)  # [T, dim]
        cos = emb.cos()[None, None, :, :]  # [1, 1, T, dim]
        sin = emb.sin()[None, None, :, :]
        return cos, sin


def rotate_half(x):
    x_1 = x[..., 0::2]  # even dims
    x_2 = x[..., 1::2]  # odd dims
    out = torch.stack((-x_2, x_1), dim=-1)  # [..., dim/2, 2] - for each even and odd pair, build [-x_odd, x_even]
    return out.reshape_as(x)


def apply_rotary_pos_emb(x, cos, sin):
    return (x * cos) + (rotate_half(x) * sin)


class mha(nn.Module):
    """
    H_q: number of query heads
    H_{kv}: number of kv heads
    d_h: d_model / H_q

    mha -> H_q == H_{kv}, ie each query head has its own kv head
    gqa -> H_q > H_{kv} and H_q % H_{kv} == 0, ie multiple query heads share one kv head
    mqa -> H_{kv} = 1, ie all query heads share one kv head

    kv projects and kv cache scale as O(B*T*H_{kv}*d_h)
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_kv_heads: int | None = None,
        use_rope: bool = True,
        qk_norm_type: str = "rms_norm",
        attn_impl: str = "sdpa",  # "sdpa" or "math",
        attn_dropout: float = 0.0,
        rope_base: float = 10_000.0,
    ):
        super().__init__()
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads or n_heads
        assert d_model % n_heads == 0, f"model dimension must be divisible by n_head. {d_model=} | {n_heads=}"
        assert (
            n_heads % n_kv_heads == 0
        ), f"number of heads must be divisble by the number of kv heads. {n_heads=} | {n_kv_heads=}"
        self.head_dim = d_model // n_heads

        self.q_dim = self.head_dim * n_heads
        self.kv_dim = self.n_kv_heads * self.head_dim

        self.w_qkv = nn.Linear(
            d_model, d_model + 2 * self.kv_dim
        )  # faster way of getting qkv, since it's one big matmul as opposed to 3 separate ones
        self.w_o = nn.Linear(d_model, d_model)

        self.use_rope = use_rope
        if use_rope:
            self.rotary_embed = rope(self.head_dim, base=rope_base)

        if qk_norm_type.lower() == "none":
            self.q_norm = None
            self.k_norm = None
        else:
            # separate scale params for q and k
            self.q_norm = qk_norm(self.head_dim, norm_type=qk_norm_type)
            self.k_norm = qk_norm(self.head_dim, norm_type=qk_norm_type)

        assert attn_impl in ("sdpa", "math")
        self.attn_impl = attn_impl
        self.attn_dropout = attn_dropout

    def forward(
        self,
        x: torch.Tensor,
        attn_mask: torch.Tensor | None,
        is_causal: bool = True,
        past_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        use_cache: bool = False,
    ):
        """
        x: [B, T_new, d_model]
        past_kv: (k_past, v_past) each [B, n_kv_heads, T_past, head_dim]
        when use_cache=True, returns (proj, present_kv).
        """
        B, T, d_model = x.shape

        qkv = self.w_qkv(x)
        q, k, v = torch.split(tensor=qkv, split_size_or_sections=[self.q_dim, self.kv_dim, self.kv_dim], dim=-1)

        # get multiple heads
        q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)  # [B, n_heads, T, head_dim]
        k = k.view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)  # [B, n_kv_heads, T, head_dim]
        v = v.view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)

        past_len = 0
        if past_kv is not None:
            k_past, v_past = past_kv
            past_len = k_past.size(-2)

        if self.use_rope:
            cos, sin = self.rotary_embed(T, offset=past_len, device=x.device)
            q = apply_rotary_pos_emb(q, cos, sin)
            k = apply_rotary_pos_emb(k, cos, sin)

        if self.q_norm is not None and self.k_norm is not None:
            q = self.q_norm(q)
            k = self.k_norm(k)

        if past_kv is not None:
            k = torch.cat([k_past, k], dim=-2)
            v = torch.cat([v_past, v], dim=-2)

        present_kv = (k, v) if use_cache else (None, None)

        # gqa/mqa -> replicate kv across groups of heads
        if self.n_kv_heads != self.n_heads:
            groups = self.n_heads // self.n_kv_heads
            k_attn = k.repeat_interleave(groups, dim=1)
            v_attn = v.repeat_interleave(groups, dim=1)
        else:
            k_attn = k
            v_attn = v

        L = q.size(-2)
        S = k_attn.size(-2)

        mask = None

        if attn_mask is not None:
            if attn_mask.dtype in (torch.int64, torch.int32, torch.int16, torch.int8):
                attn_mask = attn_mask != 0  # make it boolean

            if attn_mask.dim() == 2:
                if attn_mask.size(0) == B and attn_mask.size(1) == S:  # [B, S] -> padding
                    mask = attn_mask[:, None, None, :]  # [B, 1, 1, S]
                elif attn_mask.size(0) == S and attn_mask.size(1) == S:  # [S, S] -> structural
                    mask = attn_mask[None, None, :, :]  # [1, 1, S, S]
                else:
                    raise ValueError(f"unexpected 2D mask shape {attn_mask.shape=} for {B=}, {S=}")

            elif attn_mask.dim() == 4:
                mask = attn_mask  # assume if it's already the correct shape, you know what you're doing
            else:
                raise ValueError(f"att_mask must be 2D or 4D, but got {attn_mask.shape}")

        if self.attn_impl == "sdpa":
            dropout_p = self.attn_dropout if self.training else 0.0
            out = F.scaled_dot_product_attention(
                q, k_attn, v_attn, attn_mask=mask, dropout_p=dropout_p, is_causal=is_causal
            )

        else:
            # queries and keys interact, creating scores defining said interaction
            # for the scores matrix, each row corresponds to a query token, while each col corresponds to a key token
            # q_i \dot k_j / sqrt(d_k)
            # scores_{ij} -> score for query i and key j, ie "how much query i likes key j". a higher score means tokens are more aligned
            scores = q @ k_attn.transpose(-2, -1) / self.head_dim**0.5

            if is_causal:
                causal = torch.ones(L, S, device=x.device, dtype=torch.bool).tril()
                scores = scores.masked_fill(~causal[None, None, :, :], float("-inf"))
            if mask is not None:
                scores = scores.masked_fill(~mask, float("-inf"))
            attn = torch.softmax(scores, dim=-1)
            out = attn @ v_attn

        # merge heads
        out = out.transpose(1, 2).contiguous().view(B, L, d_model)
        proj = self.w_o(out)
        return proj, present_kv


class ffn(nn.Module):
    def __init__(self, d_model, expansion_factor: int):
        super().__init__()

        self.w_1 = nn.Linear(d_model, d_model * expansion_factor)
        self.w_2 = nn.Linear(d_model * expansion_factor, d_model)

        self.activation = nn.GELU()

    def forward(self, x):
        return self.w_2(self.activation(self.w_1(x)))


class glu(nn.Module):
    def __init__(self, d_model, expansion_factor, ffn_type: str = "gelu"):
        super().__init__()

        self.ffn_type = ffn_type

        d_hidden = d_model * expansion_factor

        if ffn_type.lower() in ["relu", "gelu"]:
            self.w_1 = nn.Linear(d_model, d_hidden)
            self.w_2 = nn.Linear(d_hidden, d_model)

            if ffn_type == "relu":
                self.activation = nn.ReLU()
            else:
                self.activation = nn.GELU()

        elif ffn_type.lower() in ["glu", "geglu", "swiglu"]:
            # glu style - project to 2*d_hidden, then split
            self.w_1 = nn.Linear(d_model, 2 * d_hidden)
            self.w_2 = nn.Linear(d_hidden, d_model)

    def forward(self, x):
        if self.ffn_type in ["relu", "gelu"]:
            return self.w_2(self.activation(self.w_1(x)))

        # glu style
        x_proj = self.w_1(x)  # [B, T, 2*d_hidden]
        x_v, x_g = x_proj.chunk(2, dim=-1)

        if self.ffn_type == "glu":
            # value *  sigmoid(gate)
            gated = x_v * torch.sigmoid(x_g)
        elif self.ffn_type == "geglu":
            # gelu(value) * gate
            gated = nn.functional.gelu(x_v) * x_g
        elif self.ffn_type == "swiglu":
            # swish(value) * gate, swish(x) = x * sigmoid(x)
            gated = x_v * torch.sigmoid(x_v) * x_g
        else:
            raise RuntimeError(f"invalid ffn_type chosen {self.ffn_type}")
        return self.w_2(gated)


class block(nn.Module):
    def __init__(
        self,
        d_model,
        n_heads,
        expansion_factor,
        ffn_type,
        norm_type: str,
        n_kv_heads: int | None = None,
        use_rope=True,
        qk_norm_type: str = "rms_norm",
        attn_impl: str = "sdpa",
        attn_dropout: float = 0.0,
        rope_base: float = 10_000.0,
    ):
        super().__init__()

        self.ln_1 = make_norm(norm_type, d_model)
        self.ln_2 = make_norm(norm_type, d_model)
        self.attn = mha(
            d_model,
            n_heads,
            n_kv_heads,
            use_rope=use_rope,
            qk_norm_type=qk_norm_type,
            attn_impl=attn_impl,
            attn_dropout=attn_dropout,
            rope_base=rope_base,
        )
        # self.ffn = ffn(d_model, expansion_factor=expansion_factor)
        self.ffn = glu(d_model, expansion_factor, ffn_type)

    def forward(
        self,
        x,
        attn_mask=None,
        is_causal: bool = True,
        past_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        use_cache: bool = False,
    ):
        attn_out, present_kv = self.attn(
            self.ln_1(x), attn_mask=attn_mask, is_causal=is_causal, past_kv=past_kv, use_cache=use_cache
        )
        attn_out = x + attn_out
        ffn_out = attn_out + self.ffn(self.ln_2(attn_out))
        return ffn_out, present_kv


class transformer(nn.Module):
    def __init__(
        self,
        config: transformer_config,
        use_rope: bool,
    ):
        super().__init__()

        self.token_emb = nn.Embedding(config.vocab_size, config.d_model)

        if config.pos_encoding == "sin":
            self.pos_enc = sinusoidal_positional_encoding(config.d_model, config.max_seq_len)
        elif config.pos_encoding == "learned":
            self.pos_enc = learned_positional_encoding(config.max_seq_len, config.d_model)
        else:
            self.pos_enc = nn.Identity()

        self.blocks = nn.ModuleList(
            [
                block(
                    config.d_model,
                    config.n_heads,
                    config.expansion_factor,
                    config.ffn_type,
                    config.norm_type,
                    config.n_kv_heads,
                    use_rope,
                    config.qk_norm_type,
                    config.attn_impl,
                    config.attn_dropout,
                )
                for _ in range(config.n_layers)
            ]
        )

        self.ln_f = make_norm(config.norm_type, config.d_model)
        self.head = nn.Linear(config.d_model, config.vocab_size)
        if config.tie_emb:
            # nn.Linear stores its weights as (out, in), while nn.Embedding stores them as (in, out)
            # as a result, they both have the same shape, which makes the line below possible
            self.head.weight = self.token_emb.weight

        print(f"number of trainable params: {sum([p.numel() for p in self.parameters() if p.requires_grad])}")

    def forward(
        self,
        token_idx,
        attn_mask=None,
        is_causal: bool = True,
        past_kv: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
        use_cache: bool = False,
    ):
        # token_idx: [B, T] -> int64
        x = self.token_emb(token_idx)
        x = self.pos_enc(x)

        new_past = [] if use_cache else None

        for layer_idx, blk in enumerate(self.blocks):
            layer_past = None
            if past_kv is not None:
                layer_past = past_kv[layer_idx]
            x, present_kv = blk(
                x,
                attn_mask=attn_mask,
                is_causal=is_causal,
                past_kv=layer_past,
                use_cache=use_cache,
            )
            if use_cache:
                new_past.append(present_kv)
        x = self.ln_f(x)
        logits = self.head(x)
        if use_cache:
            return logits, new_past
        return logits


# extra stats for tracking
ACTIVATION_STATS: dict[str, float] = {}


def register_activation_hooks(model: nn.Module):
    # per-block activation rms
    for name, m in model.named_modules():
        if isinstance(m, block):

            def make_hook(layer_name):
                def hook(module, inp, out):
                    # block returns (ffn_out, present_kv) when kv cache is enabled
                    if isinstance(out, tuple):
                        out = out[0]
                    x = out.detach()
                    rms = x.float().pow(2).mean().sqrt().item()
                    ACTIVATION_STATS[f"act_rms/{layer_name}"] = rms

                return hook

            m.register_forward_hook(make_hook(name))


def get_block_grad_stats(model: nn.Module):
    stats = {}
    for name, m in model.named_modules():
        if isinstance(m, block):
            grad_sq = 0.0
            weight_sq = 0.0
            for p in m.parameters():
                if not p.requires_grad or p.grad is None:
                    continue
                g = p.grad.data
                w = p.data
                g_norm = g.norm(2).item()
                w_norm = w.norm(2).item()
                grad_sq += g_norm * g_norm
                weight_sq += w_norm * w_norm
            if grad_sq > 0.0:
                grad_norm = grad_sq**0.5
                weight_norm = weight_sq**0.5 if weight_sq > 0.0 else 0.0
                ratio = grad_norm / (weight_norm + 1e-9)
                stats[f"grad_norm/{name}"] = grad_norm
                stats[f"gw_ratio/{name}"] = ratio
    return stats


def get_global_param_norm(model: nn.Module):
    sq = 0.0
    for p in model.parameters():
        if not p.requires_grad:
            continue
        n = p.data.norm(2).item()
        sq += n * n
    return sq**0.5


def init_weights(module):
    if isinstance(module, torch.nn.Linear):
        # standard gpt-2/llama style init
        torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
        if module.bias is not None:
            torch.nn.init.zeros_(module.bias)
    elif isinstance(module, torch.nn.Embedding):
        torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
