"""The music model: a Llama-style decoder-only transformer with a song memory.

- Llama-style: rotary position embeddings, RMSNorm, a SwiGLU feed-forward layer, no biases,
  normalised queries and keys (QK-norm), and residual output layers that start smaller in deeper models.
- Song memory: the model reads a window of `block_size` tokens (2,048, about 22 bars of a band),
  and every `memory_every`-th layer can also look up a summary of each of the `memory_bars` complete
  bars before the window. A small bar encoder reads each bar and pools it into one vector, so the
  model knows what the song did earlier (a verse, a chorus) without reading it note by note.
"""
import dataclasses
import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint


@dataclass
class GPTConfig:
    vocab_size: int
    block_size: int = 2048
    n_layer: int = 8
    n_head: int = 10
    d_model: int = 640
    rope_base: float = 10000.0
    memory_bars: int = 64  # bars before the window the song memory holds
    memory_every: int = 2  # every second layer looks them up
    d_enc: int = 384  # bar encoder width
    enc_layers: int = 2
    enc_heads: int = 6
    bar_tokens: int = 384  # tokens of a bar the encoder reads at most (99.9% of bars fit)

    @classmethod
    def from_dict(cls, config):
        """The config saved in a checkpoint. Checkpoints from before the clean-up also hold fields of
        designs that were removed; they are ignored as long as they describe this model."""
        if config.get("arch", "llama") != "llama" or not config.get("memory_bars", 64) or config.get("n_genres"):
            raise SystemExit("This checkpoint is not a song-memory model; this version of the code only runs those.")
        names = {f.name for f in dataclasses.fields(cls)}
        return cls(**{k: v for k, v in config.items() if k in names})


def rope_tables(block_size, head_dim, base):
    """cos and sin of the angle each position turns each pair of query/key dimensions by."""
    inv_freq = 1.0 / base ** (torch.arange(0, head_dim, 2).float() / head_dim)
    angles = torch.outer(torch.arange(block_size).float(), inv_freq)  # (T, head_dim / 2)
    angles = torch.cat([angles, angles], dim=-1)  # (T, head_dim), matching rotate_half's halves
    return angles.cos(), angles.sin()


def rotate_half(x):
    first, second = x.chunk(2, dim=-1)
    return torch.cat([-second, first], dim=-1)


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        assert cfg.d_model % cfg.n_head == 0
        self.n_head = cfg.n_head
        head_dim = cfg.d_model // cfg.n_head
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        self.proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.proj.residual_output = True
        # Normalised queries and keys keep attention scores from blowing up early in training.
        self.q_norm = nn.RMSNorm(head_dim)
        self.k_norm = nn.RMSNorm(head_dim)
        cos, sin = rope_tables(cfg.block_size, head_dim, cfg.rope_base)
        self.register_buffer("rope_cos", cos, persistent=False)  # rebuilt from the config, not saved
        self.register_buffer("rope_sin", sin, persistent=False)

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=2)
        q, k, v = (t.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) for t in (q, k, v))
        q, k = self.q_norm(q), self.k_norm(k)
        # Rotary embeddings: a position turns its query and key by a position-dependent
        # angle, so their dot product depends on how far apart two tokens are.
        cos, sin = self.rope_cos[:T], self.rope_sin[:T]
        q = q * cos + rotate_half(q) * sin
        k = k * cos + rotate_half(k) * sin
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.proj(y.transpose(1, 2).contiguous().view(B, T, C))


class Attention(nn.Module):
    """Multi-head attention with QK-norm and optional rotary positions, masked, self or cross."""

    def __init__(self, d, n_head, rope_len=0, rope_base=10000.0):
        super().__init__()
        assert d % n_head == 0
        self.n_head, self.head_dim = n_head, d // n_head
        self.q = nn.Linear(d, d, bias=False)
        self.kv = nn.Linear(d, 2 * d, bias=False)
        self.proj = nn.Linear(d, d, bias=False)
        self.proj.residual_output = True
        self.q_norm, self.k_norm = nn.RMSNorm(self.head_dim), nn.RMSNorm(self.head_dim)
        self.rope = rope_len > 0
        if self.rope:
            cos, sin = rope_tables(rope_len, self.head_dim, rope_base)
            self.register_buffer("rope_cos", cos, persistent=False)
            self.register_buffer("rope_sin", sin, persistent=False)

    def _heads(self, x):
        B, T, _ = x.shape
        return x.view(B, T, self.n_head, self.head_dim).transpose(1, 2)

    def forward(self, x, memory=None, key_mask=None):
        """`key_mask` (B, S) is True where a key may be attended to."""
        source = x if memory is None else memory
        q = self.q_norm(self._heads(self.q(x)))
        k, v = self.kv(source).chunk(2, dim=-1)
        k, v = self.k_norm(self._heads(k)), self._heads(v)
        if self.rope and memory is None:
            T = x.size(1)
            cos, sin = self.rope_cos[:T], self.rope_sin[:T]
            q = q * cos + rotate_half(q) * sin
            k = k * cos + rotate_half(k) * sin
        mask = None if key_mask is None else key_mask[:, None, None, :]
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        return self.proj(y.transpose(1, 2).reshape(x.shape))


class SwiGLU(nn.Module):
    """Feed-forward layer where one projection gates another, with about as many weights as GELU's 4x."""

    def __init__(self, d):
        super().__init__()
        hidden = 64 * math.ceil(8 * d / 3 / 64)
        self.gate = nn.Linear(d, hidden, bias=False)
        self.up = nn.Linear(d, hidden, bias=False)
        self.down = nn.Linear(hidden, d, bias=False)
        self.down.residual_output = True

    def forward(self, x):
        return self.down(F.silu(self.gate(x)) * self.up(x))


class Block(nn.Module):
    """Pre-norm transformer block: everything sits on the residual stream."""

    def __init__(self, cfg, cross=False):
        super().__init__()
        self.ln1 = nn.RMSNorm(cfg.d_model)
        self.attn = CausalSelfAttention(cfg)
        # Song memory: attention from every token to the summaries of earlier bars.
        self.cross = Attention(cfg.d_model, cfg.n_head) if cross else None
        self.ln_x = nn.RMSNorm(cfg.d_model) if cross else None
        self.ln2 = nn.RMSNorm(cfg.d_model)
        self.mlp = SwiGLU(cfg.d_model)

    def forward(self, x, memory=None, memory_mask=None):
        x = x + self.attn(self.ln1(x))
        if self.cross is not None:
            x = x + self.cross(self.ln_x(x), memory=memory, key_mask=memory_mask)
        return x + self.mlp(self.ln2(x))


class EncoderBlock(nn.Module):
    """Pre-norm bidirectional block of the bar encoder."""

    def __init__(self, d, n_head, rope_len, rope_base):
        super().__init__()
        self.norm1, self.attn = nn.RMSNorm(d), Attention(d, n_head, rope_len, rope_base)
        self.norm2 = nn.RMSNorm(d)
        self.mlp = SwiGLU(d)

    def forward(self, x, key_mask=None):
        x = x + self.attn(self.norm1(x), key_mask=key_mask)
        return x + self.mlp(self.norm2(x))


def length_groups(lengths, chunk_tokens):
    """Indices of the bars, longest first, in groups of at most ~chunk_tokens padded tokens."""
    order = torch.argsort(lengths, descending=True)
    sizes = lengths[order].tolist()
    start = 0
    while start < len(order):
        n = max(1, chunk_tokens // (sizes[start] + 1))
        yield order[start : start + n], sizes[start]
        start += n


class BarEncoder(nn.Module):
    """Reads a bar (bidirectionally) and sums it up as one vector of the main model's width."""

    def __init__(self, cfg):
        super().__init__()
        d = cfg.d_enc
        self.tok_emb = nn.Embedding(cfg.vocab_size, d)
        self.blocks = nn.ModuleList(EncoderBlock(d, cfg.enc_heads, cfg.bar_tokens, cfg.rope_base)
                                    for _ in range(cfg.enc_layers))
        self.norm = nn.RMSNorm(d)
        self.pool_query = nn.Parameter(torch.randn(d) * 0.02)
        self.out = nn.Linear(d, cfg.d_model, bias=False)

    def forward(self, tokens, lengths, chunk_tokens=4096):
        """tokens (n, P) right-padded, lengths (n,) -> (n, d_model), encoded in groups of similar length."""
        parts, order = [], []
        for group, width in length_groups(lengths, chunk_tokens):
            g_tokens, g_len = tokens[group, :width], lengths[group]
            mask = torch.arange(width, device=tokens.device)[None, :] < g_len[:, None]
            x = self.tok_emb(g_tokens)
            for block in self.blocks:
                x = block(x, key_mask=mask)
            x = self.norm(x)
            scores = (x @ self.pool_query) / math.sqrt(x.size(-1))
            weights = torch.softmax(scores.masked_fill(~mask, float("-inf")), dim=1)
            parts.append(self.out((weights[..., None] * x).sum(1)))
            order.append(group)
        return torch.cat(parts)[torch.argsort(torch.cat(order))]


class MusicGPT(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList(Block(cfg, cross=i % cfg.memory_every == cfg.memory_every - 1)
                                    for i in range(cfg.n_layer))
        self.ln_f = nn.RMSNorm(cfg.d_model)
        self.head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.head.weight = self.tok_emb.weight  # weight tying
        self.bar_encoder = BarEncoder(cfg)
        self.memory_age = nn.Embedding(cfg.memory_bars + 1, cfg.d_model)  # 1 = the bar just before the window
        self.null_memory = nn.Parameter(torch.zeros(cfg.d_model))  # always there, e.g. at a song's start
        self.apply(self._init_weights)
        nn.init.normal_(self.null_memory, std=0.02)
        for block in self.blocks:
            if block.cross is not None:
                # Starts at zero: the model begins as a plain transformer and learns to use the
                # memory where it helps.
                nn.init.zeros_(block.cross.proj.weight)

    def _init_weights(self, module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            std = 0.02
            if getattr(module, "residual_output", False):
                # Each block adds two outputs to the residual stream; starting them smaller keeps
                # the stream's size independent of depth (as in GPT-2's paper, not its code).
                std /= math.sqrt(2 * self.cfg.n_layer)
            nn.init.normal_(module.weight, std=std)

    def num_params(self):
        return sum(p.numel() for p in self.parameters())

    def song_memory(self, bar_tokens, bar_lengths):
        """Summaries of the bars before each window -> memory (B, M+1, d) and mask (B, M+1).

        bar_tokens (B, M, P) right-padded, bar_lengths (B, M), 0 where there is no bar; slot M-1 is the bar
        just before the window. Slot 0 of the result is the null memory, always available.
        """
        B, M, P = bar_tokens.shape
        d = self.cfg.d_model
        present = bar_lengths > 0
        vectors = torch.zeros(B * M, d, device=bar_tokens.device, dtype=self.null_memory.dtype)
        index = torch.nonzero(present.reshape(-1)).squeeze(1)
        if len(index):
            args = (bar_tokens.reshape(B * M, P)[index], bar_lengths.reshape(-1)[index])
            if self.training and torch.is_grad_enabled():  # recomputed in the backward pass: ~1 GB less at peak
                encoded = torch.utils.checkpoint.checkpoint(self.bar_encoder, *args, use_reentrant=False)
            else:
                encoded = self.bar_encoder(*args)
            vectors = vectors.index_copy(0, index, encoded)
        age = torch.arange(M, 0, -1, device=bar_tokens.device)  # slot M-1 is 1 bar back
        memory = vectors.view(B, M, d) + self.memory_age(age)[None]
        null = self.null_memory.expand(B, 1, d)
        ones = torch.ones(B, 1, dtype=torch.bool, device=bar_tokens.device)
        return torch.cat([null, memory], 1), torch.cat([ones, present], 1)

    def forward(self, idx, targets=None, bars=None, memory=None):
        """`bars` = (bar_tokens, bar_lengths) of the bars before the window, or `memory` = (memory, mask)
        already encoded; with neither, the window starts the song."""
        x = self.tok_emb(idx)
        if memory is None:
            if bars is None:
                memory = (self.null_memory.expand(idx.size(0), 1, -1),
                          torch.ones(idx.size(0), 1, dtype=torch.bool, device=idx.device))
            else:
                memory = self.song_memory(*bars)
        for block in self.blocks:
            x = block(x, *memory)
        # One next-token prediction per position, not one per window.
        logits = self.head(self.ln_f(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-100)
        return logits, loss

    @torch.no_grad()
    def bars_before_window(self, sequence, opens_bar, cache, start):
        """The song memory for the window that starts at `start` in `sequence` (a list of token ids):
        summaries of the last `memory_bars` complete bars before it, each encoded once (`cache`)."""
        M, d, device = self.cfg.memory_bars, self.cfg.d_model, self.null_memory.device
        starts = [i for i, t in enumerate(sequence) if opens_bar[t]]
        # Complete bars only, as in training: a bar that runs on into the window is not memory yet.
        spans = [(s, e) for s, e in zip(starts, starts[1:]) if e <= start][-M:]
        vectors = torch.zeros(M, d, device=device)
        present = torch.zeros(M, dtype=torch.bool, device=device)
        for slot, span in zip(range(M - len(spans), M), spans):
            if span not in cache:
                tokens = sequence[span[0] : min(span[1], span[0] + self.cfg.bar_tokens)]
                cache[span] = self.bar_encoder(torch.tensor([tokens], device=device),
                                               torch.tensor([len(tokens)], device=device))[0]
            vectors[slot], present[slot] = cache[span], True
        memory = vectors + self.memory_age(torch.arange(M, 0, -1, device=device))
        memory = torch.cat([self.null_memory[None], memory])[None]
        mask = torch.cat([torch.ones(1, dtype=torch.bool, device=device), present])[None]
        return memory, mask

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, opens_bar, temperature=1.0, top_k=0, top_p=1.0, banned_ids=(),
                 eos_id=None, logits_hook=None):
        """Sample tokens one by one.

        `opens_bar` (which tokens start a bar) lets the song memory follow the piece once it outgrows
        the window. `logits_hook(idx, logits)` can reshape the next-token logits given the sequence so
        far, e.g. to ban tokens or to get bolder while the music is stuck in a loop.
        """
        cache = {}
        for _ in range(max_new_tokens):
            if idx.size(1) > self.cfg.block_size:
                start = idx.size(1) - self.cfg.block_size
                memory = self.bars_before_window(idx[0].tolist(), opens_bar, cache, start)
                logits, _ = self(idx[:, start:], memory=memory)
            else:
                logits, _ = self(idx)
            logits = logits[:, -1, :] / max(temperature, 1e-5)
            logits[:, list(banned_ids)] = float("-inf")
            if logits_hook is not None:
                logits = logits_hook(idx, logits)
            if top_k:
                kth = torch.topk(logits, min(top_k, logits.size(-1))).values[:, -1:]
                logits[logits < kth] = float("-inf")
            probs = F.softmax(logits, dim=-1)
            if top_p < 1.0:
                sorted_probs, sorted_idx = torch.sort(probs, descending=True)
                # keep the smallest set of tokens whose probabilities add up to top_p
                sorted_probs[sorted_probs.cumsum(-1) - sorted_probs > top_p] = 0.0
                probs = torch.zeros_like(probs).scatter_(-1, sorted_idx, sorted_probs)
            next_id = torch.multinomial(probs, num_samples=1)
            idx = torch.cat([idx, next_id], dim=1)
            if eos_id is not None and next_id.item() == eos_id:
                break
        return idx


def load_model(path, device="cpu"):
    """A trained model and its checkpoint (config, step, ...)."""
    checkpoint = torch.load(path, map_location="cpu")
    model = MusicGPT(GPTConfig.from_dict(checkpoint["config"]))
    model.load_state_dict(checkpoint["model"])
    return model.to(device), checkpoint


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")
