"""Native unified model (Qwen3 backbone on raw-pixel patches) for understanding and generation.

A pretrained causal LM backbone reads a joint sequence of
  - pixel patches (linear patch embedding, no VAE, no ViT),
  - caption tokens.
Understanding: image prefix (bidirectional) then caption, next-token loss on caption.
Generation: caption prefix (causal) then noisy patches (bidirectional), flow-matching v-loss.
"""
import copy
import math

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM

NEG = -1e4  # additive mask value (bf16-safe)
T_CLIP = 0.05  # x prediction: smallest t in the division that gives v, as in JiT


def sinusoidal(t, dim=256):
    half = dim // 2
    freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device) / half)
    args = t[:, None] * 1000.0 * freqs[None]
    return torch.cat([torch.cos(args), torch.sin(args)], dim=-1)


def sincos_2d(grid, dim):
    """Fixed position embedding, (grid ** 2, dim), half the channels per axis, row by row like patchify."""
    half = dim // 4
    freqs = torch.exp(-math.log(10000.0) * torch.arange(half) / half)
    pos = torch.arange(grid)[:, None] * freqs[None]
    axis = torch.cat([pos.sin(), pos.cos()], dim=1)
    rows, cols = axis[:, None].expand(grid, grid, -1), axis[None].expand(grid, grid, -1)
    return torch.cat([rows, cols], dim=-1).reshape(grid ** 2, -1)


def und_mask(B, N, T, txt_valid, device, dtype):
    """Image block [0,N): bidirectional among itself. Text block [N,N+T-1): sees all image + causal text.
    Input sequence is [img(N), txt(T-1)]; txt_valid is (B, T-1) bool of inputs that are real tokens."""
    L = N + T - 1
    allow = torch.zeros(L, L, dtype=torch.bool, device=device)
    allow[:N, :N] = True
    allow[N:, :N] = True
    allow[N:, N:] = torch.tril(torch.ones(T - 1, T - 1, dtype=torch.bool, device=device))
    allow = allow[None].expand(B, L, L).clone()
    valid = torch.cat([torch.ones(B, N, dtype=torch.bool, device=device), txt_valid], dim=1)
    allow &= valid[:, None, :]
    return torch.where(allow, 0.0, NEG).to(dtype)[:, None]


def gen_mask(B, N, T, txt_valid, device, dtype):
    """Sequence is [txt(T), img(N)]. Text is causal and never sees image.
    Image rows see all valid text and all image patches."""
    L = T + N
    allow = torch.zeros(L, L, dtype=torch.bool, device=device)
    allow[:T, :T] = torch.tril(torch.ones(T, T, dtype=torch.bool, device=device))
    allow[T:, :T] = True
    allow[T:, T:] = True
    allow = allow[None].expand(B, L, L).clone()
    valid = torch.cat([txt_valid, torch.ones(B, N, dtype=torch.bool, device=device)], dim=1)
    allow &= valid[:, None, :]
    return torch.where(allow, 0.0, NEG).to(dtype)[:, None]


class Routed(nn.Module):
    """Routing: a second copy of a sublayer (FFN, attention projection or norm) for generation image
    tokens. Input and output have leading dims (B, L); `route` is a (B, L) bool mask set before
    each forward (True -> gen copy); None -> all und. The gen copy starts as the pretrained weights."""

    def __init__(self, mod):
        super().__init__()
        self.und = mod
        self.gen = copy.deepcopy(mod)
        self.route = None

    def forward(self, x):
        m = self.route
        if m is None or not m.any():
            return self.und(x)
        out_u, out_g = self.und(x[~m]), self.gen(x[m])
        out = out_g.new_zeros(*m.shape, *out_g.shape[1:])
        out[~m] = out_u.to(out.dtype)
        out[m] = out_g
        return out


RoutedMLP = Routed

# route_parts -> per-layer sublayers given a gen copy. ffn is task routing (post-attention norm shared);
# attn is the attention block (pre-attention norm, q/k/v/o, q/k head norms); all is a full
# mixture-of-transformers (every layer parameter plus the final norm; attention still spans all tokens).
ATTN_PARTS = ("input_layernorm", "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj",
              "self_attn.o_proj", "self_attn.q_norm", "self_attn.k_norm")
ROUTE_PARTS = {"ffn": ("mlp",), "attn": ATTN_PARTS,
               "all": ATTN_PARTS + ("post_attention_layernorm", "mlp")}


class NativeUnified(nn.Module):
    def __init__(self, lm_name, patch=16, img=256, route="none", t_star=0.5, route_side="low",
                 route_parts="ffn", pred="v", pos2d=False, img_io="linear", route_init="copy", sep_patch=False, band=(0.0, 1.0)):
        """route: none (dense), task (every gen image token uses the gen copies), ng (only gen image
        tokens with t < t_star use them; route_side="high" flips this to t >= t_star as a control),
        modal (image tokens of both tasks use the copies, text tokens the originals), or band (only gen image
        tokens with band[0] <= t < band[1] use them).
        route_parts picks which sublayers get a gen copy (see ROUTE_PARTS). route_init="scratch" reinitialises
        the copies, as in the modality-decoupled MoT of Wu et al. (2026); checkpoints load the same either way.
        sep_patch gives the generation path its own patch embedding.
        pred: what the generation head outputs, v or the clean patches x (converted to v in gen_v).
        pos2d adds a fixed 2D position embedding to image tokens, on top of the backbone's 1D RoPE.
        img_io: linear, or conv for two convolutions in and an MLP out as in SenseNova-U1."""
        super().__init__()
        self.lm = AutoModelForCausalLM.from_pretrained(lm_name, torch_dtype=torch.float32,
                                                       attn_implementation="sdpa")
        self.lm.config.use_cache = False
        self.route, self.t_star, self.route_side, self.band = route, t_star, route_side, band
        self.routed = []
        if route != "none":
            for layer in self.lm.model.layers:
                for name in ROUTE_PARTS[route_parts]:
                    parent, _, attr = name.rpartition(".")
                    owner = layer.get_submodule(parent) if parent else layer
                    setattr(owner, attr, Routed(getattr(owner, attr)))
                    self.routed.append(getattr(owner, attr))
            if route_parts == "all":
                self.lm.model.norm = Routed(self.lm.model.norm)
                self.routed.append(self.lm.model.norm)
            if route_init == "scratch":
                for mod in self.routed:
                    mod.gen.apply(self.lm._init_weights)
        d = self.lm.config.hidden_size
        self.p = patch
        self.img = img
        self.N = (img // patch) ** 2
        pd = 3 * patch * patch
        self.pred, self.pos2d, self.img_io = pred, pos2d, img_io
        if pos2d:  # not saved, so checkpoints stay the same shape
            self.register_buffer("pos_emb", sincos_2d(img // patch, d)[None], persistent=False)
        self.t_mlp = nn.Sequential(nn.Linear(256, d), nn.SiLU(), nn.Linear(d, d))
        if img_io == "conv":
            self.patch_in = nn.Sequential(nn.Conv2d(3, d // 2, patch // 2, patch // 2), nn.GELU(),
                                          nn.Conv2d(d // 2, d, 2, 2))
            self.gen_out = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, pd))
            last = self.gen_out[-1]
        else:
            self.patch_in = nn.Linear(pd, d)
            self.gen_out = last = nn.Linear(d, pd)
        nn.init.zeros_(last.weight)
        nn.init.zeros_(last.bias)
        self.patch_gen = copy.deepcopy(self.patch_in) if sep_patch else None

    def embed_img(self, x, gen=False):
        """Image tokens (B, N, d) from pixels; gen selects the generation path's embedding if it has its own."""
        patch = self.patch_gen if gen and self.patch_gen is not None else self.patch_in
        if self.img_io == "conv":
            tok = patch(x).flatten(2).transpose(1, 2)
        else:
            tok = patch(self.patchify(x))
        return tok + self.pos_emb if self.pos2d else tok

    def patchify(self, x):
        B, C, H, W = x.shape
        p = self.p
        x = x.reshape(B, C, H // p, p, W // p, p).permute(0, 2, 4, 1, 3, 5)
        return x.reshape(B, (H // p) * (W // p), C * p * p)

    def unpatchify(self, x):
        B = x.shape[0]
        p, g = self.p, self.img // self.p
        x = x.reshape(B, g, g, 3, p, p).permute(0, 3, 1, 4, 2, 5)
        return x.reshape(B, 3, self.img, self.img)

    def embed_txt(self, ids):
        return self.lm.model.embed_tokens(ids)

    def set_route(self, mask):
        # read again when gradient checkpointing recomputes the forward; each loss runs its own
        # forward and backward before the next loss sets a new mask
        for mod in self.routed:
            mod.route = mask

    def gen_route(self, t, T):
        """(B, T + N) mask for the generation sequence [txt(T), img(N)]."""
        B = t.shape[0]
        if self.route in ("task", "modal"):
            img = torch.ones(B, dtype=torch.bool, device=t.device)
        elif self.route == "band":
            img = (t >= self.band[0]) & (t < self.band[1])
        elif self.route_side == "low":
            img = t < self.t_star
        else:
            img = t >= self.t_star
        return torch.cat([torch.zeros(B, T, dtype=torch.bool, device=t.device),
                          img[:, None].expand(B, self.N)], dim=1)

    def image_route(self, B, T, device):
        """(B, N + T) mask for an understanding sequence [img(N), txt(T)]: image tokens use the copies."""
        return torch.cat([torch.ones(B, self.N, dtype=torch.bool, device=device),
                          torch.zeros(B, T, dtype=torch.bool, device=device)], dim=1)

    def und_loss(self, x, ids, am):
        """Caption NLL given the clean image. Returns (sum_nll, n_tokens)."""
        B, T = ids.shape
        self.set_route(self.image_route(B, T - 1, x.device) if self.route == "modal" else None)
        img_tok = self.embed_img(x)
        txt_in = self.embed_txt(ids[:, :-1])
        inp = torch.cat([img_tok, txt_in], dim=1)
        mask = und_mask(B, self.N, T, am[:, :-1].bool(), x.device, inp.dtype)
        h = self.lm.model(inputs_embeds=inp, attention_mask=mask).last_hidden_state
        h = h[:, self.N - 1 + 0:]  # positions that predict ids[:, 0..T-1]
        logits = self.lm.lm_head(h).float()
        labels = ids.masked_fill(am == 0, -100)
        return nn.functional.cross_entropy(logits.reshape(-1, logits.size(-1)),
                                           labels.reshape(-1), ignore_index=-100, reduction="sum"), (labels != -100).sum()

    def gen_v(self, xt, t, ids, am):
        """Predicted velocity (eps - x) for each patch, (B, N, 3 * p * p)."""
        B, T = ids.shape
        img_tok = self.embed_img(xt, gen=True) + self.t_mlp(sinusoidal(t))[:, None]
        txt_in = self.embed_txt(ids)
        inp = torch.cat([txt_in, img_tok], dim=1)
        self.set_route(self.gen_route(t, T) if self.routed else None)
        mask = gen_mask(B, self.N, T, am.bool(), xt.device, inp.dtype)
        h = self.lm.model(inputs_embeds=inp, attention_mask=mask).last_hidden_state[:, T:]
        out = self.gen_out(h)
        if self.pred == "x":  # x_t = x + t * v
            return (self.patchify(xt) - out) / t.clamp(min=T_CLIP)[:, None, None]
        return out

    def gen_loss(self, x, ids, am, t=None, eps=None):
        """Flow-matching v-loss. t=1 is pure noise, t=0 is clean (x_t = t*eps + (1-t)*x)."""
        B = ids.shape[0]
        if eps is None:
            eps = torch.randn_like(x)
        if t is None:
            t = torch.rand(B, device=x.device)
        tt = t.view(B, 1, 1, 1)
        xt = tt * eps + (1 - tt) * x
        target = self.patchify(eps - x)
        v = self.gen_v(xt, t, ids, am)
        return ((v.float() - target.float()) ** 2).mean()

    @torch.no_grad()
    def image_features(self, x):
        """Probe features: the clean image alone on the understanding path (bidirectional image
        block, as in und_loss before any text). Returns (B, n_layers + 1, d), mean over patches."""
        self.set_route(self.image_route(x.shape[0], 0, x.device) if self.route == "modal" else None)
        img_tok = self.embed_img(x)
        mask = torch.zeros(x.shape[0], 1, self.N, self.N, dtype=img_tok.dtype, device=x.device)
        hs = self.lm.model(inputs_embeds=img_tok, attention_mask=mask, output_hidden_states=True).hidden_states
        return torch.stack([h.float().mean(dim=1) for h in hs], dim=1)
