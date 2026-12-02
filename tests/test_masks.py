"""CPU check of the attention masks in stepshare/model.py using a tiny random Qwen3.

Run: python tests/test_masks.py   (from the repo root)
"""
import sys

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

sys.path.insert(0, "stepshare")
from model import gen_mask, und_mask  # noqa: E402

torch.manual_seed(0)
cfg = Qwen3Config(vocab_size=100, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                  num_attention_heads=4, num_key_value_heads=2, head_dim=16)
lm = Qwen3ForCausalLM(cfg).eval()
B, N, T = 1, 4, 5
valid = torch.ones(B, T, dtype=torch.bool)


def hidden(inp, mask):
    with torch.no_grad():
        return lm.model(inputs_embeds=inp, attention_mask=mask).last_hidden_state


# gen layout [txt(T), img(N)]
inp = torch.randn(B, T + N, cfg.hidden_size)
m = gen_mask(B, N, T, valid, "cpu", torch.float32)
base = hidden(inp, m)
# 1) text is causal: changing text position 3 must not change text positions < 3
inp2 = inp.clone(); inp2[:, 3] += 1.0
h2 = hidden(inp2, m)
assert torch.allclose(base[:, :3], h2[:, :3], atol=1e-5), "text not causal"
# 2) text never sees image: changing an image patch must not change any text position
inp3 = inp.clone(); inp3[:, T + 1] += 1.0
h3 = hidden(inp3, m)
assert torch.allclose(base[:, :T], h3[:, :T], atol=1e-5), "text sees image"
# 3) image is bidirectional: changing the last image patch changes the first image patch
assert not torch.allclose(base[:, T], h3[:, T], atol=1e-5), "image not bidirectional"
print("gen mask ok")

# und layout [img(N), txt(T-1)]
L = N + T - 1
inp = torch.randn(B, L, cfg.hidden_size)
vt = torch.ones(B, T - 1, dtype=torch.bool)
m = und_mask(B, N, T, vt, "cpu", torch.float32)
base = hidden(inp, m)
# 4) image is bidirectional and does not see text: changing text must not change image
inp4 = inp.clone(); inp4[:, N + 1] += 1.0
h4 = hidden(inp4, m)
assert torch.allclose(base[:, :N], h4[:, :N], atol=1e-5), "image sees text"
# 5) text is causal: changing text position 2 must not change text positions < 2
inp5 = inp.clone(); inp5[:, N + 2] += 1.0
h5 = hidden(inp5, m)
assert torch.allclose(base[:, N:N + 2], h5[:, N:N + 2], atol=1e-5), "und text not causal"
print("und mask ok")
