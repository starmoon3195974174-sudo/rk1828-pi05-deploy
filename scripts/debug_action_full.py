#!/usr/bin/env python3
"""18 层逐层对拍: numpy(f64 参考) vs torch(f32, 导出模块同款语义)。定位分歧层。"""
import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open

CKPT = "/userdata/pi05-deploy/models/pi05_libero_base/model.safetensors"
AROOT = "paligemma_with_expert.gemma_expert.model"
W_A, NH, NKV, HD = 1024, 8, 1, 256
THETA, EPS = 10000.0, 1e-6
ref = np.load("/userdata/pi05-deploy/results/prefix_action_ref/cpu_vision/prefix_action_ref.npz")
P = int(ref["prefix_in"].shape[0])
noise64 = ref["noise"].astype(np.float64)
t = float(ref["time"][0])
H = noise64.shape[0]

# 共享: 权重一次加载(两层精度各一份)
with safe_open(CKPT, framework="np") as f:
    keys = set(f.keys())
    root = AROOT if AROOT + ".layers.0.input_layernorm.dense.weight" in keys else f"model.{AROOT}"
    g0 = lambda key: (key if key in keys else f"model.{key}")
    def grab(s): return f.get_tensor(g0(s) if s.startswith(("time", "action")) else g0(f"{root}.{s}"))
    W64 = {k: grab(k).astype(np.float64) for k in
           ["time_mlp_in.weight", "time_mlp_in.bias", "time_mlp_out.weight", "time_mlp_out.bias",
            "action_in_proj.weight", "action_in_proj.bias", "action_out_proj.weight", "action_out_proj.bias"]}
    W64["norm_w"] = grab("norm.dense.weight")
    W64["norm_b"] = grab("norm.dense.bias")
    L64 = []
    for i in range(18):
        p = f"layers.{i}"
        g = lambda s: grab(f"{root}.{p}.{s}").astype(np.float64)
        L64.append({"ma_w": g("input_layernorm.dense.weight"), "ma_b": g("input_layernorm.dense.bias"),
                    "q": g("self_attn.q_proj.weight"), "k": g("self_attn.k_proj.weight"),
                    "v": g("self_attn.v_proj.weight"), "o": g("self_attn.o_proj.weight"),
                    "mm_w": g("post_attention_layernorm.dense.weight"), "mm_b": g("post_attention_layernorm.dense.bias"),
                    "gate": g("mlp.gate_proj.weight"), "up": g("mlp.up_proj.weight"), "down": g("mlp.down_proj.weight")})
    print("权重加载完")

half_t = W_A // 2
frac = np.arange(half_t, dtype=np.float64) / (half_t - 1)
t_emb64 = np.concatenate([np.sin(t * 2 * np.pi / (4e-3 * (4.0 / 4e-3) ** frac)),
                          np.cos(t * 2 * np.pi / (4e-3 * (4.0 / 4e-3) ** frac))])[None, :]
half = HD // 2
freqs64 = 1.0 / (THETA ** (2.0 * np.arange(half, dtype=np.float64) / HD))
ang64 = (P + np.arange(H, dtype=np.float64))[:, None] * freqs64[None, :]
cos64, sin64 = np.cos(ang64)[:, None, :], np.sin(ang64)[:, None, :]

def rope64(x):
    return np.concatenate([x[..., :half] * cos64 - x[..., half:] * sin64,
                           x[..., :half] * sin64 + x[..., half:] * cos64], -1)

def silu64(x): return x / (1 + np.exp(-x))
def gelu64(x): return 0.5 * x * (1 + np.tanh(np.sqrt(2 / np.pi) * (x + 0.044715 * x ** 3)))
def ada64(x, m):
    sc, sh, gt = np.split(m[0], 3)
    return x / np.sqrt((x * x).mean(-1, keepdims=True) + EPS) * (1 + sc) + sh, gt
def attn64(q, kf, vf):
    qT = q.transpose(1, 0, 2)
    kT = kf.transpose(1, 0, 2).repeat(8, 0)
    vT = vf.transpose(1, 0, 2).repeat(8, 0)
    sc = qT @ kT.transpose(0, 2, 1) / np.sqrt(HD)
    sc -= sc.max(-1, keepdims=True)
    p = np.exp(sc); p /= p.sum(-1, keepdims=True)
    return (p @ vT).transpose(1, 0, 2).reshape(H, NH * HD)

# numpy 全层参考(逐层存 hidden)
cond64 = silu64(t_emb64 @ W64["time_mlp_in.weight"].T + W64["time_mlp_in.bias"])
cond64 = silu64(cond64 @ W64["time_mlp_out.weight"].T + W64["time_mlp_out.bias"])
st = noise64 @ W64["action_in_proj.weight"].T + W64["action_in_proj.bias"]
np_hidden = [st.copy()]
for i, w in enumerate(L64):
    m_a = cond64 @ w["ma_w"].T + w["ma_b"]
    h, ga = ada64(st, m_a)
    q = rope64((h @ w["q"].T).reshape(H, NH, HD))
    k = rope64((h @ w["k"].T).reshape(H, NKV, HD))
    v = (h @ w["v"].T).reshape(H, NKV, HD)
    kf = np.concatenate([ref[f"layer{i}_k"].astype(np.float64), k], 0)
    vf = np.concatenate([ref[f"layer{i}_v"].astype(np.float64), v], 0)
    st = st + (attn64(q, kf, vf) @ w["o"].T) * ga
    m_m = cond64 @ w["mm_w"].T + w["mm_b"]
    h2, gm = ada64(st, m_m)
    st = st + ((gelu64(h2 @ w["gate"].T) * (h2 @ w["up"].T)) @ w["down"].T) * gm
    np_hidden.append(st.copy())
    print(f"np 层 {i+1}/18", flush=True)

# torch 版(与导出模块同语义, f32)
tt = lambda a: torch.from_numpy(a.astype(np.float32))
cos_t = tt(cos64); sin_t = tt(sin64)
cond_t = F.silu(tt(t_emb64) @ tt(W64["time_mlp_in.weight"]).T + tt(W64["time_mlp_in.bias"]))
cond_t = F.silu(cond_t @ tt(W64["time_mlp_out.weight"]).T + tt(W64["time_mlp_out.bias"]))
x = tt(noise64) @ tt(W64["action_in_proj.weight"]).T + tt(W64["action_in_proj.bias"])

def rope_t(x):
    return torch.cat([x[..., :half] * cos_t - x[..., half:] * sin_t,
                      x[..., :half] * sin_t + x[..., half:] * cos_t], -1)

worst = 0.0
for i, w in enumerate(L64):
    m_a = cond_t @ tt(w["ma_w"]).T + tt(w["ma_b"])
    sa, sha, ga = m_a.split(W_A, dim=1)
    h = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + EPS)
    h = h * (1.0 + sa) + sha
    q = rope_t((h @ tt(w["q"]).T).view(H, NH, HD))
    k = rope_t((h @ tt(w["k"]).T).view(H, NKV, HD))
    v = (h @ tt(w["v"]).T).view(H, NKV, HD)
    kf = torch.cat([tt(ref[f"layer{i}_k"]), k], 0)
    vf = torch.cat([tt(ref[f"layer{i}_v"]), v], 0)
    kx = kf.transpose(0, 1).repeat_interleave(8, 0)
    vx = vf.transpose(0, 1).repeat_interleave(8, 0)
    a = F.scaled_dot_product_attention(q.transpose(0, 1), kx, vx)
    x = x + (a.transpose(0, 1).reshape(H, NH * HD) @ tt(w["o"]).T) * ga
    m_m = cond_t @ tt(w["mm_w"]).T + tt(w["mm_b"])
    sm, shm, gm = m_m.split(W_A, dim=1)
    h2 = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + EPS)
    h2 = h2 * (1.0 + sm) + shm
    m = F.gelu(h2 @ tt(w["gate"]).T, approximate="tanh") * (h2 @ tt(w["up"]).T)
    x = x + (m @ tt(w["down"]).T) * gm
    d = np.abs(x.numpy().astype(np.float64) - np_hidden[i + 1]).max()
    worst = max(worst, d)
    print(f"层 {i+1}: torch vs numpy hidden max_abs={d:.3e}", flush=True)
print(f"\n18层后最大分歧: {worst:.3e}")
