#!/usr/bin/env python3
"""逐阶段对拍 numpy 参考 vs torch 导出路径, 定位动作专家语义分歧。"""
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
noise = ref["noise"].astype(np.float64)
t = float(ref["time"][0])
H = noise.shape[0]

with safe_open(CKPT, framework="np") as f:
    keys = set(f.keys())
    root = AROOT if AROOT + ".layers.0.input_layernorm.dense.weight" in keys else f"model.{AROOT}"
    g0 = lambda key: (key if key in keys else f"model.{key}")
    g = lambda s: f.get_tensor(f"{root}.layers.0.{s}").astype(np.float64)
    lay = {"mod_a_w": g("input_layernorm.dense.weight"), "mod_a_b": g("input_layernorm.dense.bias"),
           "q": g("self_attn.q_proj.weight"), "k": g("self_attn.k_proj.weight"),
           "v": g("self_attn.v_proj.weight"), "o": g("self_attn.o_proj.weight")}
    tm_in_w = f.get_tensor(g0("time_mlp_in.weight")).astype(np.float64)
    tm_in_b = f.get_tensor(g0("time_mlp_in.bias")).astype(np.float64)
    tm_out_w = f.get_tensor(g0("time_mlp_out.weight")).astype(np.float64)
    tm_out_b = f.get_tensor(g0("time_mlp_out.bias")).astype(np.float64)
    act_in_w = f.get_tensor(g0("action_in_proj.weight")).astype(np.float64)
    act_in_b = f.get_tensor(g0("action_in_proj.bias")).astype(np.float64)

# ---- numpy 路径(参考实现, 已验证) ----
half_t = W_A // 2
frac = np.arange(half_t, dtype=np.float64) / (half_t - 1)
period = 4e-3 * (4.0 / 4e-3) ** frac
phase = t * 2 * np.pi / period
t_emb = np.concatenate([np.sin(phase), np.cos(phase)])[None, :]

def silu_np(x): return x / (1 + np.exp(-x))
cond_np = silu_np(t_emb @ tm_in_w.T + tm_in_b)
cond_np = silu_np(cond_np @ tm_out_w.T + tm_out_b)

st_np = noise @ act_in_w.T + act_in_b
m_a_np = cond_np @ lay["mod_a_w"].T + lay["mod_a_b"]
sa, sha, ga = np.split(m_a_np[0], 3)
h_np = st_np / np.sqrt((st_np ** 2).mean(-1, keepdims=True) + EPS) * (1 + sa) + sha

def rope_np(x, offset):
    n, h, d = x.shape
    half = d // 2
    freqs = 1.0 / (THETA ** (2.0 * np.arange(half) / d))
    ang = (offset + np.arange(n))[:, None] * freqs[None, :]
    c, s = np.cos(ang)[:, None, :], np.sin(ang)[:, None, :]
    return np.concatenate([x[..., :half] * c - x[..., half:] * s,
                           x[..., :half] * s + x[..., half:] * c], -1)

q_np = rope_np((h_np @ lay["q"].T).reshape(H, NH, HD), P)
k_np = rope_np((h_np @ lay["k"].T).reshape(H, NKV, HD), P)
v_np = (h_np @ lay["v"].T).reshape(H, NKV, HD)
kf_np = np.concatenate([ref["layer0_k"].astype(np.float64), k_np], 0)
vf_np = np.concatenate([ref["layer0_v"].astype(np.float64), v_np], 0)
qT = q_np.transpose(1, 0, 2)
kT = kf_np.transpose(1, 0, 2).repeat(8, 0)
vT = vf_np.transpose(1, 0, 2).repeat(8, 0)
sc = qT @ kT.transpose(0, 2, 1) / np.sqrt(HD)
sc -= sc.max(-1, keepdims=True)
p = np.exp(sc); p /= p.sum(-1, keepdims=True)
a_np = (p @ vT).transpose(1, 0, 2).reshape(H, NH * HD)
upd_np = a_np @ lay["o"].T
st1_np = st_np + upd_np * ga

# ---- torch 路径(导出图同款) ----
tt = lambda a: torch.from_numpy(a.astype(np.float32))
cos_t = torch.from_numpy(np.cos((P + np.arange(H))[:, None] * (1.0 / (THETA ** (2.0 * np.arange(half := HD // 2) / HD)))[None, :])).float()[:, None, :]
sin_t = torch.from_numpy(np.sin((P + np.arange(H))[:, None] * (1.0 / (THETA ** (2.0 * np.arange(HD // 2) / HD)))[None, :])).float()[:, None, :]

cond_tt = tt(t_emb) @ tt(tm_in_w).T + tt(tm_in_b)
cond_tt = F.silu(cond_tt)
cond_tt = F.silu(cond_tt @ tt(tm_out_w).T + tt(tm_out_b))
st_tt = tt(noise) @ tt(act_in_w).T + tt(act_in_b)
m_a_tt = cond_tt @ tt(lay["mod_a_w"]).T + tt(lay["mod_a_b"])
sa_t, sha_t, ga_t = m_a_tt.split(W_A, dim=1)
h_tt = st_tt * torch.rsqrt(st_tt.pow(2).mean(-1, keepdim=True) + EPS) * (1 + sa_t) + sha_t
q_tt = (h_tt @ tt(lay["q"]).T).view(H, NH, HD)
k_tt = (h_tt @ tt(lay["k"]).T).view(H, NKV, HD)
v_tt = (h_tt @ tt(lay["v"]).T).view(H, NKV, HD)
q_tt = torch.cat([q_tt[..., :HD//2] * cos_t - q_tt[..., HD//2:] * sin_t,
                  q_tt[..., :HD//2] * sin_t + q_tt[..., HD//2:] * cos_t], -1)
k_tt = torch.cat([k_tt[..., :HD//2] * cos_t - k_tt[..., HD//2:] * sin_t,
                  k_tt[..., :HD//2] * sin_t + k_tt[..., HD//2:] * cos_t], -1)
kf_tt = torch.cat([tt(ref["layer0_k"]), k_tt], 0)
vf_tt = torch.cat([tt(ref["layer0_v"]), v_tt], 0)
kx = kf_tt.transpose(0, 1).repeat_interleave(8, 0)
vx = vf_tt.transpose(0, 1).repeat_interleave(8, 0)
a_tt = F.scaled_dot_product_attention(q_tt.transpose(0, 1), kx, vx)
a_tt_flat = a_tt.transpose(0, 1).reshape(H, NH * HD)
upd_tt = a_tt_flat @ tt(lay["o"]).T
st1_tt = st_tt + upd_tt * ga_t

cmp = lambda name, a, b: print(f"{name}: max_abs={np.abs(a - b.numpy().astype(np.float64)).max():.3e}")
cmp("cond   ", cond_np, cond_tt)
cmp("state0 ", st_np, st_tt)
cmp("mod_att", m_a_np, m_a_tt)
cmp("h_norm ", h_np, h_tt)
cmp("q_roped", q_np, q_tt)
cmp("k_roped", k_np, k_tt)
cmp("attnout", a_np, a_tt_flat)
cmp("st1    ", st1_np, st1_tt)
