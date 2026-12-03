#!/usr/bin/env python3
"""CPU 10 步 Euler 去噪 golden(NumPy f64, 复用已验证的前缀 K/V golden)。

时间调度(cpu_pi05 runner.rs:19-27 + model.rs:290 已核实):
  t_i = flow_start_time * (1 - i/10) = 1.0, 0.9, ..., 0.1
  dt  = -flow_start_time / 10 = -0.1
  state_{i+1} = state_i + velocity_i * dt

输入: prefix_action_ref/cpu_vision/prefix_action_ref.npz(前缀 K/V 与首步噪声, silu 已修复版)
输出(--out): steps.npz 含每步 velocity_i 和 state_i(含初值与终值 actions)
"""
import json, os
import numpy as np
from safetensors import safe_open

CKPT = "/userdata/pi05-deploy/models/pi05_libero_base/model.safetensors"
AROOT = "paligemma_with_expert.gemma_expert.model"
W_A, DEPTH, NH, NKV, HD = 1024, 18, 8, 1, 256
THETA, EPS = 10000.0, 1e-6
import os
REF = os.environ.get("PREFIX_REF", "/userdata/pi05-deploy/results/prefix_action_ref/cpu_vision/prefix_action_ref.npz")


def silu(x): return x / (1 + np.exp(-x))
def gelu(x): return 0.5 * x * (1 + np.tanh(np.sqrt(2 / np.pi) * (x + 0.044715 * x ** 3)))
def ada(x, m):
    sc, sh, gt = np.split(m[0], 3)
    return x / np.sqrt((x * x).mean(-1, keepdims=True) + EPS) * (1 + sc) + sh, gt


def main():
    out = os.environ.get("OUT_DIR", "/userdata/pi05-deploy/results/action_10step_ref")
    os.makedirs(out, exist_ok=True)
    ref = np.load(REF)
    P = int(ref["prefix_in"].shape[0])
    state = ref["noise"].astype(np.float64)
    H = state.shape[0]

    with safe_open(CKPT, framework="np") as f:
        keys = set(f.keys())
        g0 = lambda key: (key if key in keys else f"model.{key}")
        tm = {k: f.get_tensor(g0(k)).astype(np.float64)
              for k in ["time_mlp_in.weight", "time_mlp_in.bias", "time_mlp_out.weight", "time_mlp_out.bias",
                        "action_in_proj.weight", "action_in_proj.bias", "action_out_proj.weight", "action_out_proj.bias"]}
        tm["fin_w"] = f.get_tensor(g0(f"{AROOT}.norm.dense.weight")).astype(np.float64)
        tm["fin_b"] = f.get_tensor(g0(f"{AROOT}.norm.dense.bias")).astype(np.float64)
        layers = []
        for i in range(DEPTH):
            g = lambda s, i=i: f.get_tensor(g0(f"{AROOT}.layers.{i}.{s}")).astype(np.float64)
            layers.append({"ma_w": g("input_layernorm.dense.weight"), "ma_b": g("input_layernorm.dense.bias"),
                           "q": g("self_attn.q_proj.weight"), "k": g("self_attn.k_proj.weight"),
                           "v": g("self_attn.v_proj.weight"), "o": g("self_attn.o_proj.weight"),
                           "mm_w": g("post_attention_layernorm.dense.weight"), "mm_b": g("post_attention_layernorm.dense.bias"),
                           "gate": g("mlp.gate_proj.weight"), "up": g("mlp.up_proj.weight"), "down": g("mlp.down_proj.weight")})
        print("动作专家权重加载完", flush=True)

    half_t = W_A // 2
    frac = np.arange(half_t, dtype=np.float64) / (half_t - 1)
    periods = 4e-3 * (4.0 / 4e-3) ** frac
    half = HD // 2
    freqs = 1.0 / (THETA ** (2.0 * np.arange(half, dtype=np.float64) / HD))
    kv = [(ref[f"layer{i}_k"].astype(np.float64), ref[f"layer{i}_v"].astype(np.float64)) for i in range(DEPTH)]

    def attend(q, kf, vf):
        qT = q.transpose(1, 0, 2)
        kT = kf.transpose(1, 0, 2).repeat(8, 0)
        vT = vf.transpose(1, 0, 2).repeat(8, 0)
        sc = qT @ kT.transpose(0, 2, 1) / np.sqrt(HD)
        sc -= sc.max(-1, keepdims=True)
        p = np.exp(sc); p /= p.sum(-1, keepdims=True)
        return (p @ vT).transpose(1, 0, 2).reshape(H, NH * HD)

    velocities, states = [], [state.copy()]
    for step in range(10):
        t = 1.0 * (1.0 - step / 10.0)
        phase = t * 2 * np.pi / periods
        t_emb = np.concatenate([np.sin(phase), np.cos(phase)])[None, :]
        ang = (P + np.arange(H, dtype=np.float64))[:, None] * freqs[None, :]
        cos_t, sin_t = np.cos(ang)[:, None, :], np.sin(ang)[:, None, :]
        cond = silu(t_emb @ tm["time_mlp_in.weight"].T + tm["time_mlp_in.bias"])
        cond = silu(cond @ tm["time_mlp_out.weight"].T + tm["time_mlp_out.bias"])

        x = state @ tm["action_in_proj.weight"].T + tm["action_in_proj.bias"]
        for i, w in enumerate(layers):
            h, ga = ada(x, cond @ w["ma_w"].T + w["ma_b"])
            q = (h @ w["q"].T).reshape(H, NH, HD)
            k = (h @ w["k"].T).reshape(H, NKV, HD)
            v = (h @ w["v"].T).reshape(H, NKV, HD)
            q = np.concatenate([q[..., :half] * cos_t - q[..., half:] * sin_t,
                                q[..., :half] * sin_t + q[..., half:] * cos_t], -1)
            k = np.concatenate([k[..., :half] * cos_t - k[..., half:] * sin_t,
                                k[..., :half] * sin_t + k[..., half:] * cos_t], -1)
            kf = np.concatenate([kv[i][0], k], 0)
            vf = np.concatenate([kv[i][1], v], 0)
            x = x + (attend(q, kf, vf) @ w["o"].T) * ga
            h2, gm = ada(x, cond @ w["mm_w"].T + w["mm_b"])
            x = x + ((gelu(h2 @ w["gate"].T) * (h2 @ w["up"].T)) @ w["down"].T) * gm
        m_f = cond @ tm["fin_w"].T + tm["fin_b"]
        sf, shf, _ = np.split(m_f[0], 3)
        y = x / np.sqrt((x * x).mean(-1, keepdims=True) + EPS) * (1 + sf) + shf
        v = y @ tm["action_out_proj.weight"].T + tm["action_out_proj.bias"]
        velocities.append(v.copy())
        state = state + v * (-0.1)
        states.append(state.copy())
        print(f"步骤 {step+1}/10 完成 (t={t:.1f})", flush=True)

    np.savez_compressed(os.path.join(out, "steps.npz"),
                        **{f"velocity_{i}": velocities[i].astype(np.float32) for i in range(10)},
                        **{f"state_{i}": states[i].astype(np.float32) for i in range(11)})
    json.dump({"steps": 10, "t_schedule": [1.0 - i / 10 for i in range(10)], "dt": -0.1,
               "final_action_absmax": float(np.abs(states[-1]).max()),
               "golden_source": REF}, open(os.path.join(out, "meta.json"), "w"), indent=2)
    print("OK ->", out, "最终动作 absmax:", float(np.abs(states[-1]).max()))


if __name__ == "__main__":
    main()
