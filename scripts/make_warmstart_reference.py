#!/usr/bin/env python3
"""Warm-start partial flow 参考实现(NumPy f64)——对齐 ApxInf doc/run_warmstart_with_onestep.md。

机制(官方文档语义):
- replan 缓存: 上一动作块(归一化域)按 replan 步幅移位
- 尾部填充: 重复上一块最后一个动作
- 噪声混合: x_init = alpha*shifted + (1-alpha)*eps, alpha=0.5
- 部分流: t_start = 1 - alpha = 0.5, 默认 1 步去噪(dt = -0.5)

验证场景: 3 次连续 replan(同观测, 数值验证), replan 步幅=5, H=10。
  replan0: 冷启动 10 步(t=1.0..0.1)
  replan1/2: warm-start 1 步(t=0.5)
输出: 每次 replan 的 x_init, 最终动作块, 供卡端同输入对拍。
"""
import json, os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

ALPHA, STRIDE, H = 0.5, 5, 10
NOISE_SEED = 7

# 复用 10 步参考的动作专家单步函数逻辑: 从 make_action_10step_reference 借
# 这里直接内联一个"任意初始状态 + 任意 t 的单步/少步 Euler"计算
def load_expert():
    from safetensors import safe_open
    CKPT = "/userdata/pi05-deploy/models/pi05_libero_base/model.safetensors"
    AROOT = "paligemma_with_expert.gemma_expert.model"
    W_A, DEPTH, NH, NKV, HD = 1024, 18, 8, 1, 256
    THETA, EPS = 10000.0, 1e-6
    ref = np.load(os.environ.get("PREFIX_REF_INST", "/userdata/pi05-deploy/real_image_20261127_162724/prefix_ref_inst/prefix_action_ref.npz"))
    P = int(ref["prefix_in"].shape[0])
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
    kv = [(ref[f"layer{i}_k"].astype(np.float64), ref[f"layer{i}_v"].astype(np.float64)) for i in range(DEPTH)]
    return layers, tm, kv, P


def silu(x): return x / (1 + np.exp(-x))
def gelu(x): return 0.5 * x * (1 + np.tanh(np.sqrt(2 / np.pi) * (x + 0.044715 * x ** 3)))
def ada(x, m):
    sc, sh, gt = np.split(m[0], 3)
    return x / np.sqrt((x * x).mean(-1, keepdims=True) + 1e-6) * (1 + sc) + sh, gt


def make_stepper(layers, tm, kv, P, H):
    NH, NKV, HD, THETA = 8, 1, 256, 10000.0
    half_t = 512
    fracf = np.arange(half_t) / (half_t - 1)
    periods = 4e-3 * (4.0 / 4e-3) ** fracf
    half = HD // 2
    freqs = 1.0 / (THETA ** (2.0 * np.arange(half, dtype=np.float64) / HD))

    def attend(q, kf, vf):
        qT = q.transpose(1, 0, 2)
        kT = kf.transpose(1, 0, 2).repeat(8, 0)
        vT = vf.transpose(1, 0, 2).repeat(8, 0)
        sc = qT @ kT.transpose(0, 2, 1) / np.sqrt(HD)
        sc -= sc.max(-1, keepdims=True)
        p = np.exp(sc); p /= p.sum(-1, keepdims=True)
        return (p @ vT).transpose(1, 0, 2).reshape(H, NH * HD)

    def one_forward(state, t):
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
            kf = np.concatenate([kv[i][0], k], 0); vf = np.concatenate([kv[i][1], v], 0)
            x = x + (attend(q, kf, vf) @ w["o"].T) * ga
            h2, gm = ada(x, cond @ w["mm_w"].T + w["mm_b"])
            x = x + ((gelu(h2 @ w["gate"].T) * (h2 @ w["up"].T)) @ w["down"].T) * gm
        m_f = cond @ tm["fin_w"].T + tm["fin_b"]
        sf, shf, _ = np.split(m_f[0], 3)
        y = x / np.sqrt((x * x).mean(-1, keepdims=True) + 1e-6) * (1 + sf) + shf
        return y @ tm["action_out_proj.weight"].T + tm["action_out_proj.bias"]

    return one_forward


def euler(step_fn, x_init, t_start, steps):
    dt = -t_start / steps
    x = x_init.copy()
    for i in range(steps):
        t = t_start * (1 - i / steps)
        x = x + step_fn(x, t) * dt
    return x


def main():
    out = os.environ.get("OUT_DIR", "/userdata/pi05-deploy/results/warmstart_ref")
    os.makedirs(out, exist_ok=True)
    print("加载动作专家权重...")
    layers, tm, kv, P = load_expert()
    step_fn = make_stepper(layers, tm, kv, P, H)

    rng = np.random.default_rng(NOISE_SEED)
    noise = rng.standard_normal((H, 32), dtype=np.float64)  # 与全链路同一噪声

    results = []
    prev_chunk = None
    for r in range(3):
        if prev_chunk is None:
            x_init, t_start, steps = noise, 1.0, 10  # 冷启动
        else:
            shifted = np.concatenate([prev_chunk[STRIDE:], np.tile(prev_chunk[-1], (STRIDE, 1))], 0)
            eps = rng.standard_normal((H, 32), dtype=np.float64)
            x_init = ALPHA * shifted + (1 - ALPHA) * eps
            t_start, steps = 1.0 - ALPHA, 1  # 部分流 + 单步
        np.save(f"{out}/replan{r}_x_init.npy", x_init.astype(np.float32))
        chunk = euler(step_fn, x_init, t_start, steps)
        np.save(f"{out}/replan{r}_chunk.npy", chunk.astype(np.float32))
        results.append({"replan": r, "t_start": t_start, "steps": steps,
                        "chunk_absmax": float(np.abs(chunk).max())})
        print(f"replan{r}: t_start={t_start} steps={steps} 完成", flush=True)
        prev_chunk = chunk

    json.dump({"alpha": ALPHA, "stride": STRIDE, "H": H, "noise_seed": NOISE_SEED,
               "replans": results}, open(f"{out}/meta.json", "w"), indent=2)
    print("OK ->", out)


if __name__ == "__main__":
    main()
