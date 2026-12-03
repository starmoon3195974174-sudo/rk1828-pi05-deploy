#!/usr/bin/env python3
"""导出 PI0.5 动作专家单步流匹配前向(18 层)为 ONNX, 供笔记本转换 RKNN3。

契约(docs/prefix_action_interface.md):
- 输入:
    state  [H,32]      当前流状态(首步=噪声)
    t_emb  [1,1024]    正弦时间嵌入(CPU 算好, 10 个时间步各一个常向量)
    k_prefix_i / v_prefix_i  [P,1,256] × 18 层  前缀 K/V(显式张量输入, 不用 Runtime KV cache)
- 输出: velocity [H,32]
- 图内含: time_mlp_in/out+silu → cond; 每层 adaRMSNorm 调制 dense、QKV、RoPE(offset=P, 常量表)、
  与前缀 KV 拼接注意力(无 mask)、门控残差、GELU-tanh MLP; 末尾 ada-norm + action_out_proj
- golden: prefix_action_ref npz 的 velocity(及 noise/t 输入快照)

用法:
  python export_action_step.py --out /userdata/pi05-deploy/results/action_step \
      [--ref-npz .../cpu_vision/prefix_action_ref.npz]
"""
import argparse, json, os
import numpy as np

AROOT = "paligemma_with_expert.gemma_expert.model"
W_A, DEPTH, MLP_A, NH, NKV, HD = 1024, 18, 4096, 8, 1, 256
THETA, EPS = 10000.0, 1e-6
CKPT = "/userdata/pi05-deploy/models/pi05_libero_base/model.safetensors"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--ref-npz", default="/userdata/pi05-deploy/results/prefix_action_ref/cpu_vision/prefix_action_ref.npz")
    ap.add_argument("--opset", type=int, default=17)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    import torch
    import torch.nn.functional as F
    from safetensors import safe_open

    ref = np.load(args.ref_npz)
    P = int(ref["prefix_in"].shape[0])
    noise = torch.from_numpy(ref["noise"].astype(np.float32))   # [H,32]
    H = noise.shape[0]
    t = float(ref["time"][0])

    # 时间嵌入(CPU 语义同 cpu_pi05 config::sinusoidal_time_embedding)
    half_t = W_A // 2
    frac = np.arange(half_t, dtype=np.float64) / (half_t - 1)
    period = 4e-3 * (4.0 / 4e-3) ** frac
    phase = t * 2 * np.pi / period
    t_emb_np = np.concatenate([np.sin(phase), np.cos(phase)])[None, :].astype(np.float32)
    t_emb = torch.from_numpy(t_emb_np)  # [1,1024]

    # 动作 token 的 RoPE 常量表: 位置 P..P+H
    half = HD // 2
    freqs = 1.0 / (THETA ** (2.0 * torch.arange(half, dtype=torch.float32) / HD))
    ang = (P + torch.arange(H, dtype=torch.float32))[:, None] * freqs[None, :]
    cos_t, sin_t = torch.cos(ang)[:, None, :], torch.sin(ang)[:, None, :]  # [H,1,128]

    print("加载动作专家权重(流式)...")
    layers = []
    with safe_open(CKPT, framework="np") as f:
        keys = set(f.keys())
        root = AROOT if AROOT + ".layers.0.input_layernorm.dense.weight" in keys else f"model.{AROOT}"
        g0 = lambda key: (key if key in keys else f"model.{key}")
        time_in = {"w": torch.from_numpy(f.get_tensor(g0("time_mlp_in.weight"))),
                   "b": torch.from_numpy(f.get_tensor(g0("time_mlp_in.bias")))}
        time_out = {"w": torch.from_numpy(f.get_tensor(g0("time_mlp_out.weight"))),
                    "b": torch.from_numpy(f.get_tensor(g0("time_mlp_out.bias")))}
        act_in = {"w": torch.from_numpy(f.get_tensor(g0("action_in_proj.weight"))),
                  "b": torch.from_numpy(f.get_tensor(g0("action_in_proj.bias")))}
        act_out = {"w": torch.from_numpy(f.get_tensor(g0("action_out_proj.weight"))),
                   "b": torch.from_numpy(f.get_tensor(g0("action_out_proj.bias")))}
        fin = {"w": torch.from_numpy(f.get_tensor(g0(f"{root}.norm.dense.weight"))),
               "b": torch.from_numpy(f.get_tensor(g0(f"{root}.norm.dense.bias")))}
        for i in range(DEPTH):
            p = f"{root}.layers.{i}"
            g = lambda s: torch.from_numpy(f.get_tensor(f"{p}.{s}"))
            layers.append({
                "mod_a_w": g("input_layernorm.dense.weight"), "mod_a_b": g("input_layernorm.dense.bias"),
                "q": g("self_attn.q_proj.weight"), "k": g("self_attn.k_proj.weight"),
                "v": g("self_attn.v_proj.weight"), "o": g("self_attn.o_proj.weight"),
                "mod_m_w": g("post_attention_layernorm.dense.weight"), "mod_m_b": g("post_attention_layernorm.dense.bias"),
                "gate": g("mlp.gate_proj.weight"), "up": g("mlp.up_proj.weight"),
                "down": g("mlp.down_proj.weight")})
            print(f"  层 {i+1}/{DEPTH}", flush=True)

    def silu(x):
        return x * torch.sigmoid(x)

    class ActionStep(torch.nn.Module):
        def forward(self, state, t_emb, *prefix_kv):
            cond = silu(t_emb @ time_in["w"].T + time_in["b"])
            cond = silu(cond @ time_out["w"].T + time_out["b"])
            x = state @ act_in["w"].T + act_in["b"]          # [H,1024]
            for i, w in enumerate(layers):
                kp, vp = prefix_kv[2 * i], prefix_kv[2 * i + 1]  # [P,1,256]
                for which in ("att", "mlp"):
                    pass
                m_a = cond @ w["mod_a_w"].T + w["mod_a_b"]        # [1,3072]
                sa, sha, ga = m_a.split(W_A, dim=1)
                h = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + EPS)
                h = h * (1.0 + sa) + sha
                q = (h @ w["q"].T).view(H, NH, HD)
                k = (h @ w["k"].T).view(H, NKV, HD)
                v = (h @ w["v"].T).view(H, NKV, HD)
                q = torch.cat([q[..., :half] * cos_t - q[..., half:] * sin_t,
                               q[..., :half] * sin_t + q[..., half:] * cos_t], -1)
                k = torch.cat([k[..., :half] * cos_t - k[..., half:] * sin_t,
                               k[..., :half] * sin_t + k[..., half:] * cos_t], -1)
                kf = torch.cat([kp, k], 0)                        # [P+H,1,256]
                vf = torch.cat([vp, v], 0)
                kx = kf.transpose(0, 1).repeat_interleave(NH // NKV, 0)
                vx = vf.transpose(0, 1).repeat_interleave(NH // NKV, 0)
                a = F.scaled_dot_product_attention(q.transpose(0, 1), kx, vx)
                x = x + (a.transpose(0, 1).reshape(H, NH * HD) @ w["o"].T) * ga
                m_m = cond @ w["mod_m_w"].T + w["mod_m_b"]
                sm, shm, gm = m_m.split(W_A, dim=1)
                h2 = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + EPS)
                h2 = h2 * (1.0 + sm) + shm
                m = F.gelu(h2 @ w["gate"].T, approximate="tanh") * (h2 @ w["up"].T)
                x = x + (m @ w["down"].T) * gm
            m_f = cond @ fin["w"].T + fin["b"]
            sf, shf, _ = m_f.split(W_A, dim=1)
            y = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + EPS)
            y = y * (1.0 + sf) + shf
            return y @ act_out["w"].T + act_out["b"]

    model = ActionStep().eval()
    prefix_kv = []
    for i in range(DEPTH):
        prefix_kv.append(torch.from_numpy(ref[f"layer{i}_k"].astype(np.float32)))
        prefix_kv.append(torch.from_numpy(ref[f"layer{i}_v"].astype(np.float32)))

    in_names = ["state", "t_emb"] + [f"{kv}_prefix_{i}" for i in range(DEPTH) for kv in ("k", "v")]
    onnx_path = os.path.join(args.out, "action_step.onnx")
    print("导出 ONNX...")
    torch.onnx.export(model, (noise, t_emb, *prefix_kv), onnx_path,
                      input_names=in_names, output_names=["velocity"],
                      opset_version=args.opset, dynamo=False)
    print("导出完成:", onnx_path, f"{os.path.getsize(onnx_path)/1e6:.0f}MB")

    np.save(os.path.join(args.out, "input_state.npy"), noise.numpy())
    np.save(os.path.join(args.out, "input_t_emb.npy"), t_emb_np)
    np.save(os.path.join(args.out, "golden_velocity.npy"), ref["velocity"].astype(np.float32))
    json.dump({"P": P, "H": H, "t": t, "inputs": in_names, "output": "velocity",
               "golden_source": args.ref_npz,
               "note": "golden 对应 cpu_vision 基线; rknn 前缀 KV 版本用 prefix_kv_rknn/ 替换输入可测传导"},
              open(os.path.join(args.out, "meta.json"), "w"), indent=2, ensure_ascii=False)
    print("OK ->", args.out)


if __name__ == "__main__":
    main()
