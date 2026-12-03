#!/usr/bin/env python3
"""导出 PI0.5 前缀 LM 单个真实层(layer N)为 ONNX, 供笔记本转换 RKNN3。

语义: docs/prefix_action_interface.md; golden 复用 make_prefix_action_reference.py 产物。
设计要点(转换友好):
- 固定前缀长度 P(默认 516 = 512 视觉 + 4 token), 全程静态形状
- RoPE 的 cos/sin 表预计算为图内常量(P 固定 → 表固定), 避免 NPU 上 Range/Pow
- RMSNorm 保留 (1+w) 乘子(Gemma 语义), 与 cpu_pi05 的加载时折叠数学等价
- 输出三个张量: hidden_out [P,2048], k_out [P,1,256], v_out [P,1,256](post-RoPE)

产物(--out):
  prefix_layer{N}.onnx / input0.npy / golden_hidden.npy / golden_k.npy / golden_v.npy
  repro.md(复现命令)
"""
import argparse, json, os
import numpy as np

LROOT = "paligemma_with_expert.paligemma.model.language_model"
W, D, MLP, NH, NKV, HD = 2048, 18, 16384, 8, 1, 256
THETA, EPS = 10000.0, 1e-6


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="/userdata/pi05-deploy/models/pi05_libero_base/model.safetensors")
    ap.add_argument("--layer", type=int, default=0)
    ap.add_argument("--ref-npz", default="/userdata/pi05-deploy/results/prefix_action_ref/cpu_vision/prefix_action_ref.npz",
                    help="golden 来源(make_prefix_action_reference.py 产物)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--opset", type=int, default=17)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    import torch
    import torch.nn.functional as F
    from safetensors import safe_open

    p = f"{LROOT}.layers.{args.layer}"
    with safe_open(args.checkpoint, framework="np") as f:
        keys = set(f.keys())
        pp = p if p + ".input_layernorm.weight" in keys else f"model.{p}"
        g = lambda s: torch.from_numpy(f.get_tensor(f"{pp}.{s}"))
        w = {
            "ln1": g("input_layernorm.weight"),
            "q": g("self_attn.q_proj.weight"), "k": g("self_attn.k_proj.weight"),
            "v": g("self_attn.v_proj.weight"), "o": g("self_attn.o_proj.weight"),
            "ln2": g("post_attention_layernorm.weight"),
            "gate": g("mlp.gate_proj.weight"), "up": g("mlp.up_proj.weight"),
            "down": g("mlp.down_proj.weight"),
        }

    ref = np.load(args.ref_npz)
    x_in = torch.from_numpy(ref["prefix_in"])          # [P, 2048] f32 golden 输入
    golden_k = torch.from_numpy(ref[f"layer{args.layer}_k"])  # [P,1,256]
    golden_v = torch.from_numpy(ref[f"layer{args.layer}_v"])
    P = x_in.shape[0]

    # RoPE 常量表(offset=0)
    half = HD // 2
    freqs = 1.0 / (THETA ** (2.0 * torch.arange(half, dtype=torch.float32) / HD))
    ang = torch.arange(P, dtype=torch.float32)[:, None] * freqs[None, :]  # [P, half]
    cos_t, sin_t = torch.cos(ang), torch.sin(ang)

    class PrefixLayer(torch.nn.Module):
        def forward(self, x):
            def rms(t, s):
                return t * torch.rsqrt(t.pow(2).mean(-1, keepdim=True) + EPS) * (1.0 + s)
            h = rms(x, w["ln1"])
            q = (h @ w["q"].T).view(P, NH, HD)
            k = (h @ w["k"].T).view(P, NKV, HD)
            v = (h @ w["v"].T).view(P, NKV, HD)
            c = cos_t[:, None, :]; s = sin_t[:, None, :]
            q = torch.cat([q[..., :half] * c - q[..., half:] * s,
                           q[..., :half] * s + q[..., half:] * c], -1)
            k = torch.cat([k[..., :half] * c - k[..., half:] * s,
                           k[..., :half] * s + k[..., half:] * c], -1)
            kx = k.transpose(0, 1).repeat_interleave(NH // NKV, 0)  # [NH,P,HD] 显式扩展
            vx = v.transpose(0, 1).repeat_interleave(NH // NKV, 0)
            a = F.scaled_dot_product_attention(q.transpose(0, 1), kx, vx)
            a = a.transpose(0, 1).reshape(P, NH * HD)
            x = x + a @ w["o"].T
            h2 = rms(x, w["ln2"])
            m = F.gelu(h2 @ w["gate"].T, approximate="tanh") * (h2 @ w["up"].T)
            x = x + m @ w["down"].T
            return x, k, v

    model = PrefixLayer().eval()
    with torch.no_grad():
        hidden, k_out, v_out = model(x_in.clone())

    # 与 golden K/V 对拍(自检)
    dk = (k_out - golden_k).abs().max().item()
    dv = (v_out - golden_v).abs().max().item()
    print(f"自检: |k-golden|max={dk:.3e} |v-golden|max={dv:.3e} (f32 vs f64-golden, 应 <1e-3)")

    onnx_path = os.path.join(args.out, f"prefix_layer{args.layer}.onnx")
    torch.onnx.export(
        model, (x_in,), onnx_path,
        input_names=["prefix_in"], output_names=["hidden_out", "k_out", "v_out"],
        opset_version=args.opset, dynamo=False)

    np.save(os.path.join(args.out, "input0.npy"), x_in.numpy().astype(np.float32))
    np.save(os.path.join(args.out, "golden_hidden.npy"), hidden.numpy().astype(np.float32))
    np.save(os.path.join(args.out, "golden_k.npy"), k_out.numpy().astype(np.float32))
    np.save(os.path.join(args.out, "golden_v.npy"), v_out.numpy().astype(np.float32))

    repro = f"""# prefix layer {args.layer} 复现
转换(WSL2): python convert_onnx_to_rknn.py --onnx prefix_layer{args.layer}.onnx --out out/ --dtype float16 --core-num 8
板端: rknn3_model_test prefix_layer{args.layer}.rknn prefix_layer{args.layer}.weight 0xff input0.npy "golden_hidden.npy#golden_k.npy#golden_v.npy" 0 20
golden 来源: {args.ref_npz} (NumPy f64 参考, cpu_vision 基线)
注意: 输出顺序 hidden_out, k_out, v_out; golden 用 '#' 分隔按序对应。
"""
    open(os.path.join(args.out, "repro.md"), "w").write(repro)
    json.dump({"layer": args.layer, "P": P, "onnx": onnx_path,
               "selfcheck": {"k_maxabs": dk, "v_maxabs": dv}},
              open(os.path.join(args.out, "meta.json"), "w"), indent=2)
    print("OK ->", args.out)


if __name__ == "__main__":
    main()
