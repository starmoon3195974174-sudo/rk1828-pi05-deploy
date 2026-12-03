#!/usr/bin/env python3
"""从真实 PI0.5 checkpoint 提取视觉单 block 权重, 纯 NumPy 计算参考输出(golden)。

运行机器: 板端(只需 numpy, 不需要 PyTorch)。
语义对齐(已核验):
- crates/apxinf-model/src/cpu_pi05/model.rs vision() 单 block
- fixtures/pi05_cpu/generate.py 的 PyTorch oracle(LayerNorm eps=1e-6, GELU-tanh, 非因果 SDPA)

产出(--out):
  io_block{N}.npz: hidden_in [256,1152] f32, ref_out, 以及中间量 ln1_out/attn_out/mlp_out
  block{N}_weights.npz: 该 block 全部权重(f32, 原始 [out,in] 布局)
  meta_block{N}.json: 形状/键名/SHA256
"""
import argparse, hashlib, json, struct
import numpy as np

VPREFIX = "paligemma_with_expert.paligemma.model.vision_tower.vision_model"
SUFFIXES = [
    "layer_norm1.weight", "layer_norm1.bias",
    "self_attn.q_proj.weight", "self_attn.q_proj.bias",
    "self_attn.k_proj.weight", "self_attn.k_proj.bias",
    "self_attn.v_proj.weight", "self_attn.v_proj.bias",
    "self_attn.out_proj.weight", "self_attn.out_proj.bias",
    "layer_norm2.weight", "layer_norm2.bias",
    "mlp.fc1.weight", "mlp.fc1.bias",
    "mlp.fc2.weight", "mlp.fc2.bias",
]
W, H, D, EPS = 1152, 16, 72, 1e-6


def load_block_tensors(ckpt, layer):
    with open(ckpt, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
        base = 8 + n
        out = {}
        for s in SUFFIXES:
            key = f"{VPREFIX}.encoder.layers.{layer}.{s}"
            if key not in hdr and f"model.{key}" in hdr:
                key = f"model.{key}"  # LeRobot 包裹前缀变体
            info = hdr[key]
            assert info["dtype"] == "F32", (key, info["dtype"])
            f.seek(base + info["data_offsets"][0])
            buf = f.read(info["data_offsets"][1] - info["data_offsets"][0])
            out[s] = np.frombuffer(buf, dtype="<f4").reshape(info["shape"]).copy()
    return out


def layer_norm(x, w, b):
    mu = x.mean(-1, keepdims=True)
    var = x.var(-1, keepdims=True)  # 有偏方差, 与 torch F.layer_norm 一致
    return (x - mu) / np.sqrt(var + EPS) * w + b


def linear(x, name, w):
    return x @ w[f"{name}.weight"].T + w[f"{name}.bias"]


def gelu_tanh(x):
    return 0.5 * x * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (x + 0.044715 * x ** 3)))


def block_forward(x, w):
    """x: [seq, W] -> [seq, W], 逐阶段返回中间量。"""
    n = x.shape[0]
    h = layer_norm(x, w["layer_norm1.weight"], w["layer_norm1.bias"])
    ln1_out = h.copy()
    q = linear(h, "self_attn.q_proj", w).reshape(n, H, D)
    k = linear(h, "self_attn.k_proj", w).reshape(n, H, D)
    v = linear(h, "self_attn.v_proj", w).reshape(n, H, D)
    # 非因果 SDPA: softmax(qk^T/sqrt(D)) v, 逐头
    q, k, v = (t.transpose(1, 0, 2) for t in (q, k, v))  # [H, n, D]
    scores = q @ k.transpose(0, 2, 1) / np.sqrt(D)
    scores -= scores.max(-1, keepdims=True)
    p = np.exp(scores)
    p /= p.sum(-1, keepdims=True)
    a = (p @ v).transpose(1, 0, 2).reshape(n, W)
    attn_proj = linear(a, "self_attn.out_proj", w)
    x1 = x + attn_proj
    h2 = layer_norm(x1, w["layer_norm2.weight"], w["layer_norm2.bias"])
    mlp_out = linear(gelu_tanh(linear(h2, "mlp.fc1", w)), "mlp.fc2", w)
    x2 = x1 + mlp_out
    return {"ln1_out": ln1_out, "attn_out": attn_proj, "mlp_out": mlp_out}, x2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="/userdata/pi05-deploy/models/pi05_libero_base/model.safetensors")
    ap.add_argument("--layer", type=int, default=0)
    ap.add_argument("--seq-len", type=int, default=256)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default="/userdata/pi05-deploy/results/block_ref")
    args = ap.parse_args()

    import os
    os.makedirs(args.out, exist_ok=True)
    w = load_block_tensors(args.checkpoint, args.layer)

    rng = np.random.default_rng(args.seed)
    hidden_in = rng.standard_normal((args.seq_len, W), dtype=np.float32)

    stages, ref_out = block_forward(hidden_in.astype(np.float64), {k: v.astype(np.float64) for k, v in w.items()})
    # golden 用 float64 计算再存 f32, 避免 numpy-f32 与 torch/onnx 的累加顺序差异污染基准
    ref_out = ref_out.astype(np.float32)

    io_path = f"{args.out}/io_block{args.layer}.npz"
    np.savez(io_path, hidden_in=hidden_in, ref_out=ref_out,
             **{k: v.astype(np.float32) for k, v in stages.items()})
    w_path = f"{args.out}/block{args.layer}_weights.npz"
    np.savez(w_path, **w)

    sha = lambda a: hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
    meta = {
        "checkpoint": args.checkpoint, "layer": args.layer, "seed": args.seed,
        "seq_len": args.seq_len, "width": W, "heads": H, "head_dim": D, "ln_eps": EPS,
        "weight_keys": sorted(f"{VPREFIX}.encoder.layers.{args.layer}.{s}" for s in SUFFIXES),
        "hidden_in_sha256": sha(hidden_in), "ref_out_sha256": sha(ref_out),
        "ref_out_absmax": float(np.abs(ref_out).max()),
        "golden_compute": "numpy float64 -> f32 存储",
    }
    meta_path = f"{args.out}/meta_block{args.layer}.json"
    json.dump(meta, open(meta_path, "w"), indent=2, ensure_ascii=False)
    print("OK")
    print(" io  :", io_path)
    print(" w   :", w_path)
    print(" meta:", meta_path)
    print(f" ref_out absmax = {meta['ref_out_absmax']:.4f}")


if __name__ == "__main__":
    main()
