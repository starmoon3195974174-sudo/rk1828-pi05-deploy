#!/usr/bin/env python3
"""导出 PI0.5 视觉编码器单个 Transformer block 为 ONNX,并生成固定输入与参考输出。

运行机器: Windows WSL2 Ubuntu x86_64(转换开发机)。不要在板端运行。

语义严格对齐 ApxInf 仓库证据:
- crates/apxinf-model/src/cpu_pi05/model.rs  vision() 的单 block 前向
- crates/apxinf-model/tests/fixtures/pi05_cpu/generate.py  独立 PyTorch oracle

block 前向(pre-LN SigLIP, 非因果注意力, GELU-tanh):
    h  = LayerNorm(x, ln1.w, ln1.b, eps=1e-6)
    q  = h @ q_proj^T + b  -> [n, heads, head_dim]
    k, v 同理
    a  = SDPA(q, k, v)            # scale=1/sqrt(head_dim), 无 mask
    x  = x + (a @ out_proj^T + b)
    h2 = LayerNorm(x, ln2.w, ln2.b, eps=1e-6)
    x  = x + (gelu_tanh(h2 @ fc1^T + b1) @ fc2^T + b2)

权重键名(LeRobot/OpenPI checkpoint, 可能带 'model.' 前缀):
  paligemma_with_expert.paligemma.model.vision_tower.vision_model.encoder.layers.{i}.*
  - layer_norm1.{weight,bias}
  - self_attn.{q_proj,k_proj,v_proj,out_proj}.{weight,bias}
  - layer_norm2.{weight,bias}
  - mlp.{fc1,fc2}.{weight,bias}
HF 线性层为 [out, in] 布局, 与 F.linear 一致, 导出时原样使用。

产物(--out 目录):
  vision_block{i}.onnx     静态形状 [seq, width] -> [seq, width], FP32
  io_block{i}.npz          hidden_in [seq,width] f32, ref_out [seq,width] f32
  meta_block{i}.json       形状/键名/SHA256/超参记录
"""
import argparse, hashlib, json, os
import numpy as np

# 权重键名前缀(已核验 crates/apxinf-model/src/cpu_pi05/weights.rs)
VPREFIX = "paligemma_with_expert.paligemma.model.vision_tower.vision_model"


def find_prefix(keys, layer):
    """兼容 LeRobot 的 'model.' 包裹前缀。"""
    for pre in ("", "model."):
        p = f"{pre}{VPREFIX}.encoder.layers.{layer}"
        if p + ".layer_norm1.weight" in keys:
            return p
    raise KeyError(f"找不到 layer {layer} 的权重键; 实际键示例: {sorted(keys)[:5]}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="/userdata/pi05-deploy/models/pi05_libero_base/model.safetensors",
                    help="PI0.5 model.safetensors 路径")
    ap.add_argument("--layer", type=int, default=0, help="导出第几层 vision block(0..26)")
    ap.add_argument("--out", default="/userdata/pi05-deploy/results/block_ref", help="输出目录")
    ap.add_argument("--seq-len", type=int, default=256, help="patch 数(224/14=16 -> 256)")
    ap.add_argument("--width", type=int, default=1152)
    ap.add_argument("--heads", type=int, default=16)
    ap.add_argument("--head-dim", type=int, default=72)
    ap.add_argument("--seed", type=int, default=7, help="固定输入的随机种子")
    ap.add_argument("--opset", type=int, default=17)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    import torch
    import torch.nn.functional as F
    from safetensors import safe_open

    # 1) 惰性读取该 block 权重(不加载整个 checkpoint)
    wanted_suffixes = [
        "layer_norm1.weight", "layer_norm1.bias",
        "self_attn.q_proj.weight", "self_attn.q_proj.bias",
        "self_attn.k_proj.weight", "self_attn.k_proj.bias",
        "self_attn.v_proj.weight", "self_attn.v_proj.bias",
        "self_attn.out_proj.weight", "self_attn.out_proj.bias",
        "layer_norm2.weight", "layer_norm2.bias",
        "mlp.fc1.weight", "mlp.fc1.bias",
        "mlp.fc2.weight", "mlp.fc2.bias",
    ]
    with safe_open(args.checkpoint, framework="pt") as f:
        keys = set(f.keys())
        p = find_prefix(keys, args.layer)
        w = {s: f.get_tensor(f"{p}.{s}").float() for s in wanted_suffixes}

    W, H, D = args.width, args.heads, args.head_dim
    assert w["self_attn.q_proj.weight"].shape == (W, W), w["self_attn.q_proj.weight"].shape
    assert w["mlp.fc1.weight"].shape[1] == W

    def ln(x, name):
        return F.layer_norm(x, (W,), w[f"{name}.weight"], w[f"{name}.bias"], 1e-6)

    def lin(x, name):
        return F.linear(x, w[f"{name}.weight"], w[f"{name}.bias"])

    class VisionBlock(torch.nn.Module):
        def forward(self, x):  # x: [seq, width]
            h = ln(x, "layer_norm1")
            n = x.shape[0]
            q = lin(h, "self_attn.q_proj").view(n, H, D).transpose(0, 1)  # [H,n,D]
            k = lin(h, "self_attn.k_proj").view(n, H, D).transpose(0, 1)
            v = lin(h, "self_attn.v_proj").view(n, H, D).transpose(0, 1)
            a = F.scaled_dot_product_attention(q, k, v)  # 非因果, scale=1/sqrt(D)
            a = a.transpose(0, 1).reshape(n, W)
            x = x + lin(a, "self_attn.out_proj")
            x = x + lin(F.gelu(lin(ln(x, "layer_norm2"), "mlp.fc1"), approximate="tanh"), "mlp.fc2")
            return x

    # 2) 固定输入: 优先复用 NumPy golden 的 hidden_in(三向对拍同一输入)
    io_path = os.path.join(args.out, f"io_block{args.layer}.npz")
    if os.path.exists(io_path):
        hidden_in = torch.from_numpy(np.load(io_path)["hidden_in"].astype(np.float32))
        print(f" 复用 golden 输入: {io_path}")
    else:
        g = torch.Generator().manual_seed(args.seed)
        hidden_in = torch.randn(args.seq_len, W, generator=g, dtype=torch.float32)

    model = VisionBlock().eval()
    with torch.no_grad():
        ref_out = model(hidden_in.clone())

    # 3) 导出 ONNX(静态形状)
    onnx_path = os.path.join(args.out, f"vision_block{args.layer}.onnx")
    torch.onnx.export(
        model, (hidden_in,), onnx_path,
        input_names=["hidden_in"], output_names=["hidden_out"],
        opset_version=args.opset, dynamo=False,
    )

    # 4) 保存 torch 自身输出(独立文件, 不覆盖 numpy golden), 便于 torch/numpy 互验
    torch_path = os.path.join(args.out, f"torch_ref_block{args.layer}.npz")
    np.savez(torch_path,
             hidden_in=hidden_in.numpy().astype(np.float32),
             torch_out=ref_out.numpy().astype(np.float32))

    def sha256(b): return hashlib.sha256(b).hexdigest()
    meta = {
        "checkpoint": os.path.abspath(args.checkpoint),
        "layer": args.layer,
        "weight_prefix": p,
        "weight_keys": sorted(f"{p}.{s}" for s in wanted_suffixes),
        "seq_len": args.seq_len, "width": W, "heads": H, "head_dim": D,
        "seed": args.seed, "opset": args.opset,
        "onnx_sha256": sha256(open(onnx_path, "rb").read()),
        "hidden_in_sha256": sha256(hidden_in.numpy().tobytes()),
        "ref_out_sha256": sha256(ref_out.numpy().tobytes()),
        "ref_out_absmax": float(ref_out.abs().max()),
    }
    meta_path = os.path.join(args.out, f"meta_block{args.layer}.json")
    json.dump(meta, open(meta_path, "w"), indent=2, ensure_ascii=False)
    print("OK")
    print(" onnx:", onnx_path)
    print(" torch_ref:", torch_path)
    print(" meta:", meta_path)
    print(f" ref_out absmax = {meta['ref_out_absmax']:.4f}")


if __name__ == "__main__":
    main()
