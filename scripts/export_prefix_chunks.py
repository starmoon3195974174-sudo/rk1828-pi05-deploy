#!/usr/bin/env python3
"""整段前缀分两块导出(各9层), 避免板端 f32 导出 OOM(单块 ~4GB 权重)。

chunk A: layers 0-8,  输入 prefix_in [516,2048], 输出 hidden_mid + 9×(k,v)
chunk B: layers 9-17, 输入 hidden_mid,           输出 9×(k,v)
hidden_mid 由本脚本 torch f32 前向产出(与 numpy f64 golden 的块级一致性已建立 ~1e-6 rel)。
运行时: A 出 hidden_mid 直接喂 B(K/V 契约与整段版完全一致)。
"""
import argparse, json, os
import numpy as np
import torch
import torch.nn.functional as F

LROOT = "paligemma_with_expert.paligemma.model.language_model"
W, NH, NKV, HD = 2048, 8, 1, 256
THETA, EPS = 10000.0, 1e-6
CKPT = "/userdata/pi05-deploy/models/pi05_libero_base/model.safetensors"


def load_layers(f, keys, idxs):
    root = LROOT if LROOT + ".layers.0.input_layernorm.weight" in keys else f"model.{LROOT}"
    out = []
    for i in idxs:
        p = f"{root}.layers.{i}"
        g = lambda s: torch.from_numpy(f.get_tensor(f"{p}.{s}"))
        out.append({"ln1": g("input_layernorm.weight"),
                    "q": g("self_attn.q_proj.weight"), "k": g("self_attn.k_proj.weight"),
                    "v": g("self_attn.v_proj.weight"), "o": g("self_attn.o_proj.weight"),
                    "ln2": g("post_attention_layernorm.weight"),
                    "gate": g("mlp.gate_proj.weight"), "up": g("mlp.up_proj.weight"),
                    "down": g("mlp.down_proj.weight")})
        print(f"  加载层 {i}", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--ref-npz", default="/userdata/pi05-deploy/results/prefix_action_ref/cpu_vision/prefix_action_ref.npz")
    args = ap.parse_args()
    # 每个 chunk 独立子目录: torch 外部数据 sidecar 同名(_Constant_NNNN), 同目录会互相覆盖!
    dir_a = os.path.join(args.out, "chunk_a")
    dir_b = os.path.join(args.out, "chunk_b")
    os.makedirs(dir_a, exist_ok=True)
    os.makedirs(dir_b, exist_ok=True)

    import torch
    import torch.nn.functional as F
    from safetensors import safe_open

    ref = np.load(args.ref_npz)
    x_in = torch.from_numpy(ref["prefix_in"])  # [P,2048] f32
    P = x_in.shape[0]

    half = HD // 2
    freqs = 1.0 / (THETA ** (2.0 * torch.arange(half, dtype=torch.float32) / HD))
    ang = torch.arange(P, dtype=torch.float32)[:, None] * freqs[None, :]
    cos_t, sin_t = torch.cos(ang), torch.sin(ang)

    class Chunk(torch.nn.Module):
        def __init__(self, layers, out_hidden):
            super().__init__()
            self.layers, self.out_hidden = layers, out_hidden

        def forward(self, x):
            c = cos_t[:, None, :]; s = sin_t[:, None, :]
            outs = []
            for w in self.layers:
                h = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + EPS) * (1.0 + w["ln1"])
                q = (h @ w["q"].T).view(P, NH, HD)
                k = (h @ w["k"].T).view(P, NKV, HD)
                v = (h @ w["v"].T).view(P, NKV, HD)
                q = torch.cat([q[..., :half] * c - q[..., half:] * s,
                               q[..., :half] * s + q[..., half:] * c], -1)
                k = torch.cat([k[..., :half] * c - k[..., half:] * s,
                               k[..., :half] * s + k[..., half:] * c], -1)
                kx = k.transpose(0, 1).repeat_interleave(NH // NKV, 0)
                vx = v.transpose(0, 1).repeat_interleave(NH // NKV, 0)
                a = F.scaled_dot_product_attention(q.transpose(0, 1), kx, vx)
                x = x + a.transpose(0, 1).reshape(P, NH * HD) @ w["o"].T
                h2 = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + EPS) * (1.0 + w["ln2"])
                m = F.gelu(h2 @ w["gate"].T, approximate="tanh") * (h2 @ w["up"].T)
                x = x + m @ w["down"].T
                outs += [k, v]
            return ((x, *outs) if self.out_hidden else tuple(outs))

    with safe_open(CKPT, framework="np") as f:
        keys = set(f.keys())
        print("== chunk A (layers 0-8) ==")
        layers_a = load_layers(f, keys, range(0, 9))
    model_a = Chunk(layers_a, True).eval()
    with torch.no_grad():
        res_a = model_a(x_in.clone())
    hidden_mid = res_a[0]
    np.save(os.path.join(args.out, "hidden_mid.npy"), hidden_mid.numpy().astype(np.float32))

    outa = ["hidden_mid"] + [f"{kv}_layer{i}" for i in range(0, 9) for kv in ("k", "v")]
    print("导出 chunk A ...", flush=True)
    torch.onnx.export(model_a, (x_in,), os.path.join(dir_a, "prefix_chunk_a.onnx"),
                      input_names=["prefix_in"], output_names=outa, opset_version=17, dynamo=False)
    del model_a, layers_a, res_a
    import gc; gc.collect()

    with safe_open(CKPT, framework="np") as f:
        keys = set(f.keys())
        print("== chunk B (layers 9-17) ==")
        layers_b = load_layers(f, keys, range(9, 18))
    model_b = Chunk(layers_b, False).eval()
    outb = [f"{kv}_layer{i}" for i in range(9, 18) for kv in ("k", "v")]
    print("导出 chunk B ...", flush=True)
    torch.onnx.export(model_b, (hidden_mid,), os.path.join(dir_b, "prefix_chunk_b.onnx"),
                      input_names=["hidden_mid"], output_names=outb, opset_version=17, dynamo=False)

    # 固定输入与 golden
    np.save(os.path.join(args.out, "input0.npy"), x_in.numpy().astype(np.float32))
    for i in range(18):
        np.save(os.path.join(args.out, f"golden_k_layer{i}.npy"), ref[f"layer{i}_k"].astype(np.float32))
        np.save(os.path.join(args.out, f"golden_v_layer{i}.npy"), ref[f"layer{i}_v"].astype(np.float32))
    json.dump({"P": P, "chunks": {"a": "layers 0-8, in=prefix_in, out=hidden_mid+9KV",
                                  "b": "layers 9-17, in=hidden_mid, out=9KV"},
               "golden_source": args.ref_npz,
               "note": "hidden_mid 为 torch f32 前向产物, 同时是 chunk B 的输入与 golden"},
              open(os.path.join(args.out, "meta.json"), "w"), indent=2, ensure_ascii=False)
    print("OK ->", args.out)


if __name__ == "__main__":
    main()
