#!/usr/bin/env python3
"""导出 PI0.5 完整视觉编码器(SigLIP-SO400M, 27层)为 ONNX, 并测板端 CPU 基线时延。

运行机器: 板端 venv(torch CPU)。内存: 视觉塔 ~0.4B 参数 f32 ≈ 1.7GB, 安全。

覆盖链路(已核验 cpu_pi05/model.rs + fixtures oracle):
  uint8 RGB [views,224,224,3] -> /255*2-1 -> conv2d(stride=14) -> +pos_embed
  -> 27 × block(pre-LN, 非因果SDPA, GELU-tanh MLP)
  -> post_layernorm -> multimodal_projector(1152->2048)
  输出: [views*256, 2048] f32

产物(--out):
  vision_full.onnx           输入 patches 已归一化 [-1,1] 的 f32 [views,256,588]... 见下
  实际上为避免 NPU 不支持的 conv 变体, 导出从"归一化图像"开始, conv 用 GEMM 形式:
  输入: imgs_norm [views,3,224,224] f32 (已做 x*(2/255)-1)
  内部: unfold 成 [views*256, 588] 后接 patch_embedding GEMM(等价 conv stride=14)
  io_full.npz                固定输入 + f64 参考输出
  meta_full.json / cpu_bench.json
"""
import argparse, hashlib, json, os, time
import numpy as np

VPREFIX = "paligemma_with_expert.paligemma.model.vision_tower.vision_model"
PROJ = "paligemma_with_expert.paligemma.model.multi_modal_projector.linear"
W, H, D, DEPTH, MLP, EPS = 1152, 16, 72, 27, 4304, 1e-6
PATCH, IMG, VIEWS = 14, 224, 2
NPATCH = (IMG // PATCH) ** 2  # 256


def load_weights(ckpt):
    import json as j, struct
    want = {}
    with open(ckpt, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = j.loads(f.read(n))
        base = 8 + n
        keys = [k for k in hdr if k != "__metadata__" and
                (k.startswith(VPREFIX) or k.startswith(f"model.{VPREFIX}") or
                 k.startswith(PROJ) or k.startswith(f"model.{PROJ}"))]
        # 只要 vision 塔 + projector, 不碰语言模型大头
        keys = [k for k in keys if "language_model" not in k or "vision_tower" in k]
        keys = [k for k in keys if "vision_tower" in k or "multi_modal_projector" in k]
        for k in keys:
            info = hdr[k]
            assert info["dtype"] == "F32", (k, info["dtype"])
            f.seek(base + info["data_offsets"][0])
            buf = f.read(info["data_offsets"][1] - info["data_offsets"][0])
            kk = k[len("model."):] if k.startswith("model.") else k
            want[kk] = np.frombuffer(buf, dtype="<f4").reshape(info["shape"]).copy()
    return want


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="/userdata/pi05-deploy/models/pi05_libero_base/model.safetensors")
    ap.add_argument("--out", default="/userdata/pi05-deploy/results/vision_full")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--bench", type=int, default=3, help="CPU 基线计时次数(0=跳过)")
    ap.add_argument("--skip-onnx", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    import torch
    import torch.nn.functional as F

    w = load_weights(args.checkpoint)
    print(f"加载 vision 权重 {len(w)} 个张量")

    class VisionTower(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w = {k: torch.from_numpy(v) for k, v in w.items()}

        def lin(self, x, key):
            return F.linear(x, self.w[key + ".weight"], self.w.get(key + ".bias"))

        def ln(self, x, key):
            return F.layer_norm(x, (W,), self.w[key + ".weight"], self.w[key + ".bias"], EPS)

        def forward(self, imgs):  # imgs: [views,3,224,224] f32 已归一化
            p = VP + ".embeddings"
            patches = imgs.unfold(2, PATCH, PATCH).unfold(3, PATCH, PATCH)
            # [views,3,16,16,14,14] -> [views,256,3,14,14] -> [views,256,588]
            patches = patches.reshape(VIEWS, 3, NPATCH, PATCH, PATCH).permute(0, 2, 1, 3, 4)
            patches = patches.reshape(VIEWS * NPATCH, 3 * PATCH * PATCH)
            # patch_embedding 是 conv 权重 [1152,3,14,14], 摊平成 GEMM [1152,588] 再转置
            pw = self.w[p + ".patch_embedding.weight"].reshape(W, -1)
            x = patches @ pw.T + self.w[p + ".patch_embedding.bias"]
            # 位置表是每视图 [256,1152], x 为 [views*256,1152], 按视图平铺(对齐 cpu_pi05 的 i%(n*width) 语义)
            x = x + self.w[p + ".position_embedding.weight"].repeat(VIEWS, 1)
            for i in range(DEPTH):
                lp = f"{VPREFIX}.encoder.layers.{i}"
                h = self.ln(x, lp + ".layer_norm1")
                n = x.shape[0]
                q = self.lin(h, lp + ".self_attn.q_proj").view(n, H, D).transpose(0, 1)
                k = self.lin(h, lp + ".self_attn.k_proj").view(n, H, D).transpose(0, 1)
                v = self.lin(h, lp + ".self_attn.v_proj").view(n, H, D).transpose(0, 1)
                # 每视图独立注意力: [H, views*256, D] -> 分视图
                a = F.scaled_dot_product_attention(
                    q.view(H, VIEWS, NPATCH, D).reshape(H * VIEWS, NPATCH, D),
                    k.view(H, VIEWS, NPATCH, D).reshape(H * VIEWS, NPATCH, D),
                    v.view(H, VIEWS, NPATCH, D).reshape(H * VIEWS, NPATCH, D))
                a = a.view(H, VIEWS * NPATCH, D).transpose(0, 1).reshape(n, W)
                x = x + self.lin(a, lp + ".self_attn.out_proj")
                x = x + self.lin(F.gelu(self.lin(self.ln(x, lp + ".layer_norm2"),
                                                 lp + ".mlp.fc1"), approximate="tanh"),
                                 lp + ".mlp.fc2")
            x = self.ln(x, VP + ".post_layernorm")
            return self.lin(x, PROJ)  # [views*256, 2048]

    VP = VPREFIX
    model = VisionTower().eval()

    g = torch.Generator().manual_seed(args.seed)
    imgs = torch.rand(VIEWS, 3, IMG, IMG, generator=g) * 2.0 - 1.0  # 模拟已归一化输入

    with torch.no_grad():
        ref = model(imgs.clone())

    io_path = f"{args.out}/io_full.npz"
    np.savez(io_path, imgs_norm=imgs.numpy().astype(np.float32),
             ref_out=ref.numpy().astype(np.float32))

    meta = {"checkpoint": args.checkpoint, "seed": args.seed, "views": VIEWS,
            "img": IMG, "patch": PATCH, "depth": DEPTH, "width": W,
            "out_shape": list(ref.shape),
            "ref_out_sha256": hashlib.sha256(ref.numpy().tobytes()).hexdigest(),
            "ref_out_absmax": float(ref.abs().max())}
    json.dump(meta, open(f"{args.out}/meta_full.json", "w"), indent=2)
    print(f"参考输出 {tuple(ref.shape)}, absmax={meta['ref_out_absmax']:.3f}")

    if args.bench > 0:
        times = []
        with torch.no_grad():
            for _ in range(args.bench):
                t0 = time.perf_counter()
                model(imgs)
                times.append((time.perf_counter() - t0) * 1000)
        bench = {"threads": torch.get_num_threads(), "times_ms": times,
                 "min_ms": min(times), "mean_ms": sum(times) / len(times)}
        json.dump(bench, open(f"{args.out}/cpu_bench.json", "w"), indent=2)
        print(f"CPU 基线({args.bench}次): min={min(times):.0f}ms mean={bench['mean_ms']:.0f}ms")

    if not args.skip_onnx:
        onnx_path = f"{args.out}/vision_full.onnx"
        torch.onnx.export(model, (imgs,), onnx_path,
                          input_names=["imgs_norm"], output_names=["features"],
                          opset_version=17, dynamo=False)
        print(" onnx:", onnx_path, f"{os.path.getsize(onnx_path)/1e6:.0f}MB")


if __name__ == "__main__":
    main()
