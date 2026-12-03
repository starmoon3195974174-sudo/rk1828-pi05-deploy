#!/usr/bin/env python3
"""真实图像实验: 预处理 + torch CPU 视觉参考 + 前缀 golden 生成入口。

- 输入: /userdata/aicp_test_aarch64/test.jpg
- 预处理(沿用 cpu_pi05 已验证链路): 缩放到 224×224, RGB, x*(2/255)-1, 两视图复用同一张(注明)
- 输出到 --out(带时间戳由调用方给):
    inputs_img.npy      [2,3,224,224] f32(两视图同图)
    vision_real.npy     torch f32 视觉塔输出 [512,2048](CPU 参考特征)
"""
import argparse, json, os
import numpy as np
from PIL import Image

IMG = "/userdata/aicp_test_aarch64/test.jpg"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    img = Image.open(IMG).convert("RGB").resize((224, 224), Image.BILINEAR)
    arr = np.asarray(img, dtype=np.float32)          # [224,224,3]
    norm = (img := None, arr * (2.0 / 255.0) - 1.0)[1]  # [-1,1]
    views = np.stack([norm, norm], 0).transpose(0, 3, 1, 2)  # [2,3,224,224] NCHW
    np.save(f"{args.out}/inputs_img.npy", views.astype(np.float32))
    json.dump({"source": IMG, "note": "单张照片两视图复用", "preprocess": "resize224 bilinear, RGB, x*2/255-1",
               "shape": list(views.shape)}, open(f"{args.out}/inputs_img.meta.json", "w"), ensure_ascii=False)
    print("输入已存:", f"{args.out}/inputs_img.npy", views.shape)

    # torch 视觉塔(复用导出脚本里的实现, 直接 import 模块跑)
    import sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    print("计算 CPU 视觉参考特征(torch f32, ~5s)...")
    import importlib.util
    spec = importlib.util.spec_from_file_location("evf", os.path.join(os.path.dirname(os.path.abspath(__file__)), "export_vision_full.py"))
    # export_vision_full 的 main 不适合复用, 这里内联视觉前向
    import torch
    import torch.nn.functional as F
    from safetensors import safe_open
    CKPT = "/userdata/pi05-deploy/models/pi05_libero_base/model.safetensors"
    VP = "paligemma_with_expert.paligemma.model.vision_tower.vision_model"
    PROJ = "paligemma_with_expert.paligemma.model.multi_modal_projector.linear"
    W, HH, D, DEPTH, PATCH = 1152, 16, 72, 27, 14
    with safe_open(CKPT, framework="np") as f:
        keys = set(f.keys())
        root = VP if VP + ".embeddings.patch_embedding.weight" in keys else f"model.{VP}"
        g = lambda k: torch.from_numpy(f.get_tensor(k))
        wpe = g(f"{root}.embeddings.patch_embedding.weight")
        bpe = g(f"{root}.embeddings.patch_embedding.bias")
        pos = g(f"{root}.embeddings.position_embedding.weight")
        blocks = []
        for i in range(DEPTH):
            p = f"{root}.encoder.layers.{i}"
            blocks.append({s: g(f"{p}.{s}") for s in [
                "layer_norm1.weight", "layer_norm1.bias", "self_attn.q_proj.weight", "self_attn.q_proj.bias",
                "self_attn.k_proj.weight", "self_attn.k_proj.bias", "self_attn.v_proj.weight", "self_attn.v_proj.bias",
                "self_attn.out_proj.weight", "self_attn.out_proj.bias",
                "layer_norm2.weight", "layer_norm2.bias", "mlp.fc1.weight", "mlp.fc1.bias", "mlp.fc2.weight", "mlp.fc2.bias"]})
        post_w = g(f"{root}.post_layernorm.weight"); post_b = g(f"{root}.post_layernorm.bias")
        proj_w = g(f"{root.replace('vision_tower.vision_model','')}"[:-1] + ".multi_modal_projector.linear.weight") if False else g("paligemma_with_expert.paligemma.model.multi_modal_projector.linear.weight")
        proj_b = g("paligemma_with_expert.paligemma.model.multi_modal_projector.linear.bias")

    x = torch.from_numpy(views)
    patches = x.unfold(2, PATCH, PATCH).unfold(3, PATCH, PATCH)  # [2,3,16,16,14,14]
    patches = patches.reshape(2, 3, 256, PATCH, PATCH).permute(0, 2, 1, 3, 4).reshape(512, 3 * PATCH * PATCH)
    pw = wpe.reshape(W, -1)
    h = patches @ pw.T + bpe
    h = h + pos.repeat(2, 1)
    with torch.no_grad():
        for b in blocks:
            hn = F.layer_norm(h, (W,), b["layer_norm1.weight"], b["layer_norm1.bias"], 1e-6)
            n = h.shape[0]
            q = F.linear(hn, b["self_attn.q_proj.weight"], b["self_attn.q_proj.bias"]).view(n, HH, D).transpose(0, 1)
            k = F.linear(hn, b["self_attn.k_proj.weight"], b["self_attn.k_proj.bias"]).view(n, HH, D).transpose(0, 1)
            v = F.linear(hn, b["self_attn.v_proj.weight"], b["self_attn.v_proj.bias"]).view(n, HH, D).transpose(0, 1)
            qv = q.view(HH, 2, 256, D).reshape(HH * 2, 256, D)
            kv = k.view(HH, 2, 256, D).reshape(HH * 2, 256, D)
            vv = v.view(HH, 2, 256, D).reshape(HH * 2, 256, D)
            a = F.scaled_dot_product_attention(qv, kv, vv).view(HH, 2, 256, D).view(HH, n, D).transpose(0, 1).reshape(n, W)
            h = h + F.linear(a, b["self_attn.out_proj.weight"], b["self_attn.out_proj.bias"])
            h2 = F.layer_norm(h, (W,), b["layer_norm2.weight"], b["layer_norm2.bias"], 1e-6)
            h = h + F.linear(F.gelu(F.linear(h2, b["mlp.fc1.weight"], b["mlp.fc1.bias"]), approximate="tanh"),
                             b["mlp.fc2.weight"], b["mlp.fc2.bias"])
        h = F.layer_norm(h, (W,), post_w, post_b, 1e-6)
        feats = F.linear(h, proj_w, proj_b)
    np.save(f"{args.out}/vision_real.npy", feats.numpy().astype(np.float32))
    print("视觉参考特征已存:", f"{args.out}/vision_real.npy", tuple(feats.shape), "absmax=%.2f" % float(feats.abs().max()))


if __name__ == "__main__":
    main()
