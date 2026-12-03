#!/usr/bin/env python3
"""阶段2: 真实图像 + 测试 token, 卡端链路与 CPU golden 对拍。
输入: 真实图像目录(prep_real_image.py 产物)。K/V 驻留优化版链路。
"""
import json, os, sys, time
import numpy as np
from safetensors import safe_open

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rknn3_ctypes import Rknn3Model

CONVERTED = "/userdata/pi05-deploy/converted"
VISION = "/userdata/pi05-deploy/vision-full-core8"
CKPT = "/userdata/pi05-deploy/models/pi05_libero_base/model.safetensors"
CARD0, CARD1 = b"0000:01:00.0", b"0001:11:00.0"
DT, H = -0.1, 10
TOKENS = [2, 105, 2364, 107]  # 测试 token(与既有 golden 一致)


def main():
    real_dir = sys.argv[1]                      # real_image_时间戳目录
    out = os.path.join(real_dir, "card_run")
    os.makedirs(out, exist_ok=True)
    imgs = np.load(f"{real_dir}/inputs_img.npy")
    noise = np.load("/userdata/pi05-deploy/e2e_single_card/inputs_noise.npy")

    t0 = time.time()
    m_vis = Rknn3Model(f"{VISION}/vision_full.rknn", f"{VISION}/vision_full.weight", CARD0)
    m_pa = Rknn3Model(f"{CONVERTED}/prefix_chunk_a/prefix_chunk_a.rknn", f"{CONVERTED}/prefix_chunk_a/prefix_chunk_a.weight", CARD0)
    m_pb = Rknn3Model(f"{CONVERTED}/prefix_chunk_b/prefix_chunk_b.rknn", f"{CONVERTED}/prefix_chunk_b/prefix_chunk_b.weight", CARD0)
    m_act = Rknn3Model(f"{CONVERTED}/action_step/action_step.rknn", f"{CONVERTED}/action_step/action_step.weight", CARD1)
    load_s = time.time() - t0
    print(f"常驻加载 {load_s:.1f}s", flush=True)

    t_wall = time.time()
    t0 = time.time(); features = m_vis.run([imgs])[0]; t_vis = (time.time()-t0)*1000
    with safe_open(CKPT, framework="np") as f:
        emb_key = "paligemma_with_expert.paligemma.lm_head.weight"
        emb_key = emb_key if emb_key in f.keys() else f"model.{emb_key}"
        emb = f.get_slice(emb_key)
        tok_rows = np.stack([emb[t] for t in TOKENS]).astype(np.float32) * np.float32(np.sqrt(2048.0))
    prefix_in = np.concatenate([features, tok_rows], 0).astype(np.float32)
    t0 = time.time(); outa = m_pa.run([prefix_in]); t_pa = (time.time()-t0)*1000
    t0 = time.time(); outb = m_pb.run([outa[0]]); t_pb = (time.time()-t0)*1000
    kv = list(outa[1:]) + list(outb)

    state = noise.copy()
    for j, arr in enumerate(kv):
        m_act.set_input(2 + j, arr)
    step_times = []
    for i in range(H):
        tt = 1.0 - i / 10.0
        frac = np.arange(512, dtype=np.float64) / 511
        phase = tt * 2 * np.pi / (4e-3 * 1000.0 ** frac)
        t_emb = np.concatenate([np.sin(phase), np.cos(phase)])[None, :].astype(np.float32)
        t0 = time.time()
        m_act.set_input(0, state)
        m_act.set_input(1, t_emb)
        v = m_act.run_now()[0]
        state = state + v * DT
        step_times.append((time.time()-t0)*1000)
        np.save(f"{out}/velocity_{i}.npy", v)
        np.save(f"{out}/state_{i+1}.npy", state.astype(np.float32))
    t_act = sum(step_times)
    wall = time.time() - t_wall

    np.save(f"{out}/final_action.npy", state.astype(np.float32))
    result = {"load_s": round(load_s, 2), "wall_s": round(wall, 2),
              "vision_ms": round(t_vis, 1), "prefix_a_ms": round(t_pa, 1), "prefix_b_ms": round(t_pb, 1),
              "action_10step_ms": round(t_act, 1), "step_mean_ms": round(float(np.mean(step_times)), 1),
              "scope": "真实图像 + 测试 token(占位), 两视图同一张照片"}
    json.dump(result, open(f"{out}/run_report.json", "w"), indent=2, ensure_ascii=False)
    print(f"视觉 {t_vis:.0f}ms + 前缀 {t_pa+t_pb:.0f}ms + 动作 {t_act:.0f}ms = 墙钟 {wall:.2f}s")
    print("完成 ->", out)


if __name__ == "__main__":
    main()
