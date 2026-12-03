#!/usr/bin/env python3
"""里程碑 D-FFI: 单卡常驻 10 步端到端(rknn3_ctypes 常驻封装)。

与 run_e2e_single_card.py 同链路、同输入、同调度, 但模型只 init 一次。
对比报告与 compare_e2e.py 兼容(输出写同结构目录)。
"""
import json, os, sys, time
import numpy as np
from safetensors import safe_open

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rknn3_ctypes import Rknn3Model

ROOT = "/userdata/pi05-deploy/e2e_ffi"
CONVERTED = "/userdata/pi05-deploy/converted"
VISION = "/userdata/pi05-deploy/vision-full-core8"
CKPT = "/userdata/pi05-deploy/models/pi05_libero_base/model.safetensors"
REF = "/userdata/pi05-deploy/results/prefix_action_ref/cpu_vision/prefix_action_ref.npz"
VISION_IO = "/userdata/pi05-deploy/results/vision_full/io_full.npz"
TOKENS = [2, 105, 2364, 107]
H, DT = 10, -0.1
CARD = b"0000:01:00.0"
CARD2 = b"0001:11:00.0"  # 动作专家: 单卡显存放不下四个常驻模型(实测 model_init -3), 拆到卡1


def timed(name, fn):
    t0 = time.time()
    r = fn()
    dt = time.time() - t0
    print(f"[{name}] {dt*1000:.0f}ms", flush=True)
    return r, dt


def main():
    os.makedirs(ROOT, exist_ok=True)
    ref = np.load(REF)
    timing = {}
    t_all = time.time()

    # ── 常驻加载(一次性) ──
    t0 = time.time()
    m_vis = Rknn3Model(f"{VISION}/vision_full.rknn", f"{VISION}/vision_full.weight", CARD)
    m_pa = Rknn3Model(f"{CONVERTED}/prefix_chunk_a/prefix_chunk_a.rknn",
                      f"{CONVERTED}/prefix_chunk_a/prefix_chunk_a.weight", CARD)
    m_pb = Rknn3Model(f"{CONVERTED}/prefix_chunk_b/prefix_chunk_b.rknn",
                      f"{CONVERTED}/prefix_chunk_b/prefix_chunk_b.weight", CARD)
    m_act = Rknn3Model(f"{CONVERTED}/action_step/action_step.rknn",
                       f"{CONVERTED}/action_step/action_step.weight", CARD2)
    timing["load_all_s"] = round(time.time() - t0, 2)
    print(f"模型常驻加载: {timing['load_all_s']}s (卡0: vis+pa+pb, 卡1: act)", flush=True)

    # ── 输入(与 subprocess 版同文件) ──
    imgs = np.load("/userdata/pi05-deploy/e2e_single_card/inputs_imgs.npy")
    noise = np.load("/userdata/pi05-deploy/e2e_single_card/inputs_noise.npy")
    tokens = np.load("/userdata/pi05-deploy/e2e_single_card/inputs_tokens.npy")

    # 1. 视觉塔
    feats, timing["vision"] = timed("vision", lambda: m_vis.run([imgs]))
    features = feats[0]

    # 2. 前缀拼接(CPU): 嵌入×√2048
    with safe_open(CKPT, framework="np") as f:
        emb_key = "paligemma_with_expert.paligemma.lm_head.weight"
        emb_key = emb_key if emb_key in f.keys() else f"model.{emb_key}"
        emb = f.get_slice(emb_key)
        tok_rows = np.stack([emb[int(t)] for t in tokens]).astype(np.float32) * np.float32(np.sqrt(2048.0))
    prefix_in = np.concatenate([features, tok_rows], 0).astype(np.float32)

    # 3. 前缀 A → B
    outa, timing["prefix_a"] = timed("prefix_a", lambda: m_pa.run([prefix_in]))
    hidden_mid = outa[0]
    outb, timing["prefix_b"] = timed("prefix_b", lambda: m_pb.run([hidden_mid]))
    kv_all = list(outa[1:]) + list(outb)
    assert len(kv_all) == 36

    # 4. 10 步 Euler(逐步保存, 目录结构与 subprocess 版一致)
    state = noise.copy()
    for i in range(10):
        t = 1.0 * (1.0 - i / 10.0)
        half_t = 512
        frac = np.arange(half_t, dtype=np.float64) / (half_t - 1)
        phase = t * 2 * np.pi / (4e-3 * (4.0 / 4e-3) ** frac)
        t_emb = np.concatenate([np.sin(phase), np.cos(phase)])[None, :].astype(np.float32)
        sdir = f"{ROOT}/04_step_{i:02d}"
        os.makedirs(sdir, exist_ok=True)
        outs, dt = timed(f"step_{i}(t={t:.1f})", lambda: m_act.run([state, t_emb] + kv_all))
        velocity = outs[0]
        state = state + velocity * DT
        np.save(f"{sdir}/velocity.npy", velocity)
        timing[f"step_{i}"] = {"wall_ms": round(dt * 1000, 1)}

    np.save(f"{ROOT}/final_action.npy", state.astype(np.float32))
    timing["total_wall_s"] = round(time.time() - t_all, 2)
    json.dump({"timing": timing, "device": CARD.decode(), "note": "FFI 常驻, 输入与 subprocess 版同文件"},
              open(f"{ROOT}/ffi_report.json", "w"), indent=2, ensure_ascii=False)
    print(f"\n端到端墙钟(含加载): {timing['total_wall_s']}s")
    infer = timing["total_wall_s"] - timing["load_all_s"]
    print(f"纯推理链路(加载后): {infer:.2f}s")
    print("完成 ->", ROOT)


if __name__ == "__main__":
    main()
