#!/usr/bin/env python3
"""卡端 warm-start partial flow: 3 次 replan(冷10步 + warm 1步×2), 与 golden 对拍计时。

机制按 ApxInf 官方文档; 输入与 make_warmstart_reference.py 完全同源(x_init 文件)。
模型: P522 前缀 + 动作专家(已验证), 视觉塔 P516(不变, 视觉特征复用已验证输出)。
"""
import json, os, sys, time
import numpy as np
from safetensors import safe_open

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rknn3_ctypes import Rknn3Model

REAL = "/userdata/pi05-deploy/real_image_20261127_162724"
CONV = "/userdata/pi05-deploy/converted_inst"
VISION = "/userdata/pi05-deploy/vision-full-core8"
CKPT = "/userdata/pi05-deploy/models/pi05_libero_base/model.safetensors"
WS = "/userdata/pi05-deploy/results/warmstart_ref"
OUT = "/userdata/pi05-deploy/results/warmstart_card"
CARD0, CARD1 = b"0000:01:00.0", b"0001:11:00.0"
DT_COLD, H = -0.1, 10
TOKENS = [2, 1065, 2145, 705, 1161, 37801, 611, 573, 37932, 108]


def t_emb_of(t):
    frac = np.arange(512, dtype=np.float64) / 511
    phase = t * 2 * np.pi / (4e-3 * 1000.0 ** frac)
    return np.concatenate([np.sin(phase), np.cos(phase)])[None, :].astype(np.float32)


def main():
    os.makedirs(OUT, exist_ok=True)
    imgs = np.load(f"{REAL}/inputs_img.npy")

    t0 = time.time()
    m_vis = Rknn3Model(f"{VISION}/vision_full.rknn", f"{VISION}/vision_full.weight", CARD0)
    m_pa = Rknn3Model(f"{CONV}/prefix_chunk_a/prefix_chunk_a.rknn", f"{CONV}/prefix_chunk_a/prefix_chunk_a.weight", CARD0)
    m_pb = Rknn3Model(f"{CONV}/prefix_chunk_b/prefix_chunk_b.rknn", f"{CONV}/prefix_chunk_b/prefix_chunk_b.weight", CARD0)
    m_act = Rknn3Model(f"{CONV}/action_step/action_step.rknn", f"{CONV}/action_step/action_step.weight", CARD1)
    load_s = time.time() - t0
    print(f"常驻加载 {load_s:.1f}s")

    # 视觉+前缀(每次推理一次; 本测试三次 replan 同观测, 只算一次)
    t0 = time.time()
    features = m_vis.run([imgs])[0]
    with safe_open(CKPT, framework="np") as f:
        emb_key = "paligemma_with_expert.paligemma.lm_head.weight"
        emb_key = emb_key if emb_key in f.keys() else f"model.{emb_key}"
        emb = f.get_slice(emb_key)
        tok_rows = np.stack([emb[t] for t in TOKENS]).astype(np.float32) * np.float32(np.sqrt(2048.0))
    prefix_in = np.concatenate([features, tok_rows], 0).astype(np.float32)
    outa = m_pa.run([prefix_in])
    outb = m_pb.run([outa[0]])
    kv = list(outa[1:]) + list(outb)
    prefix_ms = (time.time()-t0)*1000
    for j, arr in enumerate(kv):
        m_act.set_input(2 + j, arr)

    results = []
    for r in range(3):
        x_init = np.load(f"{WS}/replan{r}_x_init.npy")
        steps = 10 if r == 0 else 1
        t_start = 1.0 if r == 0 else 0.5
        dt = -t_start / steps
        state = x_init.copy()
        t0 = time.time()
        for i in range(steps):
            t = t_start * (1 - i / steps)
            m_act.set_input(0, state)
            m_act.set_input(1, t_emb_of(t))
            v = m_act.run_now()[0]
            state = state + v * dt
        act_ms = (time.time()-t0)*1000
        np.save(f"{OUT}/replan{r}_chunk.npy", state.astype(np.float32))
        gold = np.load(f"{WS}/replan{r}_chunk.npy").astype(np.float64)
        got = state.astype(np.float64)
        d = np.abs(got - gold)
        rec = {"replan": r, "steps": steps, "t_start": t_start, "action_ms": round(act_ms, 1),
               "max_abs": float(d.max()), "rel_l2": float(np.linalg.norm(got-gold)/np.linalg.norm(gold)),
               "cosine": float((got.ravel()*gold.ravel()).sum()/(np.linalg.norm(got)*np.linalg.norm(gold)))}
        results.append(rec)
        print(f"replan{r}({'冷10步' if r==0 else 'warm1步'}): {act_ms:.0f}ms rel_l2={rec['rel_l2']:.2e} cosine={rec['cosine']:.6f}", flush=True)

    json.dump({"load_s": round(load_s, 2), "prefix_ms": round(prefix_ms, 1), "replans": results,
               "note": "三次 replan 同观测(数值验证); 真实部署中 replan1+ 无需重跑视觉+前缀的成本按观测频率算"},
              open(f"{OUT}/report.json", "w"), indent=2, ensure_ascii=False)
    cold = results[0]["action_ms"]; warm = sum(r["action_ms"] for r in results[1:]) / 2
    print(f"\n动作段: 冷启动10步 {cold:.0f}ms vs warm1步 {warm:.0f}ms → {cold/warm:.1f}x")
    print("完成 ->", OUT)


if __name__ == "__main__":
    main()
