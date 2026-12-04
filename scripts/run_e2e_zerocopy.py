#!/usr/bin/env python3
"""零拷贝优化版端到端(P522 真实指令版模型)。

优化点(vs run_e2e_ffi_opt.py):
1. 视觉输出 → 前缀A输入: 裸字节写入前缀输入缓冲前512行, 主机只补10行文本嵌入(部分写)
2. 前缀A→B: hidden_mid 裸字节直传(不读回不转换)
3. 前缀→动作 K/V 跨卡: 裸 fp16 字节直拷(省 fp16→f32→fp16 两圈转换)
4. 动作步: state/t_emb 走原路径(小张量转换开销可忽略), velocity 只转这一个小的
--debug: 全程读回中间量存盘(供对拍), 默认关。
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
GOLD = f"{REAL}/action_10step_ref_inst/steps.npz"
CARD0, CARD1 = b"0000:01:00.0", b"0001:11:00.0"
DT, H = -0.1, 10
TOKENS = [2, 1065, 2145, 705, 1161, 37801, 611, 573, 37932, 108]
DEBUG = "--debug" in sys.argv
OUT = f"{REAL}/card_run_inst_zc"


def t_emb_of(t):
    frac = np.arange(512, dtype=np.float64) / 511
    phase = t * 2 * np.pi / (4e-3 * 1000.0 ** frac)
    return np.concatenate([np.sin(phase), np.cos(phase)])[None, :].astype(np.float32)


def main():
    os.makedirs(OUT, exist_ok=True)
    imgs = np.load(f"{REAL}/inputs_img.npy")
    noise = np.load("/userdata/pi05-deploy/e2e_single_card/inputs_noise.npy")

    t0 = time.time()
    m_vis = Rknn3Model(f"{VISION}/vision_full.rknn", f"{VISION}/vision_full.weight", CARD0)
    m_pa = Rknn3Model(f"{CONV}/prefix_chunk_a/prefix_chunk_a.rknn", f"{CONV}/prefix_chunk_a/prefix_chunk_a.weight", CARD0)
    m_pb = Rknn3Model(f"{CONV}/prefix_chunk_b/prefix_chunk_b.rknn", f"{CONV}/prefix_chunk_b/prefix_chunk_b.weight", CARD0)
    m_act = Rknn3Model(f"{CONV}/action_step/action_step.rknn", f"{CONV}/action_step/action_step.weight", CARD1)
    load_s = time.time() - t0
    print(f"常驻加载 {load_s:.1f}s")

    # 文本嵌入行(fp16 字节, 主机算) —— 一次性
    with safe_open(CKPT, framework="np") as f:
        emb_key = "paligemma_with_expert.paligemma.lm_head.weight"
        emb_key = emb_key if emb_key in f.keys() else f"model.{emb_key}"
        emb = f.get_slice(emb_key)
        tok_rows = np.stack([emb[t] for t in TOKENS]).astype(np.float32) * np.float32(np.sqrt(2048.0))
    tok_bytes = tok_rows.astype(np.float16).tobytes()  # 10×2048×2
    V_BYTES = 512 * 2048 * 2

    timing = {}
    t_wall = time.time()

    # 1. 视觉塔(输入打包不变)
    t0 = time.time()
    m_vis.set_input(0, imgs)
    m_vis.run_raw()
    timing["vision_ms"] = (time.time()-t0)*1000

    # 2. 视觉→前缀A 部分写拼接
    t0 = time.time()
    m_vis.handoff(0, m_pa, 0, dst_offset=0, nbytes=V_BYTES)   # 前512行=视觉特征
    m_pa.set_input_bytes(0, tok_bytes, offset=V_BYTES)          # 后10行=文本嵌入
    m_pa.run_raw()
    timing["vis2pa_ms"] = (time.time()-t0)*1000
    timing["prefix_a_ms"] = 0.0  # run_raw 的墙钟含在 vis2pa 里, 单独记 run 见调试

    # 3. 前缀A→B 直传
    t0 = time.time()
    m_pa.handoff(0, m_pb, 0)   # hidden_mid [522,2048] fp16 直传
    m_pb.run_raw()
    timing["prefix_b_ms"] = (time.time()-t0)*1000

    # 4. 36 路 K/V 跨卡裸字节(A 的 0..8 + B 的 9..17 → 动作输入 2..37)
    t0 = time.time()
    for j in range(18):
        b = m_pa.get_output_bytes(1 + j)      # k/v 层 j (0..8)
        m_act.set_input_bytes(2 + j, b)
    for j in range(18):
        b = m_pb.get_output_bytes(j)          # k/v 层 9..17
        m_act.set_input_bytes(2 + 18 + j, b)
    timing["kv_transfer_ms"] = (time.time()-t0)*1000

    # 5. 10 步 Euler
    state = noise.copy()
    t0 = time.time()
    for i in range(H):
        m_act.set_input(0, state)
        m_act.set_input(1, t_emb_of(1.0 - i / 10.0))
        v_raw = m_act.run_now()[0]            # 只读这一个小张量 [10,32]
        state = state + v_raw * DT
        if DEBUG:
            np.save(f"{OUT}/velocity_{i}.npy", v_raw)
    timing["action_10step_ms"] = (time.time()-t0)*1000
    timing["total_ms"] = (time.time()-t_wall)*1000

    np.save(f"{OUT}/final_action.npy", state.astype(np.float32))
    gold = np.load(GOLD)["state_10"].astype(np.float64)
    got = state.astype(np.float64)
    d = np.abs(got - gold)
    final = {"max_abs": float(d.max()), "rel_l2": float(np.linalg.norm(got-gold)/np.linalg.norm(gold)),
             "cosine": float((got.ravel()*gold.ravel()).sum()/(np.linalg.norm(got)*np.linalg.norm(gold))),
             "norm_ratio": float(np.linalg.norm(got)/np.linalg.norm(gold))}
    timing_report = {k: round(v, 1) for k, v in timing.items()}
    print(json.dumps(timing_report, indent=2))
    print(f"端到端(加载后): {timing['total_ms']:.0f}ms")
    print(f"最终动作 vs golden: rel_l2={final['rel_l2']:.2e} cosine={final['cosine']:.6f} 范数比={final['norm_ratio']:.4f}")
    json.dump({"load_s": round(load_s, 2), "timing": timing_report, "final_action": final,
               "debug": DEBUG, "note": "零拷贝: 部分写拼接 + A→B直传 + K/V裸字节跨卡"},
              open(f"{OUT}/report.json", "w"), indent=2, ensure_ascii=False)
    print("完成 ->", OUT)


if __name__ == "__main__":
    main()
