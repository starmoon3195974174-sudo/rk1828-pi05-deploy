#!/usr/bin/env python3
"""阶段4: 双卡流水线吞吐评估。

串行 vs 流水线(卡0 跑视觉+前缀的同时, 卡1 跑上一请求的动作循环)。
同一固定输入, N=4 个请求; 记录两种模式的总墙钟、吞吐(req/s)、加速比。
最终动作误差抽验第1个请求(与 golden 对比, 验证流水线不改数值)。
"""
import json, os, queue, sys, threading, time
import numpy as np
from safetensors import safe_open

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rknn3_ctypes import Rknn3Model

OUT = "/userdata/pi05-deploy/baseline"
CONVERTED = "/userdata/pi05-deploy/converted"
VISION = "/userdata/pi05-deploy/vision-full-core8"
CKPT = "/userdata/pi05-deploy/models/pi05_libero_base/model.safetensors"
E0 = "/userdata/pi05-deploy/e2e_single_card"
GOLD = "/userdata/pi05-deploy/results/action_10step_ref/steps.npz"
CARD0, CARD1 = b"0000:01:00.0", b"0001:11:00.0"
DT, H, N_REQ = -0.1, 10, 4


def main():
    imgs = np.load(f"{E0}/inputs_imgs.npy")
    noise0 = np.load(f"{E0}/inputs_noise.npy")
    tokens = np.load(f"{E0}/inputs_tokens.npy")
    gold = np.load(GOLD)["state_10"].astype(np.float64)

    with safe_open(CKPT, framework="np") as f:
        emb_key = "paligemma_with_expert.paligemma.lm_head.weight"
        emb_key = emb_key if emb_key in f.keys() else f"model.{emb_key}"
        emb = f.get_slice(emb_key)
        tok_rows = np.stack([emb[int(t)] for t in tokens]).astype(np.float32) * np.float32(np.sqrt(2048.0))

    print("加载常驻模型...")
    t0 = time.time()
    m_vis = Rknn3Model(f"{VISION}/vision_full.rknn", f"{VISION}/vision_full.weight", CARD0)
    m_pa = Rknn3Model(f"{CONVERTED}/prefix_chunk_a/prefix_chunk_a.rknn", f"{CONVERTED}/prefix_chunk_a/prefix_chunk_a.weight", CARD0)
    m_pb = Rknn3Model(f"{CONVERTED}/prefix_chunk_b/prefix_chunk_b.rknn", f"{CONVERTED}/prefix_chunk_b/prefix_chunk_b.weight", CARD0)
    m_act = Rknn3Model(f"{CONVERTED}/action_step/action_step.rknn", f"{CONVERTED}/action_step/action_step.weight", CARD1)
    print(f"加载 {time.time()-t0:.1f}s")

    t_embs = []
    for i in range(H):
        tt = 1.0 - i / 10.0
        frac = np.arange(512, dtype=np.float64) / 511
        phase = tt * 2 * np.pi / (4e-3 * 1000.0 ** frac)
        t_embs.append(np.concatenate([np.sin(phase), np.cos(phase)])[None, :].astype(np.float32))

    def vision_prefix():
        features = m_vis.run([imgs])[0]
        prefix_in = np.concatenate([features, tok_rows], 0).astype(np.float32)
        outa = m_pa.run([prefix_in])
        outb = m_pb.run([outa[0]])
        return list(outa[1:]) + list(outb)

    def action_loop(kv):
        state = noise0.copy()
        for j, arr in enumerate(kv):
            m_act.set_input(2 + j, arr)
        for i in range(H):
            m_act.set_input(0, state)
            m_act.set_input(1, t_embs[i])
            v = m_act.run_now()[0]
            state = state + v * DT
        return state

    # ── 串行基线 ──
    print("\n== 串行(N=4, 逐请求完整链) ==")
    t0 = time.time()
    finals = []
    for r in range(N_REQ):
        kv = vision_prefix()
        finals.append(action_loop(kv))
    serial_wall = time.time() - t0
    serial_tps = N_REQ / serial_wall
    print(f"串行: {serial_wall:.2f}s, 吞吐 {serial_tps:.3f} req/s")

    # 抽验第1个请求精度
    d = np.abs(finals[0].astype(np.float64) - gold)
    err = {"rel_l2": float(np.linalg.norm(finals[0]-gold)/np.linalg.norm(gold)),
           "cosine": float((finals[0].ravel()*gold.ravel()).sum()/(np.linalg.norm(finals[0])*np.linalg.norm(gold)))}
    print(f"串行第1请求最终动作: rel_l2={err['rel_l2']:.2e} cosine={err['cosine']:.6f}")

    # ── 流水线(卡0 生产 KV, 卡1 消费) ──
    print("\n== 流水线(卡0/卡1 重叠) ==")
    q = queue.Queue(maxsize=1)
    def producer():
        for r in range(N_REQ):
            q.put(vision_prefix())
        q.put(None)
    t0 = time.time()
    th = threading.Thread(target=producer)
    th.start()
    finals2 = []
    while True:
        kv = q.get()
        if kv is None:
            break
        finals2.append(action_loop(kv))
    th.join()
    pipe_wall = time.time() - t0
    pipe_tps = N_REQ / pipe_wall
    print(f"流水线: {pipe_wall:.2f}s, 吞吐 {pipe_tps:.3f} req/s")
    d2 = np.abs(finals2[0].astype(np.float64) - gold)
    err2 = float(np.linalg.norm(finals2[0]-gold)/np.linalg.norm(gold))
    print(f"流水线第1请求最终动作: rel_l2={err2:.2e}(与串行一致={np.allclose(finals[0], finals2[0])})")

    result = {"n_req": N_REQ, "serial": {"wall_s": round(serial_wall, 2), "tps": round(serial_tps, 3), "err": err},
              "pipelined": {"wall_s": round(pipe_wall, 2), "tps": round(pipe_tps, 3), "rel_l2": err2},
              "throughput_speedup": round(pipe_tps / serial_tps, 2),
              "note": "双卡流水线提升吞吐(请求级并行), 单请求延迟不变"}
    json.dump(result, open(f"{OUT}/dual_card_pipeline.json", "w"), indent=2, ensure_ascii=False)
    print(f"\n吞吐加速比: {result['throughput_speedup']}x")
    print("已存:", f"{OUT}/dual_card_pipeline.json")


if __name__ == "__main__":
    main()
