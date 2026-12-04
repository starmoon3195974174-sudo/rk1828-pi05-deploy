#!/usr/bin/env python3
"""阶段4补充: 双卡均衡分工吞吐压测。

分工: 卡0 = 视觉+前缀A(537ms), 卡1 = 前缀B+动作循环(563ms)  ← 均衡
对比: 串行 vs 流水线(两卡段并行), N=4 请求。
与上一版(卡0扛三段)对比吞吐提升。精度抽验第1请求。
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

    print("加载(卡0: vision+prefix_a, 卡1: prefix_b+action)...")
    t0 = time.time()
    m_vis = Rknn3Model(f"{VISION}/vision_full.rknn", f"{VISION}/vision_full.weight", CARD0)
    m_pa = Rknn3Model(f"{CONVERTED}/prefix_chunk_a/prefix_chunk_a.rknn", f"{CONVERTED}/prefix_chunk_a/prefix_chunk_a.weight", CARD0)
    m_pb = Rknn3Model(f"{CONVERTED}/prefix_chunk_b/prefix_chunk_b.rknn", f"{CONVERTED}/prefix_chunk_b/prefix_chunk_b.weight", CARD1)
    m_act = Rknn3Model(f"{CONVERTED}/action_step/action_step.rknn", f"{CONVERTED}/action_step/action_step.weight", CARD1)
    print(f"加载 {time.time()-t0:.1f}s")

    t_embs = []
    for i in range(H):
        tt = 1.0 - i / 10.0
        frac = np.arange(512, dtype=np.float64) / 511
        phase = tt * 2 * np.pi / (4e-3 * 1000.0 ** frac)
        t_embs.append(np.concatenate([np.sin(phase), np.cos(phase)])[None, :].astype(np.float32))

    def seg_card0():   # 视觉+前缀A -> hidden_mid + KV0..8
        features = m_vis.run([imgs])[0]
        prefix_in = np.concatenate([features, tok_rows], 0).astype(np.float32)
        outa = m_pa.run([prefix_in])
        return outa[0], list(outa[1:])

    def seg_card1(hidden_mid, kv08):  # 前缀B + 动作循环
        outb = m_pb.run([hidden_mid])
        kv = kv08 + list(outb)
        state = noise0.copy()
        for j, arr in enumerate(kv):
            m_act.set_input(2 + j, arr)
        for i in range(H):
            m_act.set_input(0, state)
            m_act.set_input(1, t_embs[i])
            v = m_act.run_now()[0]
            state = state + v * DT
        return state

    print("\n== 串行(均衡分工, N=4) ==")
    t0 = time.time()
    finals = []
    for r in range(N_REQ):
        hm, kv08 = seg_card0()
        finals.append(seg_card1(hm, kv08))
    serial_wall = time.time() - t0
    print(f"串行: {serial_wall:.2f}s, 吞吐 {N_REQ/serial_wall:.3f} req/s")
    err = float(np.linalg.norm(finals[0]-gold)/np.linalg.norm(gold))
    print(f"第1请求最终动作 rel_l2={err:.2e}")

    print("\n== 流水线(卡0段 ∥ 卡1段) ==")
    q = queue.Queue(maxsize=1)
    def producer():
        for r in range(N_REQ):
            q.put(seg_card0())
        q.put(None)
    t0 = time.time()
    th = threading.Thread(target=producer); th.start()
    finals2 = []
    while True:
        item = q.get()
        if item is None:
            break
        finals2.append(seg_card1(*item))
    th.join()
    pipe_wall = time.time() - t0
    print(f"流水线: {pipe_wall:.2f}s, 吞吐 {N_REQ/pipe_wall:.3f} req/s")
    err2 = float(np.linalg.norm(finals2[0]-gold)/np.linalg.norm(gold))
    print(f"流水线第1请求 rel_l2={err2:.2e}(与串行一致={np.allclose(finals[0], finals2[0])})")

    result = {"n_req": N_REQ, "device_map": {"card0": ["vision", "prefix_a"], "card1": ["prefix_b", "action"]},
              "serial": {"wall_s": round(serial_wall, 2), "tps": round(N_REQ/serial_wall, 3), "rel_l2": err},
              "pipelined": {"wall_s": round(pipe_wall, 2), "tps": round(N_REQ/pipe_wall, 3), "rel_l2": err2},
              "throughput_speedup": round((N_REQ/pipe_wall)/(N_REQ/serial_wall), 2),
              "compare_prev_unbalanced_speedup": 1.27}
    json.dump(result, open(f"{OUT}/dual_card_balanced.json", "w"), indent=2, ensure_ascii=False)
    print(f"\n均衡分工吞吐加速比: {result['throughput_speedup']}x (上次不均衡: 1.27x)")
    print("已存:", f"{OUT}/dual_card_balanced.json")


if __name__ == "__main__":
    main()
