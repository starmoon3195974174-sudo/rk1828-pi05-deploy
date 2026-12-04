#!/usr/bin/env python3
"""真实指令端到端(P522 模型): 真实图像 + 真实指令 token, 双卡常驻, K/V 驻留优化。

与 CPU golden(real_image_20261127_162724/action_10step_ref_inst)对拍。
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
TOKENS = [2, 1065, 2145, 705, 1161, 37801, 611, 573, 37932, 108]  # "put both moka pots on the stove"


def main():
    out = f"{REAL}/card_run_inst"
    os.makedirs(out, exist_ok=True)
    imgs = np.load(f"{REAL}/inputs_img.npy")
    noise = np.load("/userdata/pi05-deploy/e2e_single_card/inputs_noise.npy")

    t0 = time.time()
    m_vis = Rknn3Model(f"{VISION}/vision_full.rknn", f"{VISION}/vision_full.weight", CARD0)
    m_pa = Rknn3Model(f"{CONV}/prefix_chunk_a/prefix_chunk_a.rknn", f"{CONV}/prefix_chunk_a/prefix_chunk_a.weight", CARD0)
    m_pb = Rknn3Model(f"{CONV}/prefix_chunk_b/prefix_chunk_b.rknn", f"{CONV}/prefix_chunk_b/prefix_chunk_b.weight", CARD0)
    m_act = Rknn3Model(f"{CONV}/action_step/action_step.rknn", f"{CONV}/action_step/action_step.weight", CARD1)
    load_s = time.time() - t0
    print(f"常驻加载 {load_s:.1f}s (卡0: vis+pa+pb P522, 卡1: act P522)", flush=True)

    t_wall = time.time()
    t0 = time.time(); features = m_vis.run([imgs])[0]; t_vis = (time.time()-t0)*1000
    with safe_open(CKPT, framework="np") as f:
        emb_key = "paligemma_with_expert.paligemma.lm_head.weight"
        emb_key = emb_key if emb_key in f.keys() else f"model.{emb_key}"
        emb = f.get_slice(emb_key)
        tok_rows = np.stack([emb[t] for t in TOKENS]).astype(np.float32) * np.float32(np.sqrt(2048.0))
    prefix_in = np.concatenate([features, tok_rows], 0).astype(np.float32)  # [522,2048]
    t0 = time.time(); outa = m_pa.run([prefix_in]); t_pa = (time.time()-t0)*1000
    t0 = time.time(); outb = m_pb.run([outa[0]]); t_pb = (time.time()-t0)*1000
    kv = list(outa[1:]) + list(outb)
    assert len(kv) == 36 and kv[0].shape[0] == 522, kv[0].shape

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

    # 对拍 golden
    gold = np.load(GOLD)
    gf = gold["state_10"].astype(np.float64)
    fa = state.astype(np.float64)
    d = np.abs(fa - gf)
    final = {"max_abs": float(d.max()), "rel_l2": float(np.linalg.norm(fa-gf)/np.linalg.norm(gf)),
             "cosine": float((fa.ravel()*gf.ravel()).sum()/(np.linalg.norm(fa)*np.linalg.norm(gf))),
             "norm_ratio": float(np.linalg.norm(fa)/np.linalg.norm(gf)), "finite": bool(np.isfinite(fa).all())}
    print(f"\n最终动作 vs golden: rel_l2={final['rel_l2']:.2e} cosine={final['cosine']:.8f} 范数比={final['norm_ratio']:.4f}")
    for i in range(10):
        v = np.load(f"{out}/velocity_{i}.npy").astype(np.float64)
        gv = gold[f"velocity_{i}"].astype(np.float64)
        print(f"  step {i}: velocity rel_l2={np.linalg.norm(v-gv)/np.linalg.norm(gv):.2e} cosine={(v.ravel()*gv.ravel()).sum()/(np.linalg.norm(v)*np.linalg.norm(gv)):.6f}")

    result = {"load_s": round(load_s, 2), "wall_s": round(wall, 2),
              "vision_ms": round(t_vis, 1), "prefix_a_ms": round(t_pa, 1), "prefix_b_ms": round(t_pb, 1),
              "action_10step_ms": round(t_act, 1), "step_mean_ms": round(float(np.mean(step_times)), 1),
              "final_action": final,
              "scope": "真实图像(test.jpg 两视图) + 真实指令 'put both moka pots on the stove'(10 token), P=522",
              "models": "P522 fp16 core8(转换自新版 ONNX)"}
    json.dump(result, open(f"{out}/run_report.json", "w"), indent=2, ensure_ascii=False)
    print(f"\n视觉 {t_vis:.0f}ms + 前缀 {t_pa+t_pb:.0f}ms + 动作 {t_act:.0f}ms = 墙钟 {wall:.2f}s")
    print("完成 ->", out)


if __name__ == "__main__":
    main()
