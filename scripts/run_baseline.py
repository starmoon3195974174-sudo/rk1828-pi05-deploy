#!/usr/bin/env python3
"""阶段1: 固化单(双)卡基线。

- 冷启动 1 次(含模型常驻加载) + 热重复 5 次(不再加载)
- 固定输入(与 CPU golden 同源), 记录每次的: 分段耗时/总耗时/最终动作误差
- 产物: /userdata/pi05-deploy/baseline/{baseline.json, BASELINE.md}
复现命令:
  /userdata/pi05-deploy/venv/bin/python <repo>/devlocal/rk1828-pi05-deploy/scripts/run_baseline.py
"""
import json, os, sys, time, hashlib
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
DT, H = -0.1, 10


def sha256(p):
    import hashlib
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 22), b''):
            h.update(chunk)
    return h.hexdigest()


def infer(models, imgs, tok_rows, noise):
    m_vis, m_pa, m_pb, m_act = models
    t = {}
    t0 = time.time(); features = m_vis.run([imgs])[0]; t["vision_ms"] = (time.time()-t0)*1000
    prefix_in = np.concatenate([features, tok_rows], 0).astype(np.float32)
    t0 = time.time(); outa = m_pa.run([prefix_in]); t["prefix_a_ms"] = (time.time()-t0)*1000
    t0 = time.time(); outb = m_pb.run([outa[0]]); t["prefix_b_ms"] = (time.time()-t0)*1000
    kv = list(outa[1:]) + list(outb)
    state = noise.copy()
    t0 = time.time()
    for i in range(H):
        tt = 1.0 - i / 10.0
        frac = np.arange(512, dtype=np.float64) / 511
        phase = tt * 2 * np.pi / (4e-3 * 1000.0 ** frac)
        t_emb = np.concatenate([np.sin(phase), np.cos(phase)])[None, :].astype(np.float32)
        v = m_act.run([state, t_emb] + kv)[0]
        state = state + v * DT
    t["action_10step_ms"] = (time.time()-t0)*1000
    t["total_ms"] = sum(v for k, v in t.items())
    return state, t


def main():
    os.makedirs(OUT, exist_ok=True)
    ref_inputs = {f: np.load(f"{E0}/{f}") for f in ["inputs_imgs.npy", "inputs_noise.npy", "inputs_tokens.npy"]}
    gold = np.load(GOLD)["state_10"].astype(np.float64)

    # 版本与输入指纹
    versions = {"models": {}}
    for name, p in [("vision", f"{VISION}/vision_full.rknn"), ("vision_w", f"{VISION}/vision_full.weight"),
                    ("prefix_a", f"{CONVERTED}/prefix_chunk_a/prefix_chunk_a.rknn"),
                    ("prefix_b", f"{CONVERTED}/prefix_chunk_b/prefix_chunk_b.rknn"),
                    ("action", f"{CONVERTED}/action_step/action_step.rknn")]:
        versions["models"][name] = {"path": p, "sha256": sha256(p)[:16] + "…", "size": os.path.getsize(p)}
    versions["inputs"] = {k: hashlib.sha256(v.tobytes()).hexdigest()[:16] + "…" for k, v in ref_inputs.items()}
    versions["checkpoint"] = CKPT
    versions["runtime"] = "librknn3_api 1.2.0 (b4806e01@2026-10-29)"

    # 文本嵌入行(与之前链路一致)
    with safe_open(CKPT, framework="np") as f:
        emb_key = "paligemma_with_expert.paligemma.lm_head.weight"
        emb_key = emb_key if emb_key in f.keys() else f"model.{emb_key}"
        emb = f.get_slice(emb_key)
        tok_rows = np.stack([emb[int(t)] for t in ref_inputs["inputs_tokens.npy"]]).astype(np.float32) * np.float32(np.sqrt(2048.0))

    print("== 冷启动(加载+首次推理) ==")
    t0 = time.time()
    models = (Rknn3Model(f"{VISION}/vision_full.rknn", f"{VISION}/vision_full.weight", CARD0),
              Rknn3Model(f"{CONVERTED}/prefix_chunk_a/prefix_chunk_a.rknn", f"{CONVERTED}/prefix_chunk_a/prefix_chunk_a.weight", CARD0),
              Rknn3Model(f"{CONVERTED}/prefix_chunk_b/prefix_chunk_b.rknn", f"{CONVERTED}/prefix_chunk_b/prefix_chunk_b.weight", CARD0),
              Rknn3Model(f"{CONVERTED}/action_step/action_step.rknn", f"{CONVERTED}/action_step/action_step.weight", CARD1))
    load_s = time.time() - t0
    print(f"常驻加载: {load_s:.1f}s (卡0: vision+prefix_a+prefix_b, 卡1: action)")

    runs = []
    for r in range(6):  # 第0次=冷启动后的首次(预热), 1..5=热重复
        state, t = infer(models, ref_inputs["inputs_imgs.npy"], tok_rows, ref_inputs["inputs_noise.npy"])
        d = np.abs(state.astype(np.float64) - gold)
        err = {"max_abs": float(d.max()), "rel_l2": float(np.linalg.norm(state-gold)/np.linalg.norm(gold)),
               "cosine": float((state.ravel()*gold.ravel()).sum()/(np.linalg.norm(state)*np.linalg.norm(gold)))}
        runs.append({"run": r, "timing": t, "final_action_error": err})
        tag = "首次(冷)" if r == 0 else f"热重复#{r}"
        print(f"{tag}: total={t['total_ms']:.0f}ms (vis {t['vision_ms']:.0f} + pa {t['prefix_a_ms']:.0f} + pb {t['prefix_b_ms']:.0f} + act10 {t['action_10step_ms']:.0f}) | rel_l2={err['rel_l2']:.2e} cosine={err['cosine']:.6f}")

    warm = [r["timing"]["total_ms"] for r in runs[1:]]
    baseline = {
        "date": time.strftime("%Y-%m-%d %H:%M:%S"),
        "versions": versions,
        "device_map": {"card0": ["vision", "prefix_a", "prefix_b"], "card1": ["action_step"]},
        "load_s": round(load_s, 2),
        "cold_first_ms": runs[0]["timing"],
        "warm_runs_ms": warm,
        "warm_mean_ms": float(np.mean(warm)), "warm_p50_ms": float(np.median(warm)),
        "warm_min_ms": float(np.min(warm)), "warm_max_ms": float(np.max(warm)),
        "final_action_error": runs[-1]["final_action_error"],
        "scope": "占位 token + 固定图像, 数值链路基线",
    }
    json.dump({"baseline": baseline, "runs": runs}, open(f"{OUT}/baseline.json", "w"), indent=2, ensure_ascii=False)
    print(f"\n热重复: mean={baseline['warm_mean_ms']:.0f}ms p50={baseline['warm_p50_ms']:.0f}ms min={baseline['warm_min_ms']:.0f} max={baseline['warm_max_ms']:.0f}ms")
    print("基线已存:", f"{OUT}/baseline.json")


if __name__ == "__main__":
    main()
