#!/usr/bin/env python3
"""里程碑 D: 单卡(卡0, 0xff) 10 步端到端联调编排。

链路(每段 rknn3_model_test 在独立子目录运行, 输出为 rt_output{N}.npy):
  vision_full.rknn      in: imgs_norm [2,3,224,224]  -> features [512,2048]
  prefix_chunk_a.rknn   in: prefix_in [516,2048]     -> hidden_mid, k/v_layer0..8 (19 输出)
  prefix_chunk_b.rknn   in: hidden_mid (A 的实际输出) -> k/v_layer9..17 (18 输出)
  action_step.rknn ×10  in: state [10,32], t_emb_i [1,1024], 36 路前缀KV -> velocity [10,32]
  CPU 侧: 嵌入拼接、时间嵌入、Euler 更新(state += v * -0.1)

输入固定与 CPU golden 一致(占位 token, 本轮验证范围=数值链路, 不含语义)。
"""
import json, os, re, shutil, subprocess, time
import numpy as np
from safetensors import safe_open

ROOT = "/userdata/pi05-deploy/e2e_single_card"
CONVERTED = "/userdata/pi05-deploy/converted"
VISION = "/userdata/pi05-deploy/vision-full-core8"
CKPT = "/userdata/pi05-deploy/models/pi05_libero_base/model.safetensors"
REF = "/userdata/pi05-deploy/results/prefix_action_ref/cpu_vision/prefix_action_ref.npz"
VISION_IO = "/userdata/pi05-deploy/results/vision_full/io_full.npz"
TOKENS = [2, 105, 2364, 107]  # 占位 id(与参考一致); 真实指令待分词器
P, H, DT = 516, 10, -0.1
DEPTHS = 18


def run_model(name, rknn, weight, inputs_np, cwd, loops=1):
    """在独立目录跑一次 rknn3_model_test, 返回 (输出列表, 计时dict)。"""
    os.makedirs(cwd, exist_ok=True)
    paths = []
    for j, arr in enumerate(inputs_np):
        p = os.path.join(cwd, f"in_{j}.npy")
        np.save(p, np.asarray(arr, dtype=np.float32))
        paths.append(p)
    cmd = ["rknn3_model_test", rknn, weight, "0xff", "#".join(paths), "", "0", str(loops)]
    t0 = time.time()
    log = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True).stdout
    wall = time.time() - t0
    open(os.path.join(cwd, "run.log"), "w").write(log + f"\nwall_clock_s: {wall:.2f}\n")

    outs = []
    n = 0
    while os.path.exists(os.path.join(cwd, f"rt_output{n}.npy")):
        outs.append(np.load(os.path.join(cwd, f"rt_output{n}.npy")))
        n += 1
    tm = {}
    m = re.search(r"rknn3_model_init success, cost ([\d.]+) ms", log)
    if m: tm["init_ms"] = float(m.group(1))
    for key, pat in [("run_ms", r"Average model run time: ([\d.]+) ms"),
                     ("in_sync_ms", r"Average input sync time: ([\d.]+) ms"),
                     ("out_sync_ms", r"Average output sync time: ([\d.]+) ms"),
                     ("total_ms", r"Average total time per loop: ([\d.]+) ms")]:
        m = re.search(pat, log)
        if m: tm[key] = float(m.group(1))
    tm["wall_s"] = round(wall, 2)
    print(f"[{name}] init={tm.get('init_ms')}ms run={tm.get('run_ms')}ms total={tm.get('total_ms')}ms wall={wall:.1f}s outs={len(outs)}", flush=True)
    return outs, tm


def main():
    os.makedirs(ROOT, exist_ok=True)
    ref = np.load(REF)
    timing = {}
    t_all = time.time()

    # 0. 固定输入落盘(与 CPU golden 同源)
    imgs = np.load(VISION_IO)["imgs_norm"]            # [2,3,224,224] f32 已归一化
    noise = ref["noise"].astype(np.float32)           # [10,32]
    np.save(f"{ROOT}/inputs_imgs.npy", imgs)
    np.save(f"{ROOT}/inputs_noise.npy", noise)
    np.save(f"{ROOT}/inputs_tokens.npy", np.array(TOKENS, dtype=np.int64))

    # 1. 视觉塔
    feats, timing["vision"] = run_model("vision", f"{VISION}/vision_full.rknn", f"{VISION}/vision_full.weight",
                                        [imgs], f"{ROOT}/01_vision")
    features = feats[0]                               # [512,2048] fp16->f32

    # 2. 前缀拼接(ApxInf cpu_pi05 语义: 嵌入×√2048 接在视觉后)
    with safe_open(CKPT, framework="np") as f:
        emb_key = "paligemma_with_expert.paligemma.lm_head.weight"
        emb_key = emb_key if emb_key in f.keys() else f"model.{emb_key}"
        emb = f.get_slice(emb_key)
        tok_rows = np.stack([emb[t] for t in TOKENS]).astype(np.float32) * np.sqrt(2048.0)
    prefix_in = np.concatenate([features, tok_rows], 0).astype(np.float32)  # [516,2048]
    np.save(f"{ROOT}/prefix_in.npy", prefix_in)

    # 3. 前缀 A → B(B 用 A 的实际 hidden_mid)
    outa, timing["prefix_a"] = run_model("prefix_a", f"{CONVERTED}/prefix_chunk_a/prefix_chunk_a.rknn",
                                         f"{CONVERTED}/prefix_chunk_a/prefix_chunk_a.weight",
                                         [prefix_in], f"{ROOT}/02_prefix_a")
    hidden_mid = outa[0]
    kv = outa[1:]                                    # 18 个: k0,v0,...,k8,v8
    outb, timing["prefix_b"] = run_model("prefix_b", f"{CONVERTED}/prefix_chunk_b/prefix_chunk_b.rknn",
                                         f"{CONVERTED}/prefix_chunk_b/prefix_chunk_b.weight",
                                         [hidden_mid], f"{ROOT}/03_prefix_b")
    kv_all = list(kv) + list(outb)                   # 36 个: k0..v17
    assert len(kv_all) == 36, len(kv_all)

    # 4. 10 步 Euler
    state = noise.copy()
    steps_log = []
    for i in range(10):
        t = 1.0 * (1.0 - i / 10.0)
        half_t = 512
        frac = np.arange(half_t, dtype=np.float64) / (half_t - 1)
        phase = t * 2 * np.pi / (4e-3 * (4.0 / 4e-3) ** frac)
        t_emb = np.concatenate([np.sin(phase), np.cos(phase)])[None, :].astype(np.float32)
        outs, tm = run_model(f"step_{i}(t={t:.1f})", f"{CONVERTED}/action_step/action_step.rknn",
                             f"{CONVERTED}/action_step/action_step.weight",
                             [state, t_emb] + kv_all, f"{ROOT}/04_step_{i:02d}")
        velocity = outs[0]
        state = state + velocity * DT
        np.save(f"{ROOT}/04_step_{i:02d}/velocity.npy", velocity)
        steps_log.append({"step": i, "t": round(t, 2), **tm})
        timing[f"step_{i}"] = tm

    np.save(f"{ROOT}/final_action.npy", state.astype(np.float32))
    timing["total_wall_s"] = round(time.time() - t_all, 2)
    json.dump({"timing": timing, "steps": steps_log, "tokens_note": "占位 token, 本轮仅验证数值链路",
               "schedule": "t=1.0..0.1, dt=-0.1", "device": "card0 0000:01:00.0 core_mask=0xff"},
              open(f"{ROOT}/e2e_report.json", "w"), indent=2, ensure_ascii=False)
    print(f"\n端到端墙钟: {timing['total_wall_s']}s")
    print("完成 ->", ROOT)


if __name__ == "__main__":
    main()
