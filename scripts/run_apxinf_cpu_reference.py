#!/usr/bin/env python3
"""新版 ApxInf(a8f0202) CPU 参考路径: 真实 checkpoint + 真实图像 + 真实指令 token。

用途: 与我们的 RK1828 链路 / NumPy golden 做第三方对照。
输入与既有链路完全同源:
  图像: real_image_20261127_162724/inputs_img.npy 的原图(test.jpg 重建 uint8)
  token: 真实指令 [2,1065,2145,705,1161,37801,611,573,37932,108]
  噪声:  inputs_noise.npy(seed=7)
输出: 归一化域动作 [10,32], 与 golden state_10 对比; 记录加载/推理耗时与内存峰值。

需要: swap 已开(模型 ~13GB)。运行:
  source /userdata/pi05-deploy/venv/bin/activate
  python run_apxinf_cpu_reference.py
"""
import json, os, time
import numpy as np

REAL = "/userdata/pi05-deploy/real_image_20261127_162724"
CKPT = "/userdata/pi05-deploy/models/pi05_libero_base"
GOLD = f"{REAL}/action_10step_ref_inst/steps.npz"
IMG = "/userdata/aicp_test_aarch64/test.jpg"
TOKENS = [2, 1065, 2145, 705, 1161, 37801, 611, 573, 37932, 108]

def mem_gb():
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith("VmRSS"):
                return int(line.split()[1]) / 1e6
    return 0.0

def main():
    from PIL import Image
    from apxinf import ModelRunner

    img = Image.open(IMG).convert("RGB").resize((224, 224), Image.BILINEAR)
    rgb = np.stack([np.asarray(img), np.asarray(img)], 0).astype(np.uint8)  # [2,224,224,3] 两视图同图
    noise = np.load("/userdata/pi05-deploy/e2e_single_card/inputs_noise.npy").astype(np.float32)
    tokens = np.asarray(TOKENS, dtype=np.uint32)

    print(f"加载前内存: {mem_gb():.1f}GB, swap:", end=" ")
    os.system("swapon --show | tail -1")
    t0 = time.time()
    runner = ModelRunner.load("pi05", f"{CKPT}/model.safetensors",
                              device="cpu", model_variant="fp32_reference",
                              action_horizon=10)  # 覆盖 checkpoint 的 chunk_size=50, 与卡端 H=10 对齐
    load_s = time.time() - t0
    print(f"模型加载: {load_s:.1f}s, 驻留内存 {mem_gb():.1f}GB", flush=True)

    t0 = time.time()
    actions = runner.infer_rgb(rgb, "nhwc", tokens, noise)
    infer_s = time.time() - t0
    print(f"推理(10步流匹配): {infer_s:.1f}s", flush=True)
    print("输出:", actions.shape, actions.dtype, "absmax=%.3f" % float(np.abs(actions).max()))

    gold = np.load(GOLD)["state_10"].astype(np.float64)
    got = np.asarray(actions, dtype=np.float64)
    d = np.abs(got - gold)
    m = {"max_abs": float(d.max()), "rel_l2": float(np.linalg.norm(got-gold)/np.linalg.norm(gold)),
         "cosine": float((got.ravel()*gold.ravel()).sum()/(np.linalg.norm(got)*np.linalg.norm(gold)))}
    print(f"vs NumPy golden(真实指令链): max_abs={m['max_abs']:.3e} rel_l2={m['rel_l2']:.3e} cosine={m['cosine']:.8f}")

    json.dump({"load_s": load_s, "infer_s": infer_s, "vs_numpy_golden": m,
               "apxinf_commit": "a8f0202", "dtype": "fp32_reference CPU",
               "inputs": {"image": "test.jpg 两视图复用", "tokens": TOKENS, "noise": "inputs_noise.npy"}},
              open(f"{REAL}/apxinf_cpu_reference_report.json", "w"), indent=2, ensure_ascii=False)
    print("已存:", f"{REAL}/apxinf_cpu_reference_report.json")
    runner.close()

if __name__ == "__main__":
    main()
