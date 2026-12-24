#!/usr/bin/env python3
"""P2-1 精度一致性对拍: 旧打包 vs 新打包 (真实变化画面, 214帧全量)。

- Phase A: 输入缓冲全部字节(含填充通道)逐帧比较 — 214 帧
- Phase B: 视觉塔输出逐帧比较 — 214 帧
- Phase C: 214 帧 warm 协议(首帧7步+后续1步, 各自缓存)最终动作逐帧比较 + 夹爪 + 有限性
输出: /userdata/pi05-deploy/results/p2_host_pack/accept.json
"""
import io, json, os, sys, time
import numpy as np
import pandas as pd
from PIL import Image

SC = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SC)
from p2_policy import P2Policy, prep_views, prep_u8, H
from rknn3_ctypes import SYNC_TO_DEVICE

PQ = "/userdata/pi05-deploy/libero_sample/data/chunk-000/episode_000000.parquet"
OUT_DIR = "/userdata/pi05-deploy/results/p2_host_pack"
NORM = json.load(open("/userdata/pi05-deploy/models/pi05_libero_base/norm_stats.json"))["norm_stats"]["actions"]
Q01 = np.asarray(NORM["q01"], float)[:7]
Q99 = np.asarray(NORM["q99"], float)[:7]


def unnorm_first(chunk):
    return (chunk[0, :7].astype(np.float64) + 1.0) * (Q99 - Q01) / 2.0 + Q01


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    df = pd.read_parquet(PQ)
    n = len(df)
    policy = P2Policy()
    # Phase A: 打包字节
    mism = 0
    pad_nonzero = 0
    grid_max = 0.0
    for fi in range(n):
        r = df.iloc[fi]
        img_a = np.array(Image.open(io.BytesIO(r["image"]["bytes"])))
        img_w = np.array(Image.open(io.BytesIO(r["wrist_image"]["bytes"])))
        # 生产归一化路径
        views = prep_views(img_a, img_w)
        pix = (views + 1) * np.float32(127.5)
        grid_max = max(grid_max, float(np.abs(pix - np.rint(pix)).max()))
        old_b = policy.m_vis._pack_input(views, policy.m_vis.in_attrs[0])
        f8, w8 = prep_u8(img_a, img_w)
        assert f8.dtype == np.uint8 and f8.shape == (224, 224, 3) and w8.dtype == np.uint8
        new_v = policy.packer.pack(f8, w8)
        new_b = new_v.tobytes()
        if old_b != new_b:
            mism += 1
        pad = new_v[:, :, :, :, 3:]
        if not (pad == 0).all():
            pad_nonzero += 1
    print(f"Phase A 打包字节: {n}帧, 不一致 {mism}, 填充非零帧 {pad_nonzero}, 8bit网格max偏差 {grid_max:.2e}", flush=True)

    # Phase B: 视觉输出
    vm = 0
    for fi in range(n):
        r = df.iloc[fi]
        img_a = np.array(Image.open(io.BytesIO(r["image"]["bytes"])))
        img_w = np.array(Image.open(io.BytesIO(r["wrist_image"]["bytes"])))
        views = prep_views(img_a, img_w)
        policy.m_vis.run([views])
        ob_old = policy.m_vis.get_output_bytes(0, sync=False)
        f8, w8 = prep_u8(img_a, img_w)
        packed = policy.packer.pack(f8, w8)
        mem = policy.m_vis.in_mems[0].contents
        import ctypes as C
        C.memmove(mem.virt_addr, packed.ctypes.data, packed.nbytes)
        policy.m_vis._maybe_sync(policy.m_vis.in_mems[0], SYNC_TO_DEVICE)
        policy.m_vis.run_now()
        ob_new = policy.m_vis.get_output_bytes(0, sync=False)
        if ob_old != ob_new:
            vm += 1
        if fi % 50 == 49:
            print(f"  Phase B {fi+1}/{n}", flush=True)
    print(f"Phase B 视觉输出字节: {n}帧, 不一致 {vm}", flush=True)

    # Phase C: 214帧 warm 协议最终动作
    policy.set_task(json.load(open("/userdata/pi05-deploy/converted_dyn_packed/task_tokens.json"))["4"]["tokens"])
    assert policy.cur_P == 533
    prev = {"old": None, "new": None}
    act_mism = 0
    maxdiff = 0.0
    grip_mism = 0
    nonfinite = 0
    t0 = time.time()
    for fi in range(n):
        r = df.iloc[fi]
        obs = {"agentview_image": np.array(Image.open(io.BytesIO(r["image"]["bytes"]))),
               "robot0_eye_in_hand_image": np.array(Image.open(io.BytesIO(r["wrist_image"]["bytes"])))}
        eps = np.random.default_rng(fi).standard_normal((H, 32)).astype(np.float32)
        outs = {}
        for mode in ("old", "new"):
            if fi == 0 or prev[mode] is None:
                x_init, t_start, steps = eps, 1.0, None
            else:
                shifted = np.concatenate([prev[mode][1:], prev[mode][-1:]], 0)
                x_init = (0.5 * shifted + 0.5 * eps).astype(np.float32)
                t_start, steps = 0.5, 1
            ch = policy.act_full(obs, x_init, t_start=t_start, steps=steps, pack=mode)
            prev[mode] = ch.copy()
            outs[mode] = ch
        if not (np.isfinite(outs["old"]).all() and np.isfinite(outs["new"]).all()):
            nonfinite += 1
        if not np.array_equal(outs["old"], outs["new"]):
            act_mism += 1
        maxdiff = max(maxdiff, float(np.abs(outs["old"] - outs["new"]).max()))
        if np.sign(unnorm_first(outs["old"])[6]) != np.sign(unnorm_first(outs["new"])[6]):
            grip_mism += 1
        if fi % 25 == 24:
            print(f"  Phase C {fi+1}/{n} ({(time.time()-t0)/60:.1f}min)", flush=True)
    res = {"frames": n, "phaseA_pack_byte_mismatch": mism, "phaseA_pad_nonzero_frames": pad_nonzero,
           "phaseA_8bit_grid_max_dev": grid_max,
           "phaseB_vision_out_mismatch": vm,
           "phaseC_action_mismatch": act_mism, "phaseC_max_abs_diff": maxdiff,
           "phaseC_gripper_sign_mismatch": grip_mism, "phaseC_nonfinite_frames": nonfinite}
    json.dump(res, open(f"{OUT_DIR}/accept.json", "w"), indent=1)
    print("Phase C 最终动作:", res, flush=True)
    print("已存", f"{OUT_DIR}/accept.json", flush=True)


if __name__ == "__main__":
    main()
