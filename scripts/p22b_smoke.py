#!/usr/bin/env python3
"""P2-2 第二阶段: 视觉输出 -> 前缀A输入 同卡 offset0 零拷贝绑定 —— P522 单档冒烟验证。

验证内容(独立进程, P522):
  1. 绑定: m_vis.out(卡0) 与 m_pa.prefix_in(卡0) 共享同一块设备 mem(offset0, 同卡)
  2. 缓存一致性: 视觉 NPU 写共享 mem -> 前缀A NPU 读, 无主机中转/无主机同步, 输出与基线逐字节一致
  3. 输出新鲜度: 换帧后前缀A输出随之改变(帧A/帧B/帧A2), 且各自与基线逐字节一致
  4. 尾部保护: 视觉写前 512 行(2,097,152B)后, 尾部文本 embedding 字节保持完整; 文本行仅初始化写一次(常驻)
遇到属性异常/不一致立即保存现场并退出非零。
输出: /userdata/pi05-deploy/results/p2_2_zerocopy/smoke_P522.json
"""
import ctypes as C
import io, json, os, sys, time
import numpy as np
import pandas as pd
from PIL import Image

SC = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SC)
from rknn3_ctypes import Rknn3Model, rknn3_tensor_mem, FLAG_MEMORY_CACHEABLE, SYNC_TO_DEVICE, SYNC_FROM_DEVICE
from p2_policy import prep_u8, rope_np, H, DEN_STEPS, WARM_N, WARM_MODS_DIR, MODS_BIN, CKPT

CASES = "/userdata/pi05-deploy/p2-test/P2-4/cases"
sys.path.insert(0, CASES)
from p2_pack import RGBPacker  # noqa: E402

VIS = ("/userdata/pi05-deploy/p2-test/P2-4/vision_patches.rknn",
       "/userdata/pi05-deploy/p2-test/P2-4/vision_patches.weight")
PA = ("/userdata/pi05-deploy/converted_dyn_fused/prefix_chunk_a_dyn_fused.rknn",
      "/userdata/pi05-deploy/converted_dyn_fused/prefix_chunk_a_dyn_fused.weight")
PB = ("/userdata/pi05-deploy/converted_dyn_fused/prefix_chunk_b_dyn_fused.rknn",
      "/userdata/pi05-deploy/converted_dyn_fused/prefix_chunk_b_dyn_fused.weight")
ACT = ("/userdata/pi05-deploy/results/v5_mods_export/board/action_step_v5_mods.rknn",
       "/userdata/pi05-deploy/results/v5_mods_export/board/action_step_v5_mods.weight")
PQ = "/userdata/pi05-deploy/libero_sample/data/chunk-000/episode_000000.parquet"
TASK_JSON = "/userdata/pi05-deploy/converted_dyn_packed/task_tokens.json"
OUT_DIR = "/userdata/pi05-deploy/results/p2_2_zerocopy"
CARD0, CARD1 = b"0000:01:00.0", b"0001:11:00.0"
P = 522
TASK = 8
TAIL_OFF = 512 * 2048 * 2  # 2,097,152


def dec(cell):
    return np.array(Image.open(io.BytesIO(cell["bytes"])))


def tok_bytes_for(tokens):
    from safetensors import safe_open
    with safe_open(f"{CKPT}/model.safetensors", framework="np") as f:
        ek = "paligemma_with_expert.paligemma.lm_head.weight"
        ek = ek if ek in f.keys() else f"model.{ek}"
        sl = f.get_slice(ek)
        rows = np.stack([sl[t] for t in tokens]).astype(np.float32) * np.float32(np.sqrt(2048.0))
    return rows.astype(np.float16).tobytes()


def attr_check(a, tag, exp_shape=None, exp_dtype=1, exp_layout=0, exp_stride=None, exp_core=0):
    name = a.name.split(b"\0")[0].decode()
    shape = [int(a.shape[k]) for k in range(a.n_dims)]
    stride = [int(a.stride[k]) for k in range(a.n_stride)]
    n_elems = int(a.n_elems)
    ok = (n_elems > 0 and int(a.aligned_size) >= n_elems * 2 and
          int(a.dtype) == exp_dtype and int(a.layout) == exp_layout and
          int(a.core_id) == exp_core and
          (exp_shape is None or shape == exp_shape) and
          (exp_stride is None or stride == exp_stride) and
          int(np.prod(shape)) == n_elems)
    rec = {"tag": tag, "name": name, "shape": shape, "stride": stride, "n_elems": n_elems,
           "aligned_size": int(a.aligned_size), "dtype": int(a.dtype), "layout": int(a.layout),
           "core_id": int(a.core_id), "ok": bool(ok)}
    if not ok:
        raw = C.string_at(C.byref(a), C.sizeof(a))
        fn = f"{OUT_DIR}/attr_anomaly_{tag}_{int(time.time())}.bin"
        open(fn, "wb").write(raw)
        rec["raw_dump"] = fn
        raise RuntimeError(f"属性异常 {tag}: {rec}")
    return rec


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    res = {"P": P, "task": TASK, "checks": {}}
    df = pd.read_parquet(PQ)
    frames = {}
    for idx in (0, 1, 2):
        r = df.iloc[idx]
        frames[idx] = {"agentview_image": dec(r["image"]), "robot0_eye_in_hand_image": dec(r["wrist_image"])}
    ttask = json.load(open(TASK_JSON))
    tok_b = tok_bytes_for(ttask[str(TASK)]["tokens"])
    assert len(tok_b) == (P - 512) * 2048 * 2, (len(tok_b), (P - 512) * 2048 * 2)
    packer = RGBPacker(patches=True)

    t_load = time.time()
    m_vis = Rknn3Model(*VIS, CARD0)
    m_pa = Rknn3Model(*PA, CARD0)
    m_pb = Rknn3Model(*PB, CARD1)
    m_act = Rknn3Model(*ACT, CARD1)
    print(f"加载 {time.time()-t_load:.1f}s", flush=True)
    res["attr_checks"] = [
        attr_check(m_vis.in_attrs[0], "vis_in", exp_shape=[512, 588], exp_stride=[588, 1]),
        attr_check(m_vis.out_attrs[0], "vis_out", exp_shape=[512, 2048], exp_stride=[2048, 1]),
    ]
    ia = {n: m_pa.input_names.index(n) for n in ("prefix_in", "rope_cos", "rope_sin")}
    oa = {n: m_pa.output_names.index(n) for n in ("hidden_mid", "kv_all")}
    ib = {n: m_pb.input_names.index(n) for n in ("hidden_mid", "rope_cos", "rope_sin")}
    ob = m_pb.output_names.index("kv_all")
    ic = {n: m_act.input_names.index(n) for n in
          ("state", "kv_a", "kv_b", "rope_cos_a", "rope_sin_a", "mods_step")}
    sid_pa = next(i for i, sh, _ in m_pa.query_dynamic_shapes() if sh[0] == [P, 2048])
    sid_pb = next(i for i, sh, _ in m_pb.query_dynamic_shapes() if sh[0] == [P, 2048])
    sid_act = next(i for i, sh, _ in m_act.query_dynamic_shapes() if [18 * P, 256] in sh)
    m_pa.set_shape(sid_pa); m_pb.set_shape(sid_pb); m_act.set_shape(sid_act)
    res["attr_checks"].append(attr_check(m_pa.in_attrs[ia["prefix_in"]], "pa_prefix_in",
                                         exp_shape=[P, 2048], exp_stride=[2048, 1]))
    cosT, sinT = rope_np(P)
    m_pa.set_input(ia["rope_cos"], cosT); m_pa.set_input(ia["rope_sin"], sinT)
    m_pb.set_input(ib["rope_cos"], cosT); m_pb.set_input(ib["rope_sin"], sinT)
    ca, sa = rope_np(H, offset=P)
    m_act.set_input(ic["rope_cos_a"], ca[:, None, :])
    m_act.set_input(ic["rope_sin_a"], sa[:, None, :])
    # kv_b 别名(原有 V4/V5 机制, 与本次实验无关但保持链路一致)
    need_kv = max(int(m_pb.out_attrs[ob].aligned_size), int(m_act.in_attrs[ic["kv_b"]].aligned_size))
    kv_shared = m_pb.lib.rknn3_create_mem(m_pb.ctx, C.c_uint64(need_kv), C.c_int32(0), C.c_int32(FLAG_MEMORY_CACHEABLE))
    m_pb._out_tensors[ob].mem = C.cast(kv_shared, C.POINTER(rknn3_tensor_mem))
    m_act._in_tensors[ic["kv_b"]].mem = C.cast(kv_shared, C.POINTER(rknn3_tensor_mem))

    def run_vis_patches(obs):
        f8, w8 = prep_u8(obs["agentview_image"], obs["robot0_eye_in_hand_image"])
        packed = packer.pack(f8, w8)
        mem = m_vis.in_mems[0].contents
        C.memmove(mem.virt_addr, packed.ctypes.data, packed.nbytes)
        m_vis._maybe_sync(m_vis.in_mems[0], SYNC_TO_DEVICE)
        m_vis.run_raw()

    def read_default_vis():
        m_vis._maybe_sync(m_vis.out_mems[0], SYNC_FROM_DEVICE)
        n = m_vis.out_attrs[0].n_elems
        return C.string_at(m_vis.out_mems[0].contents.virt_addr, n * 2)

    def run_pa_and_read():
        m_pa.run_raw()
        hm = m_pa.get_output_bytes(oa["hidden_mid"], sync=True)
        kv = m_pa.get_output_bytes(oa["kv_all"], sync=True)
        return hm, kv

    # ---------- 基线(原路径: 默认 out_mem 读回 + 写默认 prefix_in + 文本行每次写) ----------
    base = {}
    for idx in (0, 1, 2):
        run_vis_patches(frames[idx])
        vb = read_default_vis()
        m_pa.set_input_bytes(ia["prefix_in"], vb, 0, sync=False)
        m_pa.set_input_bytes(ia["prefix_in"], tok_b, TAIL_OFF, sync=True)
        hm, kv = run_pa_and_read()
        base[idx] = {"vis": vb, "hm": hm, "kv": kv}
        print(f"[baseline] frame{idx}: vis={len(vb)} hm={len(hm)} kv={len(kv)}", flush=True)

    # ---------- 零拷贝绑定 ----------
    vis_out_aligned = int(m_vis.out_attrs[0].aligned_size)
    pa_in_aligned = int(m_pa.in_attrs[ia["prefix_in"]].aligned_size)
    assert TAIL_OFF == vis_out_aligned, (TAIL_OFF, vis_out_aligned)
    shared_size = max(vis_out_aligned, pa_in_aligned)
    res["binding"] = {"vis_out_aligned": vis_out_aligned, "pa_in_aligned": pa_in_aligned,
                      "shared_size": shared_size, "tail_offset": TAIL_OFF,
                      "tail_bytes": len(tok_b), "same_card": "card0/card0", "offset": 0}
    m_pa.lib.rknn3_create_mem.restype = C.c_void_p
    m_pa.lib.rknn3_create_mem.argtypes = [C.c_void_p, C.c_uint64, C.c_int32, C.c_int32]
    shared_raw = m_pa.lib.rknn3_create_mem(m_pa.ctx, C.c_uint64(shared_size), C.c_int32(0), C.c_int32(FLAG_MEMORY_CACHEABLE))
    if not shared_raw:
        raise RuntimeError("共享 mem 创建失败")
    shared_ptr = C.cast(shared_raw, C.POINTER(rknn3_tensor_mem))
    # offset0 绑定: vision 输出 -> shared, prefixA prefix_in -> shared
    m_vis._out_tensors[0].mem = shared_ptr
    m_pa._in_tensors[ia["prefix_in"]].mem = shared_ptr
    # 文本行常驻: 仅初始化写一次 + 一次 TO 同步
    C.memmove(shared_ptr.contents.virt_addr + TAIL_OFF, tok_b, len(tok_b))
    m_pa._maybe_sync(shared_ptr, SYNC_TO_DEVICE)
    res["checks"]["text_written_once"] = True
    print(f"绑定完成: shared={shared_size}B (vis_out {vis_out_aligned}, pa_in {pa_in_aligned}), 文本行常驻 {len(tok_b)}B", flush=True)

    def read_tail():
        m_pa._maybe_sync(shared_ptr, SYNC_FROM_DEVICE)
        return C.string_at(shared_ptr.contents.virt_addr + TAIL_OFF, len(tok_b))

    def read_shared_vis():
        m_pa._maybe_sync(shared_ptr, SYNC_FROM_DEVICE)
        return C.string_at(shared_ptr.contents.virt_addr, vis_out_aligned)

    # 绑定后、运行前尾部检查
    tail_ok = []
    tail_ok.append(read_tail() == tok_b)
    zc = {}
    for idx in (0, 1, 2):
        run_vis_patches(frames[idx])
        hm, kv = run_pa_and_read()
        vis_shared = read_shared_vis()
        tail = read_tail()
        zc[idx] = {"vis": vis_shared, "hm": hm, "kv": kv,
                   "vis_eq_base": vis_shared == base[idx]["vis"],
                   "hm_eq_base": hm == base[idx]["hm"],
                   "kv_eq_base": kv == base[idx]["kv"],
                   "tail_ok": tail == tok_b}
        tail_ok.append(tail == tok_b)
        print(f"[zerocopy] frame{idx}: vis_eq={zc[idx]['vis_eq_base']} hm_eq={zc[idx]['hm_eq_base']} "
              f"kv_eq={zc[idx]['kv_eq_base']} tail_ok={zc[idx]['tail_ok']}", flush=True)

    # 新鲜度: frame0 与 frame1 输出必须不同; frame2(=frame0 输入?) 用帧2检查确定性
    fresh = {
        "vis_0_ne_1": zc[0]["vis"] != zc[1]["vis"],
        "hm_0_ne_1": zc[0]["hm"] != zc[1]["hm"],
        "kv_0_ne_1": zc[0]["kv"] != zc[1]["kv"],
    }
    # 再跑一次 frame0 验证可重复性/无残留
    run_vis_patches(frames[0])
    hm0b, kv0b = run_pa_and_read()
    fresh["repeat_frame0_hm_eq"] = (hm0b == zc[0]["hm"])
    fresh["repeat_frame0_kv_eq"] = (kv0b == zc[0]["kv"])
    tail_ok.append(read_tail() == tok_b)

    checks = {
        "vis_eq_base_all": all(zc[i]["vis_eq_base"] for i in (0, 1, 2)),
        "hm_eq_base_all": all(zc[i]["hm_eq_base"] for i in (0, 1, 2)),
        "kv_eq_base_all": all(zc[i]["kv_eq_base"] for i in (0, 1, 2)),
        "tail_intact_all": all(tail_ok),
        "freshness": fresh,
    }
    res["checks"].update(checks)
    passed = (checks["vis_eq_base_all"] and checks["hm_eq_base_all"] and checks["kv_eq_base_all"]
              and checks["tail_intact_all"] and fresh["vis_0_ne_1"] and fresh["hm_0_ne_1"]
              and fresh["kv_0_ne_1"] and fresh["repeat_frame0_hm_eq"] and fresh["repeat_frame0_kv_eq"])
    res["passed"] = bool(passed)
    json.dump(res, open(f"{OUT_DIR}/smoke_P522.json", "w"), indent=1, ensure_ascii=False)
    print("PASSED" if passed else "FAILED", f"{OUT_DIR}/smoke_P522.json", flush=True)

    # 清理: 恢复默认指针, 释放共享 mem, 关闭模型
    m_vis._out_tensors[0].mem = m_vis.out_mems[0]
    m_pa._in_tensors[ia["prefix_in"]].mem = m_pa.in_mems[ia["prefix_in"]]
    m_pa.lib.rknn3_destroy_mem(m_pa.ctx, C.cast(shared_ptr, C.c_void_p))
    m_pb.lib.rknn3_destroy_mem(m_pb.ctx, kv_shared)
    for m in (m_vis, m_pa, m_pb, m_act):
        m.close()
    if not passed:
        sys.exit(2)


if __name__ == "__main__":
    main()
