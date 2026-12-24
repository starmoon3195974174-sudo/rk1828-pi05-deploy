#!/usr/bin/env python3
"""P2-2b(KV_A 补同步交叠) 公共链路: P2-4 新视觉塔 + 原版前缀A + V5 FP16(mods 常驻) + warm1。
选项:
  zc        : 视觉输出->前缀A输入的 P2-2 同卡 offset0 零拷贝绑定(文本行常驻)
  kvoverlap : KV_A 补同步(SYNC_TO_DEVICE) 移入 _kv_a_worker 与前缀B NPU 计算交叠
生产源码对应(run_closed_loop_dyn.py act_full V4/V5 分支):
  worker: ka=get_output_bytes(kv_all)[FROM同步+host读] ; set_input_bytes(kv_a, ka, 0, sync=False)[memmove]
  main  : m_pb.run_raw() [前缀B, kv_b 零拷贝直写共享缓冲]
  join  ;  main: m_act._maybe_sync(kv_a, SYNC_TO_DEVICE)  # 暴露 32.6ms
依赖: 动作专家启动前 kv_a 必须完成 TO 同步(host->device), kv_b 由前缀B设备直写(无需host同步)。
"""
import ctypes as C
import io, json, os, sys, threading, time
import numpy as np
import pandas as pd
from PIL import Image

SC = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SC)
from rknn3_ctypes import Rknn3Model, rknn3_tensor_mem, FLAG_MEMORY_CACHEABLE, SYNC_TO_DEVICE, SYNC_FROM_DEVICE
from p2_policy import prep_u8, rope_np, H, DEN_STEPS, WARM_N, WARM_MODS_DIR, MODS_BIN, CKPT

CASES = "/userdata/pi05-deploy/p2-test/P2-4/cases"
if CASES not in sys.path:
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
NORM = "/userdata/pi05-deploy/models/pi05_libero_base/norm_stats.json"
OUT_DIR = "/userdata/pi05-deploy/results/p27_kva_overlap"
CARD0, CARD1 = b"0000:01:00.0", b"0001:11:00.0"
TASK_FOR_P = {522: 8, 533: 4, 526: 0, 527: 7, 528: 3, 532: 6}
TAIL_OFF = 512 * 2048 * 2
Q01 = np.asarray(json.load(open(NORM))["norm_stats"]["actions"]["q01"], float)[:7]
Q99 = np.asarray(json.load(open(NORM))["norm_stats"]["actions"]["q99"], float)[:7]


def unnorm_first(chunk):
    return (chunk[0, :7].astype(np.float64) + 1.0) * (Q99 - Q01) / 2.0 + Q01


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


def attr_check(a, tag, exp_shape=None, exp_stride=None):
    name = a.name.split(b"\0")[0].decode()
    shape = [int(a.shape[k]) for k in range(a.n_dims)]
    stride = [int(a.stride[k]) for k in range(a.n_stride)]
    n_elems = int(a.n_elems)
    ok = (n_elems > 0 and int(a.aligned_size) >= n_elems * 2 and int(a.dtype) == 1 and
          int(a.layout) == 0 and int(a.core_id) == 0 and
          (exp_shape is None or shape == exp_shape) and
          (exp_stride is None or stride == exp_stride) and int(np.prod(shape)) == n_elems)
    rec = {"tag": tag, "name": name, "shape": shape, "stride": stride, "n_elems": n_elems,
           "aligned_size": int(a.aligned_size), "dtype": int(a.dtype), "layout": int(a.layout),
           "core_id": int(a.core_id), "ok": bool(ok)}
    if not ok:
        os.makedirs(OUT_DIR, exist_ok=True)
        raw = C.string_at(C.byref(a), C.sizeof(a))
        fn = f"{OUT_DIR}/attr_anomaly_{tag}_{int(time.time())}.bin"
        open(fn, "wb").write(raw)
        rec["raw_dump"] = fn
        raise RuntimeError(f"属性异常 {tag}: {rec}")
    return rec


class Policy:
    def __init__(self):
        t0 = time.time()
        self.m_vis = Rknn3Model(*VIS, CARD0)
        self.m_pa = Rknn3Model(*PA, CARD0)
        self.m_pb = Rknn3Model(*PB, CARD1)
        self.m_act = Rknn3Model(*ACT, CARD1)
        self.load_s = round(time.time() - t0, 2)
        self.packer = RGBPacker(patches=True)
        self.cur_P = None
        self.shared_ptr = None
        self.shared_size = 0
        self.kv_shared = None
        self.mods = {}
        self.attrs = []
        self.ia = {n: self.m_pa.input_names.index(n) for n in ("prefix_in", "rope_cos", "rope_sin")}
        self.oa = {n: self.m_pa.output_names.index(n) for n in ("hidden_mid", "kv_all")}
        self.ib = {n: self.m_pb.input_names.index(n) for n in ("hidden_mid", "rope_cos", "rope_sin")}
        self.ob = self.m_pb.output_names.index("kv_all")
        self.ic = {n: self.m_act.input_names.index(n) for n in
                   ("state", "kv_a", "kv_b", "rope_cos_a", "rope_sin_a", "mods_step")}
        # 创建共享/别名所需 ctypes 签名(避免 64 位指针截断)
        for lib in (self.m_pa.lib, self.m_pb.lib, self.m_act.lib, self.m_vis.lib):
            lib.rknn3_create_mem.restype = C.c_void_p
            lib.rknn3_create_mem.argtypes = [C.c_void_p, C.c_uint64, C.c_int32, C.c_int32]

    # ---------- 配置逐档 ----------
    def set_P(self, P, tok_b):
        self.attrs = []
        self.attrs.append(attr_check(self.m_vis.in_attrs[0], "vis_in", [512, 588], [588, 1]))
        self.attrs.append(attr_check(self.m_vis.out_attrs[0], "vis_out", [512, 2048], [2048, 1]))
        if self.shared_ptr is not None:
            self.m_vis._out_tensors[0].mem = self.m_vis.out_mems[0]
            self.m_pa._in_tensors[self.ia["prefix_in"]].mem = self.m_pa.in_mems[self.ia["prefix_in"]]
            self.m_pa.lib.rknn3_destroy_mem(self.m_pa.ctx, C.cast(self.shared_ptr, C.c_void_p))
            self.shared_ptr = None
        if self.kv_shared is not None:
            self.m_pb._out_tensors[self.ob].mem = self.m_pb.out_mems[self.ob]
            self.m_act._in_tensors[self.ic["kv_b"]].mem = self.m_act.in_mems[self.ic["kv_b"]]
            self.m_pb.lib.rknn3_destroy_mem(self.m_pb.ctx, C.cast(self.kv_shared, C.c_void_p))
            self.kv_shared = None
        sid_pa = next(i for i, sh, _ in self.m_pa.query_dynamic_shapes() if sh[0] == [P, 2048])
        sid_pb = next(i for i, sh, _ in self.m_pb.query_dynamic_shapes() if sh[0] == [P, 2048])
        sid_act = next(i for i, sh, _ in self.m_act.query_dynamic_shapes() if [18 * P, 256] in sh)
        self.m_pa.set_shape(sid_pa); self.m_pb.set_shape(sid_pb); self.m_act.set_shape(sid_act)
        self.attrs.append(attr_check(self.m_pa.in_attrs[self.ia["prefix_in"]], "pa_prefix_in", [P, 2048], [2048, 1]))
        cosT, sinT = rope_np(P)
        self.m_pa.set_input(self.ia["rope_cos"], cosT); self.m_pa.set_input(self.ia["rope_sin"], sinT)
        self.m_pb.set_input(self.ib["rope_cos"], cosT); self.m_pb.set_input(self.ib["rope_sin"], sinT)
        ca, sa = rope_np(H, offset=P)
        self.m_act.set_input(self.ic["rope_cos_a"], ca[:, None, :])
        self.m_act.set_input(self.ic["rope_sin_a"], sa[:, None, :])
        # kv_b 零拷贝别名(原有 V4/V5 机制, 卡1, offset0)
        need_kv = max(int(self.m_pb.out_attrs[self.ob].aligned_size),
                      int(self.m_act.in_attrs[self.ic["kv_b"]].aligned_size))
        kv_raw = self.m_pb.lib.rknn3_create_mem(self.m_pb.ctx, C.c_uint64(need_kv), C.c_int32(0),
                                                 C.c_int32(FLAG_MEMORY_CACHEABLE))
        if not kv_raw:
            raise RuntimeError("kv_b 共享 mem 创建失败")
        self.kv_shared = C.cast(kv_raw, C.POINTER(rknn3_tensor_mem))
        self.m_pb._out_tensors[self.ob].mem = self.kv_shared
        self.m_act._in_tensors[self.ic["kv_b"]].mem = self.kv_shared
        # P2-2 共享 mem(同卡0 offset0): 视觉输出 <-> 前缀A prefix_in
        vis_out_aligned = int(self.m_vis.out_attrs[0].aligned_size)
        pa_in_aligned = int(self.m_pa.in_attrs[self.ia["prefix_in"]].aligned_size)
        assert TAIL_OFF == vis_out_aligned, (TAIL_OFF, vis_out_aligned)
        self.shared_size = max(vis_out_aligned, pa_in_aligned)
        raw = self.m_pa.lib.rknn3_create_mem(self.m_pa.ctx, C.c_uint64(self.shared_size), C.c_int32(0),
                                             C.c_int32(FLAG_MEMORY_CACHEABLE))
        if not raw:
            raise RuntimeError("视觉/前缀A 共享 mem 创建失败")
        self.shared_ptr = C.cast(raw, C.POINTER(rknn3_tensor_mem))
        # 文本行常驻: 写入共享 mem 尾部一次 + TO 同步一次(任务级)
        assert len(tok_b) == (P - 512) * 2048 * 2
        C.memmove(self.shared_ptr.contents.virt_addr + TAIL_OFF, tok_b, len(tok_b))
        self.m_pa._maybe_sync(self.shared_ptr, SYNC_TO_DEVICE)
        self.cur_P = P
        self.tok_len = len(tok_b)
        # 调制表缓冲(与 shape 无关: mods_step aligned 294912 恒定)
        if not self.mods:
            self.mods["cold"] = self._mod_bufs(MODS_BIN, DEN_STEPS)
            self.mods["warm"] = self._mod_bufs(f"{WARM_MODS_DIR}/mods_warm_n{WARM_N}_f16.bin", WARM_N)
        self._set_bind(False)
        return self.attrs

    def _mod_bufs(self, path, n):
        mods = np.fromfile(path, dtype=np.float16).reshape(n, 37, 3072)
        mattr = self.m_act.in_attrs[self.ic["mods_step"]]
        bufs = []
        for i in range(n):
            raw = self.m_act.lib.rknn3_create_mem(self.m_act.ctx, C.c_uint64(mattr.aligned_size), C.c_int32(0),
                                                  C.c_int32(FLAG_MEMORY_CACHEABLE))
            mem = C.cast(raw, C.POINTER(rknn3_tensor_mem))
            h = mods[i].tobytes()
            C.memmove(mem.contents.virt_addr, h, len(h))
            self.m_act._maybe_sync(mem, SYNC_TO_DEVICE)
            bufs.append(mem)
        return bufs

    def _set_bind(self, zc):
        if zc:
            self.m_vis._out_tensors[0].mem = self.shared_ptr
            self.m_pa._in_tensors[self.ia["prefix_in"]].mem = self.shared_ptr
        else:
            self.m_vis._out_tensors[0].mem = self.m_vis.out_mems[0]
            self.m_pa._in_tensors[self.ia["prefix_in"]].mem = self.m_pa.in_mems[self.ia["prefix_in"]]

    # ---------- 单次链执行(可计时/可调试读回) ----------
    def run_chain(self, obs, tok_b, x_init, t_start, steps, mods, zc=False, kvoverlap=False,
                  timing=False, debug=False):
        m_vis, m_pa, m_pb, m_act = self.m_vis, self.m_pa, self.m_pb, self.m_act
        ia, oa, ib, ic = self.ia, self.oa, self.ib, self.ic
        T = {}
        t0 = time.perf_counter()
        self._set_bind(zc)
        f8, w8 = prep_u8(obs["agentview_image"], obs["robot0_eye_in_hand_image"])
        t1 = time.perf_counter()
        packed = self.packer.pack(f8, w8)
        t2 = time.perf_counter()
        C.memmove(m_vis.in_mems[0].contents.virt_addr, packed.ctypes.data, packed.nbytes)
        t3 = time.perf_counter()
        m_vis._maybe_sync(m_vis.in_mems[0], SYNC_TO_DEVICE)
        t4 = time.perf_counter()
        m_vis.run_raw()
        t5 = time.perf_counter()
        vis_b = None
        if not zc:
            m_vis._maybe_sync(m_vis.out_mems[0], SYNC_FROM_DEVICE)
            t6 = time.perf_counter()
            nout = m_vis.out_attrs[0].n_elems
            raw = C.string_at(m_vis.out_mems[0].contents.virt_addr, nout * 2)
            _arr = np.frombuffer(raw, dtype=np.float16).astype(np.float32)
            t7 = time.perf_counter()
            vis_b = m_vis.get_output_bytes(0, sync=False)
            t8 = time.perf_counter()
            m_pa.set_input_bytes(ia["prefix_in"], vis_b, 0, sync=False)
            t9 = time.perf_counter()
            m_pa.set_input_bytes(ia["prefix_in"], tok_b, TAIL_OFF, sync=True)
            t10 = time.perf_counter()
        else:
            t6 = t7 = t8 = t9 = t10 = t5
            if debug:
                m_pa._maybe_sync(self.shared_ptr, SYNC_FROM_DEVICE)
                vis_b = C.string_at(self.shared_ptr.contents.virt_addr, int(m_vis.out_attrs[0].aligned_size))
        m_pa.run_raw()
        t11 = time.perf_counter()
        hm_b = m_pa.get_output_bytes(oa["hidden_mid"], sync=True)
        t12 = time.perf_counter()
        m_pb.set_input_bytes(ib["hidden_mid"], hm_b, 0, sync=True)
        t13 = time.perf_counter()

        # --- KV_A / 前缀B 交叠阶段 ---
        kv_err = []
        w = {}
        dbg = {}

        def _worker():
            try:
                w["s"] = time.perf_counter()
                ka = m_pa.get_output_bytes(oa["kv_all"], sync=True)
                if debug:
                    dbg["ka"] = ka
                w["read_end"] = time.perf_counter()
                m_act.set_input_bytes(ic["kv_a"], ka, 0, sync=False)
                w["write_end"] = time.perf_counter()
                if kvoverlap:
                    m_act._maybe_sync(m_act.in_mems[ic["kv_a"]], SYNC_TO_DEVICE)
                w["end"] = time.perf_counter()
            except Exception as e:
                kv_err.append(e)

        th = threading.Thread(target=_worker)
        t_pb_start = time.perf_counter()
        th.start()
        m_pb.run_raw()
        t_pb_end = time.perf_counter()
        th.join()
        t_join = time.perf_counter()
        if kv_err:
            raise kv_err[0]
        if not kvoverlap:
            m_act._maybe_sync(m_act.in_mems[ic["kv_a"]], SYNC_TO_DEVICE)
        t14 = time.perf_counter()  # kv_a 已设备同步, 动作专家可启动

        state = x_init.copy()
        step_pure = []
        for i in range(steps):
            t = t_start * (1 - i / steps)
            m_act.set_input(ic["state"], state)
            m_act._in_tensors[ic["mods_step"]].mem = mods[i]
            tp = time.perf_counter()
            vel = m_act.run_now()[0]
            step_pure.append((time.perf_counter() - tp) * 1000)
            state = state + vel * (-t_start / steps)
        t15 = time.perf_counter()

        # 交叠/串行指标
        ws, we = w.get("s", t_pb_start), w.get("end", t_pb_start)
        overlap = max(0.0, min(we, t_pb_end) - max(ws, t_pb_start)) * 1000
        w_total = (we - ws) * 1000
        kva_read = (w.get("read_end", ws) - ws) * 1000
        kva_write = (w.get("write_end", ws) - w.get("read_end", ws)) * 1000
        kva_sync = (we - w.get("write_end", ws)) * 1000 if kvoverlap else (t14 - t_join) * 1000
        join_wait = max(0.0, t_join - max(t_pb_end, we)) * 1000
        serial_after_pb = (t14 - t_pb_end) * 1000  # 前缀B结束到动作专家可启动的串行等待
        T = {"prep": (t1-t0)*1000, "pack": (t2-t1)*1000, "memmove": (t3-t2)*1000,
             "sync_in": (t4-t3)*1000, "npu": (t5-t4)*1000,
             "out_sync": (t6-t5)*1000, "out_read": (t7-t6)*1000, "vis_bytes": (t8-t7)*1000,
             "vis_to_prefix": (t9-t8)*1000, "tok_write_sync": (t10-t9)*1000,
             "prefixA_run": (t11-t10)*1000, "hm_read": (t12-t11)*1000, "hm_write_sync": (t13-t12)*1000,
             "prefixB_run": (t_pb_end - t_pb_start)*1000,
             "kva_worker_total": w_total, "kva_read": kva_read, "kva_write": kva_write,
             "kva_sync": kva_sync, "overlap": overlap, "join_wait": join_wait,
             "serial_after_pb": serial_after_pb,
             "prefixB_seg": (t14 - t13)*1000, "action": (t15-t14)*1000,
             "vision_seg": (t10-t0)*1000 if not zc else (t5-t0)*1000,
             "prefixA_seg": (t13 - (t10 if not zc else t5))*1000,
             "e2e": (t15-t0)*1000,
             "action_step_pure": step_pure,
             "kva_kv_end": we, "kva_pb_start": t_pb_start, "kva_pb_end": t_pb_end}
        out = {"state": state, "T": T, "hm": hm_b}
        if debug:
            # 调试读回: kv_all(复用 worker 读到的字节, 避免额外同步), 共享 mem 尾部文本, kv_a 输入缓冲内容
            kv_b = dbg.get("ka")
            if kv_b is None:
                kv_b = m_pa.get_output_bytes(oa["kv_all"], sync=True)
            out["vis"] = vis_b
            out["kv"] = kv_b
            out["tail"] = (C.string_at(self.shared_ptr.contents.virt_addr + TAIL_OFF, self.tok_len) if zc else None)
            m_act._maybe_sync(m_act.in_mems[ic["kv_a"]], SYNC_FROM_DEVICE)
            out["kv_a_mem"] = C.string_at(m_act.in_mems[ic["kv_a"]].contents.virt_addr,
                                          int(m_act.in_attrs[ic["kv_a"]].n_elems) * 2)
        return out

    def close(self):
        try:
            self._set_bind(False)
            if self.shared_ptr is not None:
                self.m_pa.lib.rknn3_destroy_mem(self.m_pa.ctx, C.cast(self.shared_ptr, C.c_void_p))
                self.shared_ptr = None
            if self.kv_shared is not None:
                self.m_pb._out_tensors[self.ob].mem = self.m_pb.out_mems[self.ob]
                self.m_act._in_tensors[self.ic["kv_b"]].mem = self.m_act.in_mems[self.ic["kv_b"]]
                self.m_pb.lib.rknn3_destroy_mem(self.m_pb.ctx, C.cast(self.kv_shared, C.c_void_p))
                self.kv_shared = None
        finally:
            for m in (self.m_vis, self.m_pa, self.m_pb, self.m_act):
                m.close()
