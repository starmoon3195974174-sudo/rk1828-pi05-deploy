#!/usr/bin/env python3
"""P2: V5 FP16 链 + 视觉输入打包双路径 (old=生产 prep_views+run / new=C查表+常驻缓冲)。

与 run_closed_loop_dyn.py 的 V4/V5 生产链路同构(双卡/kv_b零拷贝/调制常驻/warm1步)。
仅视觉输入打包路径可切换; 输出读回/前缀/动作段代码完全相同。
"""
import ctypes as C
import threading, time
import numpy as np
from PIL import Image

from rknn3_ctypes import Rknn3Model, rknn3_tensor_mem, FLAG_MEMORY_CACHEABLE, SYNC_TO_DEVICE

import sys as _sys
_sys.path.insert(0, "/userdata/pi05-deploy/p2/p2_host_probe")
from p2_pack import RGBPacker  # noqa: E402

VISION = "/userdata/pi05-deploy/vision-full-core8"
PA = "/userdata/pi05-deploy/converted_dyn_fused/prefix_chunk_a_dyn_fused"
PB = "/userdata/pi05-deploy/converted_dyn_fused/prefix_chunk_b_dyn_fused"
ACT = ("/userdata/pi05-deploy/results/v5_mods_export/board/action_step_v5_mods.rknn",
       "/userdata/pi05-deploy/results/v5_mods_export/board/action_step_v5_mods.weight")
CKPT = "/userdata/pi05-deploy/models/pi05_libero_base"
MODS_BIN = "/home/linaro/.cline/data/workspaces/chat/apxinf/devlocal/op-reuse/data/v5/mods_f16.bin"
WARM_MODS_DIR = "/userdata/pi05-deploy/results/v5_warmstart"
CARD0, CARD1 = b"0000:01:00.0", b"0001:11:00.0"
THETA, HD, H = 10000.0, 256, 10
DEN_STEPS = 7
WARM_N = 1


def rope_np(n, offset=0):
    half = HD // 2
    freqs = 1.0 / (THETA ** (2.0 * np.arange(half, dtype=np.float32) / HD))
    ang = (offset + np.arange(n, dtype=np.float32))[:, None] * freqs[None, :]
    return np.cos(ang).astype(np.float32), np.sin(ang).astype(np.float32)


def prep_views(agent_img, wrist_img):
    a = np.asarray(Image.fromarray(np.rot90(agent_img, 2)).resize((224, 224), Image.BILINEAR), np.float32)
    b = np.asarray(Image.fromarray(np.rot90(wrist_img, 2)).resize((224, 224), Image.BILINEAR), np.float32)
    views = (np.stack([a, b], 0) * (2.0 / 255.0) - 1.0)
    return views.transpose(0, 3, 1, 2).astype(np.float32)


def prep_u8(agent_img, wrist_img):
    a = np.asarray(Image.fromarray(np.rot90(agent_img, 2)).resize((224, 224), Image.BILINEAR))
    b = np.asarray(Image.fromarray(np.rot90(wrist_img, 2)).resize((224, 224), Image.BILINEAR))
    return a, b


class P2Policy:
    def __init__(self):
        t_all = time.time()
        self.m_vis = Rknn3Model(f"{VISION}/vision_full.rknn", f"{VISION}/vision_full.weight", CARD0)
        self.m_pa = Rknn3Model(f"{PA}.rknn", f"{PA}.weight", CARD0)
        self.m_pb = Rknn3Model(f"{PB}.rknn", f"{PB}.weight", CARD1)
        self.m_act = Rknn3Model(ACT[0], ACT[1], CARD1)
        self.load_total_s = round(time.time() - t_all, 2)
        self.packer = RGBPacker()  # 常驻缓冲 3.2MB
        self.ia = {n: self.m_pa.input_names.index(n) for n in ("prefix_in", "rope_cos", "rope_sin")}
        self.ib = {n: self.m_pb.input_names.index(n) for n in ("hidden_mid", "rope_cos", "rope_sin")}
        self.oa = {n: self.m_pa.output_names.index(n) for n in ("hidden_mid", "kv_all")}
        self.ob = self.m_pb.output_names.index("kv_all")
        self.ic = {n: self.m_act.input_names.index(n) for n in ("state", "kv_a", "kv_b", "rope_cos_a", "rope_sin_a", "mods_step")}
        self.mod_cold = self._make_mod_bufs(MODS_BIN, DEN_STEPS)
        self.mod_warm = self._make_mod_bufs(f"{WARM_MODS_DIR}/mods_warm_n{WARM_N}_f16.bin", WARM_N)
        self.cur_P = None
        self.kv_shared = None
        self._emb = None

    def _make_mod_bufs(self, path, n):
        mods = np.fromfile(path, dtype=np.float16).reshape(n, 37, 3072)
        mattr = self.m_act.in_attrs[self.ic["mods_step"]]
        bufs = []
        for i in range(n):
            mem = C.cast(self.m_act.lib.rknn3_create_mem(self.m_act.ctx, C.c_uint64(mattr.aligned_size), C.c_int32(0),
                                                         C.c_int32(FLAG_MEMORY_CACHEABLE)), C.POINTER(rknn3_tensor_mem))
            h = mods[i].tobytes()
            C.memmove(mem.contents.virt_addr, h, len(h))
            self.m_act._maybe_sync(mem, SYNC_TO_DEVICE)
            bufs.append(mem)
        return bufs

    def tok_bytes(self, tokens):
        if self._emb is None:
            from safetensors import safe_open
            with safe_open(f"{CKPT}/model.safetensors", framework="np") as f:
                ek = "paligemma_with_expert.paligemma.lm_head.weight"
                ek = ek if ek in f.keys() else f"model.{ek}"
                self._emb = f.get_slice(ek)
        rows = np.stack([self._emb[t] for t in tokens]).astype(np.float32) * np.float32(np.sqrt(2048.0))
        return rows.astype(np.float16).tobytes()

    def _rebind_kv(self):
        if self.kv_shared is not None:
            self.m_pb._out_tensors[self.ob].mem = self.m_pb.out_mems[self.ob]
            self.m_act._in_tensors[self.ic["kv_b"]].mem = self.m_act.in_mems[self.ic["kv_b"]]
            self.m_pb.lib.rknn3_destroy_mem(self.m_pb.ctx, C.cast(self.kv_shared, C.c_void_p))
            self.kv_shared = None
        need = max(int(self.m_pb.out_attrs[self.ob].aligned_size), int(self.m_act.in_attrs[self.ic["kv_b"]].aligned_size))
        assert need > 0
        self.kv_shared = self.m_pb.lib.rknn3_create_mem(self.m_pb.ctx, C.c_uint64(need), C.c_int32(0),
                                                        C.c_int32(FLAG_MEMORY_CACHEABLE))
        self.m_pb._out_tensors[self.ob].mem = C.cast(self.kv_shared, C.POINTER(rknn3_tensor_mem))
        self.m_act._in_tensors[self.ic["kv_b"]].mem = C.cast(self.kv_shared, C.POINTER(rknn3_tensor_mem))

    def set_task(self, tokens):
        P = 512 + len(tokens)
        if P != self.cur_P:
            sid_pa = next(i for i, sh, _ in self.m_pa.query_dynamic_shapes() if sh[0] == [P, 2048])
            sid_pb = next(i for i, sh, _ in self.m_pb.query_dynamic_shapes() if sh[0] == [P, 2048])
            sid_act = next(i for i, sh, _ in self.m_act.query_dynamic_shapes() if [18 * P, 256] in sh)
            self.m_pa.set_shape(sid_pa)
            self.m_pb.set_shape(sid_pb)
            self.m_act.set_shape(sid_act)
            cosT, sinT = rope_np(P)
            self.m_pa.set_input(self.ia["rope_cos"], cosT)
            self.m_pa.set_input(self.ia["rope_sin"], sinT)
            self.m_pb.set_input(self.ib["rope_cos"], cosT)
            self.m_pb.set_input(self.ib["rope_sin"], sinT)
            ca, sa = rope_np(H, offset=P)
            self.m_act.set_input(self.ic["rope_cos_a"], ca[:, None, :])
            self.m_act.set_input(self.ic["rope_sin_a"], sa[:, None, :])
            self._rebind_kv()
            self.cur_P = P
        self._tok_bytes = self.tok_bytes(tokens)

    def act_full(self, obs, x_init, t_start=1.0, steps=None, pack="old", timing=False, record_vel=False):
        T = {}
        t0 = time.perf_counter()
        if pack == "old":
            views = prep_views(obs["agentview_image"], obs["robot0_eye_in_hand_image"])
            t_prep = time.perf_counter()
            self.m_vis.run([views])
            t_vis = time.perf_counter()
        else:
            front, wrist = prep_u8(obs["agentview_image"], obs["robot0_eye_in_hand_image"])
            packed = self.packer.pack(front, wrist)  # 常驻缓冲, 只读视图
            t_prep = time.perf_counter()
            mem = self.m_vis.in_mems[0].contents
            C.memmove(mem.virt_addr, packed.ctypes.data, packed.nbytes)
            self.m_vis._maybe_sync(self.m_vis.in_mems[0], SYNC_TO_DEVICE)
            self.m_vis.run_now()
            t_vis = time.perf_counter()
        vis_bytes = self.m_vis.get_output_bytes(0, sync=False)
        t1 = time.perf_counter()
        self.m_pa.set_input_bytes(self.ia["prefix_in"], vis_bytes, 0, sync=False)
        self.m_pa.set_input_bytes(self.ia["prefix_in"], self._tok_bytes, 512 * 2048 * 2, sync=True)
        self.m_pa.run_raw()
        hm_b = self.m_pa.get_output_bytes(self.oa["hidden_mid"])
        self.m_pb.set_input_bytes(self.ib["hidden_mid"], hm_b, 0, sync=True)
        t2 = time.perf_counter()
        kv_err = []

        def _kv_a_worker():
            try:
                ka = self.m_pa.get_output_bytes(self.oa["kv_all"])
                self.m_act.set_input_bytes(self.ic["kv_a"], ka, 0, sync=False)
            except Exception as e:
                kv_err.append(e)
        th = threading.Thread(target=_kv_a_worker)
        th.start()
        self.m_pb.run_raw()
        th.join()
        if kv_err:
            raise kv_err[0]
        self.m_act._maybe_sync(self.m_act.in_mems[self.ic["kv_a"]], SYNC_TO_DEVICE)
        t3 = time.perf_counter()
        n = steps or DEN_STEPS
        if n == DEN_STEPS and t_start == 1.0:
            mods_list = self.mod_cold
        elif abs(t_start - 0.5) < 1e-9 and n == WARM_N:
            mods_list = self.mod_warm
        else:
            raise RuntimeError(f"no mods table for t_start={t_start} n={n}")
        state = x_init.copy()
        step_pure, vels = [], []
        for i in range(n):
            t = t_start * (1 - i / n)
            self.m_act.set_input(self.ic["state"], state)
            self.m_act._in_tensors[self.ic["mods_step"]].mem = mods_list[i]
            tp = time.perf_counter()
            vel = self.m_act.run_now()[0]
            step_pure.append((time.perf_counter() - tp) * 1000)
            if record_vel:
                vels.append(vel.copy())
            state = state + vel * (-t_start / n)
        t4 = time.perf_counter()
        if timing:
            self.last_seg = {"prep": (t_prep - t0) * 1000, "vision_run": (t_vis - t_prep) * 1000,
                             "vision": (t_vis - t0) * 1000, "vis_read": (t1 - t_vis) * 1000,
                             "prefixA": (t2 - t1) * 1000, "prefixB_kv": (t3 - t2) * 1000,
                             "action": (t4 - t3) * 1000, "e2e": (t4 - t0) * 1000,
                             "action_step_pure": step_pure}
        if record_vel:
            return state, vels
        return state
