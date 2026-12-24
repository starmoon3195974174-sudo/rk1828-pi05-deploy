#!/usr/bin/env python3
"""LIBERO-10 全任务闭环评测(动态打包模型版)。

- 10 任务 × EVAL_SEEDS 局(默认 5 种子 = 50 局), 每局重置官方初始状态, 最多 EVAL_MAX_STEPS 步
- 每步: 最新双相机观测(转180°) → 视觉+前缀A/B+完整10步去噪(关闭 warm-start) → chunk[0] 动作
- 按任务 token 数自动 set_shape(6 档), RoPE 按实际 P 生成, 关闭 warm-start
- 记录: 成功/步数/每步推理耗时(P50/P95 辅助指标), 每局录像, 逐任务+全局汇总
"""
import json, os, sys, time
import numpy as np

os.environ.setdefault("DISPLAY", ":0")
os.environ.setdefault("MUJOCO_GL", "glx")

from PIL import Image
from safetensors import safe_open
import imageio.v2 as imageio

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rknn3_ctypes import Rknn3Model
from libero.libero import benchmark
from libero.libero.envs import OffScreenRenderEnv

VISION = "/userdata/pi05-deploy/vision-full-core8"
CKPT = "/userdata/pi05-deploy/models/pi05_libero_base"
FAST = os.environ.get("EVAL_FAST", "0") == "1"
FUSED = os.environ.get("EVAL_FUSED", "0") == "1"
V4 = os.environ.get("EVAL_V4", "0") == "1"  # 分卡+双输入动作+kv_b零拷贝
V5 = os.environ.get("EVAL_V5", "0") == "1"  # V4布局+V5动作(调制常驻)
DYN = os.environ.get("EVAL_MODEL_DIR", "/userdata/pi05-deploy/converted_dyn_fused" if FUSED else "/userdata/pi05-deploy/converted_dyn_packed")
SPLIT = "/userdata/pi05-deploy/v4_split_kv"  # V4 双输入动作专家
V5DIR = "/userdata/pi05-deploy/results/v5_mods_export/board"  # V5 调制预计算动作专家
MODS_BIN = "/home/linaro/.cline/data/workspaces/chat/apxinf/devlocal/op-reuse/data/v5/mods_f16.bin"
_suffix = "_v5" if V5 else ("_v4" if V4 else ("_fused" if FUSED else ("_fast" if FAST else "")))
OUT = os.environ.get("EVAL_OUT", "/userdata/pi05-deploy/results/closed_loop_dyn" + _suffix)
BDDL_DIR = "/userdata/pi05-deploy/libero_src/libero/libero/bddl_files/libero_10"
NORM = json.load(open(f"{CKPT}/norm_stats.json"))["norm_stats"]["actions"]
CARD0, CARD1 = b"0000:01:00.0", b"0001:11:00.0"
THETA, HD, H = 10000.0, 256, 10
MAX_STEPS = int(os.environ.get("EVAL_MAX_STEPS", "300"))
DEN_STEPS = int(os.environ.get("EVAL_DENOISE_STEPS", "10"))
WARM = os.environ.get("EVAL_WARM", "0") == "1"  # warm-start: 移位缓存+混噪(alpha=0.5)+t_start=0.5单步
# V5 warm-start: EVAL_WARM_N=1/2/3 → 每局首次推理冷启动(7步), 之后 warm-start N 步(t_start=0.5, alpha=0.5)
WARM_N = int(os.environ.get("EVAL_WARM_N", "0"))
WARM_MODS_DIR = "/userdata/pi05-deploy/results/v5_warmstart"
# 优化开关(默认 D 组合): OPT_ZC=P2-2 视觉零拷贝; OPT_KV=P2-7 KV_A 补同步入 worker 交叠
OPT_ZC = os.environ.get("EVAL_OPT_ZC", "1") == "1"
OPT_KV = os.environ.get("EVAL_OPT_KV", "1") == "1"
TIMING = os.environ.get("EVAL_TIMING", "0") == "1"  # 记录分段耗时到 policy.last_seg
TRACE = os.environ.get("EVAL_TRACE", "0") == "1"  # 逐动作 trace 落盘(冒烟诊断用)
SEEDS = [int(x) for x in os.environ.get("EVAL_SEEDS", "7,8,9,10,11").split(",")]
TASKS = os.environ.get("EVAL_TASKS", "0-9")
TASK_LIST = list(range(10)) if TASKS == "0-9" else [int(x) for x in TASKS.split(",")]
# 定点重跑模式: EVAL_RETRY="0:7,10,11;4:10" → 只跑这些(任务,种子), 录像进 retry 子目录
RETRY = os.environ.get("EVAL_RETRY", "")
if RETRY:
    TASK_SEED = {}
    for part in RETRY.split(";"):
        t, ss = part.split(":")
        TASK_SEED[int(t)] = [int(s) for s in ss.split(",")]
    OUT_SUB = os.path.join(OUT, f"retry{MAX_STEPS}")
else:
    TASK_SEED = {t: list(SEEDS) for t in TASK_LIST}
    OUT_SUB = OUT


def rope_np(n, offset=0):
    half = HD // 2
    freqs = 1.0 / (THETA ** (2.0 * np.arange(half, dtype=np.float32) / HD))
    ang = (offset + np.arange(n, dtype=np.float32))[:, None] * freqs[None, :]
    return np.cos(ang).astype(np.float32), np.sin(ang).astype(np.float32)


def t_emb_of(t):
    frac = np.arange(512, dtype=np.float64) / 511
    phase = t * 2 * np.pi / (4e-3 * 1000.0 ** frac)
    return np.concatenate([np.sin(phase), np.cos(phase)])[None, :].astype(np.float32)


def prep_views(agent_img, wrist_img):
    a = np.asarray(Image.fromarray(np.rot90(agent_img, 2)).resize((224, 224), Image.BILINEAR), np.float32)
    b = np.asarray(Image.fromarray(np.rot90(wrist_img, 2)).resize((224, 224), Image.BILINEAR), np.float32)
    views = (np.stack([a, b], 0) * (2.0 / 255.0) - 1.0)
    return views.transpose(0, 3, 1, 2).astype(np.float32)


def prep_u8(agent_img, wrist_img):
    a = np.asarray(Image.fromarray(np.rot90(agent_img, 2)).resize((224, 224), Image.BILINEAR))
    b = np.asarray(Image.fromarray(np.rot90(wrist_img, 2)).resize((224, 224), Image.BILINEAR))
    return a, b


def unnormalize(a32):
    q01 = np.asarray(NORM["q01"], dtype=np.float64)[:7]
    q99 = np.asarray(NORM["q99"], dtype=np.float64)[:7]
    return (a32[:, :7] + 1.0) * (q99 - q01) / 2.0 + q01


class CardPolicyDyn:
    def __init__(self):
        t0 = time.time()
        self.m_vis = Rknn3Model("/userdata/pi05-deploy/p2-test/P2-4/vision_patches.rknn",
                                "/userdata/pi05-deploy/p2-test/P2-4/vision_patches.weight", CARD0)
        _cases = "/userdata/pi05-deploy/p2-test/P2-4/cases"
        if _cases not in sys.path:
            sys.path.insert(0, _cases)
        from p2_pack import RGBPacker
        self.packer = RGBPacker(patches=True)  # P2-4 patches [512,588] 快速打包
        self.shared_ptr = None  # P2-2 视觉输出<->前缀A输入 共享 mem(卡0 offset0)
        if V4 or V5:
            self.m_pa = Rknn3Model(f"/userdata/pi05-deploy/converted_dyn_fused/prefix_chunk_a_dyn_fused.rknn",
                                   f"/userdata/pi05-deploy/converted_dyn_fused/prefix_chunk_a_dyn_fused.weight", CARD0)
            self.m_pb = Rknn3Model(f"/userdata/pi05-deploy/converted_dyn_fused/prefix_chunk_b_dyn_fused.rknn",
                                   f"/userdata/pi05-deploy/converted_dyn_fused/prefix_chunk_b_dyn_fused.weight", CARD1)
            if V5:
                self.m_act = Rknn3Model(f"{V5DIR}/action_step_v5_mods.rknn", f"{V5DIR}/action_step_v5_mods.weight", CARD1)
            else:
                self.m_act = Rknn3Model(f"{SPLIT}/action_step_dyn_split_kv.rknn", f"{SPLIT}/action_step_dyn_split_kv.weight", CARD1)
            self.kv_shared = None  # kv_b 共享缓冲(前缀B输出=动作kv_b输入, 偏移0, 同卡同核)
        elif FUSED:
            self.m_pa = Rknn3Model(f"{DYN}/prefix_chunk_a_dyn_fused.rknn", f"{DYN}/prefix_chunk_a_dyn_fused.weight", CARD0)
            self.m_pb = Rknn3Model(f"{DYN}/prefix_chunk_b_dyn_fused.rknn", f"{DYN}/prefix_chunk_b_dyn_fused.weight", CARD0)
            self.m_act = Rknn3Model(f"{DYN}/action_step_dyn_fused.rknn", f"{DYN}/action_step_dyn_fused.weight", CARD1)
        else:
            self.m_pa = Rknn3Model(f"{DYN}/prefix_chunk_a/prefix_chunk_a_dyn_packed.rknn",
                                   f"{DYN}/prefix_chunk_a/prefix_chunk_a_dyn_packed.weight", CARD0)
            self.m_pb = Rknn3Model(f"{DYN}/prefix_chunk_b/prefix_chunk_b_dyn_packed.rknn",
                                   f"{DYN}/prefix_chunk_b/prefix_chunk_b_dyn_packed.weight", CARD0)
            self.m_act = Rknn3Model(f"{DYN}/action_step/action_step_dyn_packed.rknn",
                                    f"{DYN}/action_step/action_step_dyn_packed.weight", CARD1)
        print(f"模型加载 {time.time()-t0:.1f}s", flush=True)
        with safe_open(f"{CKPT}/model.safetensors", framework="np") as f:
            ek = "paligemma_with_expert.paligemma.lm_head.weight"
            ek = ek if ek in f.keys() else f"model.{ek}"
            self.emb = f.get_slice(ek)
        self.ia = {n: self.m_pa.input_names.index(n) for n in ("prefix_in", "rope_cos", "rope_sin")}
        self.ib = {n: self.m_pb.input_names.index(n) for n in ("hidden_mid", "rope_cos", "rope_sin")}
        if V4 or V5:
            self.oa = {n: self.m_pa.output_names.index(n) for n in ("hidden_mid", "kv_all")}
            self.ob = self.m_pb.output_names.index("kv_all")
            names = ("state", "kv_a", "kv_b", "rope_cos_a", "rope_sin_a", "mods_step") if V5 else                     ("state", "t_emb", "kv_a", "kv_b", "rope_cos_a", "rope_sin_a")
            self.ic = {n: self.m_act.input_names.index(n) for n in names}
        elif FUSED:
            self.oa = {n: self.m_pa.output_names.index(n) for n in ("hidden_mid", "kv_all")}
            self.ob = self.m_pb.output_names.index("kv_all")
            self.ic = {n: self.m_act.input_names.index(n) for n in
                       ("state", "t_emb", "kv_all", "rope_cos_a", "rope_sin_a")}
        else:
            self.oa = {n: self.m_pa.output_names.index(n) for n in ("hidden_mid", "k_all", "v_all")}
            self.ob = {n: self.m_pb.output_names.index(n) for n in ("k_all", "v_all")}
            self.ic = {n: self.m_act.input_names.index(n) for n in
                       ("state", "t_emb", "k_all_a", "v_all_a", "k_all_b", "v_all_b", "rope_cos_a", "rope_sin_a")}
        self.cur_P = None
        self.mod_bufs = None
        self.warm_mod_bufs_by_n = None
        if V5:
            self._v5_mod_bufs_init()
            if WARM_N > 0:
                self._v5_warm_mod_bufs_init(WARM_N)
        if FAST or FUSED or V4:
            self.t_embs = [t_emb_of(1.0 - i / DEN_STEPS) for i in range(DEN_STEPS)]
            print(f"  快速传输路径: FAST={FAST} FUSED={FUSED} 去噪步数={DEN_STEPS}", flush=True)

    def set_task(self, tokens):
        P = 512 + len(tokens)
        if P != self.cur_P:
            if getattr(self, "shared_ptr", None) is not None:
                self._zc_release()
            t0 = time.time()
            sid = next(i for i, sh, _ in self.m_pa.query_dynamic_shapes() if sh[0] == [P, 2048])
            self.m_pa.set_shape(sid); self.m_pb.set_shape(sid); self.m_act.set_shape(sid)
            cosT, sinT = rope_np(P)
            ca, sa = rope_np(H, offset=P)
            self.m_pa.set_input(self.ia["rope_cos"], cosT); self.m_pa.set_input(self.ia["rope_sin"], sinT)
            self.m_pb.set_input(self.ib["rope_cos"], cosT); self.m_pb.set_input(self.ib["rope_sin"], sinT)
            self.m_act.set_input(self.ic["rope_cos_a"], ca[:, None, :])
            self.m_act.set_input(self.ic["rope_sin_a"], sa[:, None, :])
            if V4 or V5:
                self._v4_rebind()  # set_shape 重建了 tensor 数组, 别名需重装
            self.cur_P = P
            print(f"  切形状 P={P} (id={sid}, {time.time()-t0:.2f}s)", flush=True)
        self.tok_rows = np.stack([self.emb[t] for t in tokens]).astype(np.float32) * np.float32(np.sqrt(2048.0))
        self._tok_bytes = self.tok_rows.astype(np.float16).tobytes()
        if (V4 or V5) and OPT_ZC:
            self._zc_bind()

    def _v5_mod_bufs_init(self):
        """V5: 7个调制缓冲常驻卡1, 初始化一次性写入(零偏移), 逐步换指针。"""
        import ctypes as C
        from rknn3_ctypes import rknn3_tensor_mem, FLAG_MEMORY_CACHEABLE, SYNC_TO_DEVICE
        mods = np.fromfile(MODS_BIN, dtype=np.float16).reshape(DEN_STEPS, 37, 3072)
        mattr = self.m_act.in_attrs[self.ic["mods_step"]]
        self.mod_bufs = []
        for i in range(DEN_STEPS):
            mem = C.cast(self.m_act.lib.rknn3_create_mem(self.m_act.ctx, C.c_uint64(mattr.aligned_size),
                                                         C.c_int32(0), C.c_int32(FLAG_MEMORY_CACHEABLE)),
                         C.POINTER(rknn3_tensor_mem))
            h = mods[i].tobytes()
            C.memmove(mem.contents.virt_addr, h, len(h))
            self.m_act._maybe_sync(mem, SYNC_TO_DEVICE)
            self.mod_bufs.append(mem)
        print(f"  V5: {DEN_STEPS}步调制片常驻卡1 完毕", flush=True)

    def _v5_warm_mod_bufs_init(self, n=None):
        """V5 warm-start: 按 N 步的精确时间点(t=t_start*(1-i/N), t_start=0.5)调制片常驻卡1。"""
        import ctypes as C
        from rknn3_ctypes import rknn3_tensor_mem, FLAG_MEMORY_CACHEABLE, SYNC_TO_DEVICE
        n = n or WARM_N
        path = f"{WARM_MODS_DIR}/mods_warm_n{n}_f16.bin"
        mods = np.fromfile(path, dtype=np.float16).reshape(n, 37, 3072)
        mattr = self.m_act.in_attrs[self.ic["mods_step"]]
        bufs = []
        for i in range(n):
            mem = C.cast(self.m_act.lib.rknn3_create_mem(self.m_act.ctx, C.c_uint64(mattr.aligned_size),
                                                         C.c_int32(0), C.c_int32(FLAG_MEMORY_CACHEABLE)),
                         C.POINTER(rknn3_tensor_mem))
            h = mods[i].tobytes()
            C.memmove(mem.contents.virt_addr, h, len(h))
            self.m_act._maybe_sync(mem, SYNC_TO_DEVICE)
            bufs.append(mem)
        if self.warm_mod_bufs_by_n is None:
            self.warm_mod_bufs_by_n = {}
        self.warm_mod_bufs_by_n[n] = bufs
        print(f"  V5 warm-start: N={n} 步调制片(精确时间点 t_start=0.5)常驻卡1 完毕", flush=True)

    def _v4_rebind(self):
        """V4 切档后重装共享缓冲(§4.1.2: 解绑→所有者释放→切档→查询→分配→偏移0绑定)。"""
        import ctypes as C
        from rknn3_ctypes import rknn3_tensor_mem, FLAG_MEMORY_CACHEABLE
        if self.kv_shared is not None:
            self.m_pb._out_tensors[self.ob].mem = self.m_pb.out_mems[self.ob]
            self.m_act._in_tensors[self.ic["kv_b"]].mem = self.m_act.in_mems[self.ic["kv_b"]]
            self.m_pb.lib.rknn3_destroy_mem(self.m_pb.ctx, C.cast(self.kv_shared, C.c_void_p))
            self.kv_shared = None
        need = max(int(self.m_pb.out_attrs[self.ob].aligned_size), int(self.m_act.in_attrs[self.ic["kv_b"]].aligned_size))
        assert need > 0, "kv_b 对齐容量查询为零, 按规程停"
        self.kv_shared = self.m_pb.lib.rknn3_create_mem(self.m_pb.ctx, C.c_uint64(need), C.c_int32(0), C.c_int32(FLAG_MEMORY_CACHEABLE))
        self.m_pb._out_tensors[self.ob].mem = C.cast(self.kv_shared, C.POINTER(rknn3_tensor_mem))
        self.m_act._in_tensors[self.ic["kv_b"]].mem = C.cast(self.kv_shared, C.POINTER(rknn3_tensor_mem))

    def _zc_release(self):
        import ctypes as C
        if getattr(self, "shared_ptr", None) is not None:
            self.m_vis._out_tensors[0].mem = self.m_vis.out_mems[0]
            self.m_pa._in_tensors[self.ia["prefix_in"]].mem = self.m_pa.in_mems[self.ia["prefix_in"]]
            self.m_pa.lib.rknn3_destroy_mem(self.m_pa.ctx, C.cast(self.shared_ptr, C.c_void_p))
            self.shared_ptr = None

    def _zc_bind(self):
        """P2-2: 视觉输出(卡0) 与 前缀A prefix_in(卡0) 共享同卡 offset0 mem; 文本行常驻尾部一次写入+同步。"""
        import ctypes as C
        from rknn3_ctypes import rknn3_tensor_mem, FLAG_MEMORY_CACHEABLE, SYNC_TO_DEVICE
        self._zc_release()
        vis_out_aligned = int(self.m_vis.out_attrs[0].aligned_size)
        pa_in_aligned = int(self.m_pa.in_attrs[self.ia["prefix_in"]].aligned_size)
        tail_off = 512 * 2048 * 2
        assert vis_out_aligned == tail_off, (vis_out_aligned, tail_off)
        shared_size = max(vis_out_aligned, pa_in_aligned)
        self.m_pa.lib.rknn3_create_mem.restype = C.c_void_p
        self.m_pa.lib.rknn3_create_mem.argtypes = [C.c_void_p, C.c_uint64, C.c_int32, C.c_int32]
        raw = self.m_pa.lib.rknn3_create_mem(self.m_pa.ctx, C.c_uint64(shared_size), C.c_int32(0),
                                             C.c_int32(FLAG_MEMORY_CACHEABLE))
        if not raw:
            raise RuntimeError("zc shared mem 创建失败")
        self.shared_ptr = C.cast(raw, C.POINTER(rknn3_tensor_mem))
        assert len(self._tok_bytes) <= shared_size - tail_off
        C.memmove(self.shared_ptr.contents.virt_addr + tail_off, self._tok_bytes, len(self._tok_bytes))
        self.m_pa._maybe_sync(self.shared_ptr, SYNC_TO_DEVICE)
        self.m_vis._out_tensors[0].mem = self.shared_ptr
        self.m_pa._in_tensors[self.ia["prefix_in"]].mem = self.shared_ptr

    def act_full(self, obs, x_init, t_start=1.0, steps=None):
        views = None if (V4 or V5) else prep_views(obs["agentview_image"], obs["robot0_eye_in_hand_image"])
        if V4 or V5:
            import threading, ctypes as C
            from rknn3_ctypes import SYNC_TO_DEVICE
            t0 = time.perf_counter()
            f8, w8 = prep_u8(obs["agentview_image"], obs["robot0_eye_in_hand_image"])
            packed = self.packer.pack(f8, w8)
            C.memmove(self.m_vis.in_mems[0].contents.virt_addr, packed.ctypes.data, packed.nbytes)
            self.m_vis._maybe_sync(self.m_vis.in_mems[0], SYNC_TO_DEVICE)
            self.m_vis.run_raw()
            if not OPT_ZC:
                # P2-4 原路径: 输出同步+读回主机 -> 写 prefix_in(视觉行 + 文本行每步)
                from rknn3_ctypes import SYNC_FROM_DEVICE
                self.m_vis._maybe_sync(self.m_vis.out_mems[0], SYNC_FROM_DEVICE)
                nout = self.m_vis.out_attrs[0].n_elems
                _raw = C.string_at(self.m_vis.out_mems[0].contents.virt_addr, nout * 2)
                _arr = np.frombuffer(_raw, dtype=np.float16).astype(np.float32)
                vis_bytes = self.m_vis.get_output_bytes(0, sync=False)
                self.m_pa.set_input_bytes(self.ia["prefix_in"], vis_bytes, 0, sync=False)
                self.m_pa.set_input_bytes(self.ia["prefix_in"], self._tok_bytes, 512 * 2048 * 2, sync=True)
            t1 = time.perf_counter()
            self.m_pa.run_raw()  # OPT_ZC: 前缀A 直读共享 mem(文本行常驻尾部)
            # hidden_mid 跨卡(卡0→卡1): 物理上必须主机搬运
            hm_b = self.m_pa.get_output_bytes(self.oa["hidden_mid"])
            self.m_pb.set_input_bytes(self.ib["hidden_mid"], hm_b, 0, sync=True)
            t2 = time.perf_counter()
            # kv_a(卡0产出)主机写入动作kv_a; 与前缀B计算交叠
            kv_err = []
            def _kv_a_worker():
                try:
                    ka = self.m_pa.get_output_bytes(self.oa["kv_all"])
                    self.m_act.set_input_bytes(self.ic["kv_a"], ka, 0, sync=False)
                    if OPT_KV:
                        self.m_act._maybe_sync(self.m_act.in_mems[self.ic["kv_a"]], SYNC_TO_DEVICE)  # KV_A 补同步入worker, 与前缀B交叠
                except Exception as e:
                    kv_err.append(e)
            th = threading.Thread(target=_kv_a_worker); th.start()
            self.m_pb.run_raw()  # kv_b 直写共享缓冲(零拷贝)
            th.join()
            if kv_err:
                raise kv_err[0]
            if not OPT_KV:
                self.m_act._maybe_sync(self.m_act.in_mems[self.ic["kv_a"]], SYNC_TO_DEVICE)  # 基线: 补同步在主线程(暴露)
            t3 = time.perf_counter()
            n = steps or DEN_STEPS
            if V5:
                # 严格按 (t_start, n) 选调制表, 禁止错配(截取原7步表末尾代替等)
                if n == DEN_STEPS and t_start == 1.0:
                    mods_list = self.mod_bufs
                elif (abs(t_start - 0.5) < 1e-9 and self.warm_mod_bufs_by_n is not None
                      and n in self.warm_mod_bufs_by_n):
                    mods_list = self.warm_mod_bufs_by_n[n]
                else:
                    raise RuntimeError(f"V5: no mods table for t_start={t_start} n={n}")
            state = x_init.copy()
            for i in range(n):
                t = t_start * (1 - i / n)
                self.m_act.set_input(self.ic["state"], state)
                if V5:
                    self.m_act._in_tensors[self.ic["mods_step"]].mem = mods_list[i]  # 零拷贝换指针
                else:
                    te = self.t_embs[i] if (t_start == 1.0 and n == DEN_STEPS) else t_emb_of(t)
                    self.m_act.set_input(self.ic["t_emb"], te)
                state = state + self.m_act.run_now()[0] * (-t_start / n)
            t4 = time.perf_counter()
            if TIMING:
                self.last_seg = {"vision": (t1 - t0) * 1000, "prefixA": (t2 - t1) * 1000,
                                 "prefixB_kv": (t3 - t2) * 1000, "action": (t4 - t3) * 1000,
                                 "e2e": (t4 - t0) * 1000}
            return state
        if FUSED:
            import threading
            self.m_vis.run([views])
            vis_bytes = self.m_vis.get_output_bytes(0, sync=False)
            self.m_pa.set_input_bytes(self.ia["prefix_in"], vis_bytes, 0, sync=False)
            self.m_pa.set_input_bytes(self.ia["prefix_in"], self._tok_bytes, 512 * 2048 * 2, sync=True)  # 单次sync
            self.m_pa.run_raw()
            self.m_pa.handoff(self.oa["hidden_mid"], self.m_pb, self.ib["hidden_mid"])
            kv_err = []
            def _kv_a_worker():  # 前缀B计算期间并行回读A的K/V并写动作卡(不sync)
                try:
                    ka = self.m_pa.get_output_bytes(self.oa["kv_all"])
                    self.m_act.set_input_bytes(self.ic["kv_all"], ka, 0, sync=False)
                except Exception as e:
                    kv_err.append(e)
            th = threading.Thread(target=_kv_a_worker)
            th.start()
            self.m_pb.run_raw()
            th.join()
            if kv_err:
                raise kv_err[0]
            kv_b = self.m_pb.get_output_bytes(self.ob)
            self.m_act.set_input_bytes(self.ic["kv_all"], kv_b, 18 * self.cur_P * 256 * 2, sync=True)
            state = x_init.copy()
            n = steps or DEN_STEPS
            for i in range(n):
                t = t_start * (1 - i / n)
                te = self.t_embs[i] if (t_start == 1.0 and n == DEN_STEPS) else t_emb_of(t)
                self.m_act.set_input(self.ic["state"], state)
                self.m_act.set_input(self.ic["t_emb"], te)
                state = state + self.m_act.run_now()[0] * (-t_start / n)
            return state
        if FAST:
            self.m_vis.run([views])
            vis_bytes = self.m_vis.get_output_bytes(0, sync=False)
            self.m_pa.set_input_bytes(self.ia["prefix_in"], vis_bytes, 0)
            self.m_pa.set_input_bytes(self.ia["prefix_in"], self._tok_bytes, 512 * 2048 * 2)
            self.m_pa.run_raw()
            self.m_pa.handoff(self.oa["hidden_mid"], self.m_pb, self.ib["hidden_mid"])
            self.m_pb.run_raw()
            self.m_act.set_input(self.ic["k_all_a"], self.m_pa.get_output_fp16(self.oa["k_all"]))
            self.m_act.set_input(self.ic["v_all_a"], self.m_pa.get_output_fp16(self.oa["v_all"]))
            self.m_act.set_input(self.ic["k_all_b"], self.m_pb.get_output_fp16(self.ob["k_all"]))
            self.m_act.set_input(self.ic["v_all_b"], self.m_pb.get_output_fp16(self.ob["v_all"]))
            state = x_init.copy()
            n = steps or DEN_STEPS
            for i in range(n):
                t = t_start * (1 - i / n)
                te = self.t_embs[i] if (t_start == 1.0 and n == DEN_STEPS) else t_emb_of(t)
                self.m_act.set_input(self.ic["state"], state)
                self.m_act.set_input(self.ic["t_emb"], te)
                state = state + self.m_act.run_now()[0] * (-t_start / n)
            return state
        features = self.m_vis.run([views])[0]
        prefix_in = np.concatenate([features, self.tok_rows], 0).astype(np.float32)
        self.m_pa.set_input(self.ia["prefix_in"], prefix_in)
        outs_a = self.m_pa.run_now()
        self.m_pb.set_input(self.ib["hidden_mid"], outs_a[self.oa["hidden_mid"]])
        outs_b = self.m_pb.run_now()
        self.m_act.set_input(self.ic["k_all_a"], outs_a[self.oa["k_all"]])
        self.m_act.set_input(self.ic["v_all_a"], outs_a[self.oa["v_all"]])
        self.m_act.set_input(self.ic["k_all_b"], outs_b[self.ob["k_all"]])
        self.m_act.set_input(self.ic["v_all_b"], outs_b[self.ob["v_all"]])
        state = x_init.copy()
        n = steps or DEN_STEPS
        for i in range(n):
            t = t_start * (1 - i / n)
            self.m_act.set_input(self.ic["state"], state)
            self.m_act.set_input(self.ic["t_emb"], t_emb_of(t))
            state = state + self.m_act.run_now()[0] * (-t_start / n)
        return state


def _sys_state():
    out = {}
    try:
        out["soc_c"] = int(open("/sys/class/thermal/thermal_zone0/temp").read()) / 1000.0
        out["npu_c"] = int(open("/sys/class/thermal/thermal_zone6/temp").read()) / 1000.0
        out["cpuB_ghz"] = int(open("/sys/devices/system/cpu/cpufreq/policy4/scaling_cur_freq").read()) / 1e6
    except Exception:
        pass
    return out


def main():
    os.makedirs(OUT_SUB, exist_ok=True)
    bench = benchmark.get_benchmark_dict()["libero_10"]()
    import sentencepiece as spm
    sp = spm.SentencePieceProcessor(model_file="/userdata/pi05-deploy/models/paligemma_tokenizer/tokenizer.model")

    print(f"加载策略(动态打包模型, 去噪{DEN_STEPS}步)...", flush=True)
    policy = CardPolicyDyn()
    results = []
    t_start_all = time.time()

    for task_idx in sorted(TASK_SEED):
        task = bench.get_task(task_idx)
        bddl = os.path.join(BDDL_DIR, task.bddl_file)
        tokens = [sp.bos_id()] + sp.encode(task.language) + sp.encode("\n")
        P = 512 + len(tokens)
        print(f"\n== task {task_idx} (P={P}): {task.language}", flush=True)
        policy.set_task(tokens)

        for ep, seed in enumerate(TASK_SEED[task_idx]):
            rng = np.random.default_rng(seed)
            env = OffScreenRenderEnv(bddl_file_name=bddl)
            np.random.seed(seed)
            obs = env.reset()
            frames = []
            act_times = []
            success, steps_used = False, MAX_STEPS
            t0 = time.time()
            prev_chunk = None
            trace = [] if TRACE else None
            for st in range(MAX_STEPS):
                frames.append(obs["agentview_image"])
                if V5 and WARM_N > 0 and prev_chunk is not None:
                    # V5 warm-start: 移位(执行1个动作)+混噪(alpha=0.5)+t_start=0.5 N步
                    shifted = np.concatenate([prev_chunk[1:], prev_chunk[-1:]], 0)
                    x_init = (0.5 * shifted + 0.5 * rng.standard_normal((H, 32))).astype(np.float32)
                    ta = time.time()
                    chunk = policy.act_full(obs, x_init, t_start=0.5, steps=WARM_N)
                elif WARM and prev_chunk is not None:
                    # warm-start: 移位缓存 + 混噪(alpha=0.5) + t_start=0.5 单步(ApxInf官方配方)
                    shifted = np.concatenate([prev_chunk[1:], prev_chunk[-1:]], 0)
                    x_init = (0.5 * shifted + 0.5 * rng.standard_normal((H, 32))).astype(np.float32)
                    ta = time.time()
                    chunk = policy.act_full(obs, x_init, t_start=0.5, steps=1)
                else:
                    x_init = rng.standard_normal((H, 32)).astype(np.float32)
                    ta = time.time()
                    chunk = policy.act_full(obs, x_init)
                prev_chunk = chunk.copy()
                act_times.append(time.time() - ta)
                action = unnormalize(chunk.astype(np.float64))[0]
                if trace is not None:
                    trace.append({"st": st, "warm": bool(V5 and WARM_N > 0 and st > 0),
                                  "act": [round(float(v), 5) for v in action],
                                  "ms": round((act_times[-1]) * 1000, 1)})
                obs, rew, done, info = env.step(action)
                if done:
                    success = bool(info.get("is_success", info.get("success", True)))
                    steps_used = st + 1
                    break
            wall = time.time() - t0
            vid = f"{OUT_SUB}/task{task_idx}_ep{ep}_seed{seed}_{'succ' if success else 'fail'}.mp4"
            try:
                imageio.mimsave(vid, frames, fps=15)
            except Exception as e:
                print(f"  !! 录像写入失败(不影响结果): {e}", flush=True)
                vid = ""
            rec = {"task": task_idx, "P": P, "episode": ep, "seed": seed, "success": success,
                   "steps": steps_used, "wall_s": round(wall, 1),
                   "act_p50_ms": round(float(np.percentile(act_times, 50)) * 1000, 1),
                   "act_p95_ms": round(float(np.percentile(act_times, 95)) * 1000, 1),
                   "video": vid, **_sys_state()}
            results.append(rec)
            print(f"  局{ep}(seed={seed}): {'成功' if success else '失败'} 步数={steps_used} "
                  f"耗时={wall:.0f}s 推理P50={rec['act_p50_ms']:.0f}ms", flush=True)
            env.close()
            if trace is not None:
                json.dump(trace, open(f"{OUT_SUB}/trace_task{task_idx}_seed{seed}.json", "w"))
            # 合并写回(多进程共享同一报告文件: 不覆盖他任务结果)
            rp = f"{OUT_SUB}/eval_dyn_report.json"
            try:
                existing = json.load(open(rp))["results"]
            except Exception:
                existing = []
            merged = {(r["task"], r["seed"]): r for r in existing}
            for r in results:
                merged[(r["task"], r["seed"])] = r
            json.dump({"results": list(merged.values())}, open(rp, "w"), indent=1)

        g = [r for r in results if r["task"] == task_idx]
        succ = sum(r["success"] for r in g)
        print(f"  task {task_idx} 小结: 成功 {succ}/{len(g)}, 平均步数 {np.mean([r['steps'] for r in g]):.0f}, "
              f"推理P50 {np.mean([r['act_p50_ms'] for r in g]):.0f}ms", flush=True)

    print("\n========== 全局汇总 ==========", flush=True)
    total_succ = sum(r["success"] for r in results)
    for task_idx in sorted(TASK_SEED):
        g = [r for r in results if r["task"] == task_idx]
        succ = sum(r["success"] for r in g)
        p50 = np.mean([r["act_p50_ms"] for r in g])
        p95 = max(r["act_p95_ms"] for r in g)
        print(f"task {task_idx} (P{g[0]['P']}): {succ}/{len(g)} 成功, 推理P50={p50:.0f}ms P95={p95:.0f}ms", flush=True)
    print(f"\n总成功率: {total_succ}/{len(results)} = {total_succ/len(results)*100:.0f}%  "
          f"总耗时 {(time.time()-t_start_all)/3600:.1f}h", flush=True)
    rp = f"{OUT_SUB}/eval_dyn_report.json"
    try:
        existing = json.load(open(rp))["results"]
    except Exception:
        existing = []
    merged = {(r["task"], r["seed"]): r for r in existing}
    for r in results:
        merged[(r["task"], r["seed"])] = r
    json.dump({"results": list(merged.values())}, open(rp, "w"), indent=1)
    print("已存:", f"{OUT_SUB}/eval_dyn_report.json", flush=True)


if __name__ == "__main__":
    main()
