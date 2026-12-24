#!/usr/bin/env python3
"""RKNN3 常驻 FFI 封装(ctypes 直调 librknn3_api.so, 无 C 编译依赖)。

依据: rknn3-api/include/rknn3_api.h (v1.2.0) + rknn3_model_test_demo 源码模式:
  init(extend.device_id) -> load_model_from_path -> model_init(config.run_core_mask)
  -> query(IN_OUT_NUM/INPUT_ATTR/OUTPUT_ATTR) -> create_mem(cacheable)
  -> [输入: host f32 -> fp16 -> memcpy -> mem_sync(TO_DEVICE)] -> run
  -> [输出: mem_sync(FROM_DEVICE) -> fp16 -> f32]
主机侧均为逻辑形状 row-major; dtype 转换在 host 完成(工具同款行为)。

自检: python rknn3_ctypes.py (需模型路径参数, 见 main)
"""
import ctypes as C
import sys
import numpy as np

LIB = "/usr/lib/librknn3_api.so"

# ---- 常量(头文件原文) ----
RKNN3_SUCCESS = 0
MAX_DIMS = 16
MAX_STRIDE_DIMS = 17
MAX_NAME_LEN = 256
MAX_DEVS = 64
MAX_DEV_LEN = 64
MAX_NPU_NODE_NUM = 128
FLAG_MEMORY_CACHEABLE = 1
FLAG_MEMORY_NON_CACHEABLE = 2  # 头文件: 1 << 1
SYNC_TO_DEVICE = 0x1
SYNC_FROM_DEVICE = 0x2
TENSOR_FLOAT32 = 0
TENSOR_FLOAT16 = 1
QUERY_IN_OUT_NUM = 0
QUERY_INPUT_ATTR = 1
QUERY_OUTPUT_ATTR = 2
QUERY_CORE_NUMBER = 13
QUERY_DYNAMIC_SHAPE_CONFIG = 15
QUERY_DYNAMIC_SHAPE_INFO = 16


# ---- 结构体(字段顺序严格按头文件) ----
class rknn3_node_mem_info(C.Structure):
    _fields_ = [("total", C.c_uint64), ("free", C.c_uint64)]


class rknn3_dev_mem_info(C.Structure):
    _fields_ = [("node_num", C.c_uint32),
                ("sys_total", C.c_uint64), ("sys_free", C.c_uint64),
                ("node_mem_info", rknn3_node_mem_info * MAX_NPU_NODE_NUM)]


class rknn3_device(C.Structure):
    _fields_ = [("id", C.c_char * MAX_DEV_LEN), ("type", C.c_char * MAX_DEV_LEN),
                ("mem_info", rknn3_dev_mem_info)]


class rknn3_devices(C.Structure):
    _fields_ = [("n_devices", C.c_uint32), ("devices", rknn3_device * MAX_DEVS)]


class rknn3_init_extend(C.Structure):
    _fields_ = [("device_id", C.c_char_p), ("reserved", C.c_uint8 * 128)]


class rknn3_config(C.Structure):
    _fields_ = [("priority", C.c_int32), ("run_timeout", C.c_uint32),
                ("run_core_mask", C.c_uint32),
                ("user_mem_weight", C.c_uint8), ("user_mem_internal", C.c_uint8),
                ("user_sram", C.c_uint8), ("reserved", C.c_uint8 * 128)]


class rknn3_quant_info(C.Structure):
    _fields_ = [("scale", C.c_float), ("zero_point", C.c_int32)]


class rknn3_tensor_attr(C.Structure):
    _fields_ = [("index", C.c_uint32), ("name", C.c_char * MAX_NAME_LEN),
                ("n_dims", C.c_uint32), ("shape", C.c_uint32 * MAX_DIMS),
                ("aligned_size", C.c_uint64),
                ("n_stride", C.c_uint32), ("stride", C.c_uint64 * MAX_STRIDE_DIMS),
                ("n_elems", C.c_uint32),
                ("dtype", C.c_int32), ("layout", C.c_int32), ("qnt_type", C.c_int32),
                ("qnt_info", rknn3_quant_info),
                ("n_orig_dims", C.c_uint32), ("orig_shape", C.c_uint32 * MAX_DIMS),
                ("orig_layout", C.c_int32), ("core_id", C.c_int32)]


class rknn3_tensor_mem(C.Structure):
    _fields_ = [("virt_addr", C.c_void_p), ("phys_addr", C.c_uint64),
                ("fd", C.c_int32), ("buffer_id", C.c_uint64),
                ("offset", C.c_uint64), ("size", C.c_uint64), ("flags", C.c_uint64),
                ("core_id", C.c_int32), ("priv_data", C.c_void_p),
                ("mem_type", C.c_int32)]


class rknn3_tensor(C.Structure):
    _fields_ = [("mem", C.POINTER(rknn3_tensor_mem)), ("attr", C.POINTER(rknn3_tensor_attr))]


class rknn3_input_output_num(C.Structure):
    _fields_ = [("n_input", C.c_uint32), ("n_output", C.c_uint32)]


class rknn3_shape_config(C.Structure):
    _fields_ = [("n_shapes", C.c_uint32), ("current_shape_id", C.c_int32)]


class rknn3_shape_info(C.Structure):
    _fields_ = [("shape_id", C.c_int32), ("n_inputs", C.c_uint32),
                ("input_attrs", C.POINTER(rknn3_tensor_attr)),
                ("n_outputs", C.c_uint32),
                ("output_attrs", C.POINTER(rknn3_tensor_attr)),
                ("is_default", C.c_uint8), ("reserved", C.c_uint8 * 31)]


class Rknn3Error(RuntimeError):
    pass


def _bind(lib):
    """显式声明全部函数签名(关键: create_mem 返回 64 位指针, 默认 c_int 会截断导致段错误)。"""
    lib.rknn3_init.restype = C.c_int
    lib.rknn3_init.argtypes = [C.POINTER(C.c_void_p), C.POINTER(rknn3_init_extend)]
    lib.rknn3_load_model_from_path.restype = C.c_int
    lib.rknn3_load_model_from_path.argtypes = [C.c_void_p, C.c_char_p, C.c_char_p]
    lib.rknn3_model_init.restype = C.c_int
    lib.rknn3_model_init.argtypes = [C.c_void_p, C.POINTER(rknn3_config)]
    lib.rknn3_query.restype = C.c_int
    lib.rknn3_query.argtypes = [C.c_void_p, C.c_int32, C.c_void_p, C.c_uint64]
    lib.rknn3_create_mem.restype = C.c_void_p
    lib.rknn3_create_mem.argtypes = [C.c_void_p, C.c_uint64, C.c_int32, C.c_int32]
    lib.rknn3_destroy_mem.restype = C.c_int
    lib.rknn3_destroy_mem.argtypes = [C.c_void_p, C.c_void_p]
    lib.rknn3_mem_sync.restype = C.c_int
    lib.rknn3_mem_sync.argtypes = [C.c_void_p, C.c_void_p, C.c_int32]
    lib.rknn3_run.restype = C.c_int
    lib.rknn3_run.argtypes = [C.c_void_p, C.POINTER(rknn3_tensor), C.c_uint32,
                              C.POINTER(rknn3_tensor), C.c_uint32]
    lib.rknn3_set_shape.restype = C.c_int
    lib.rknn3_set_shape.argtypes = [C.c_void_p, C.c_int32]
    lib.rknn3_destroy.restype = C.c_int
    lib.rknn3_destroy.argtypes = [C.c_void_p]
    lib.rknn3_find_devices.restype = C.c_int
    lib.rknn3_find_devices.argtypes = [C.POINTER(rknn3_devices)]
    return lib


class Rknn3Model:
    """一个常驻的 RKNN3 模型(init 一次, 反复 run)。

    non_cacheable=True 时输入输出内存用 NON_CACHEABLE 分配, 跳过 mem_sync
    (sync 是纯 RPC 开销, 实测 94% 的传输耗时来自它; 数据量小时非缓存直读更快)。
    """

    def __init__(self, model_path, weight_path, device_id=b"0000:01:00.0", core_mask=None,
                 non_cacheable=False):
        self.lib = _bind(C.CDLL(LIB))
        self.non_cacheable = non_cacheable
        self._mem_flags = FLAG_MEMORY_NON_CACHEABLE if non_cacheable else FLAG_MEMORY_CACHEABLE
        # 先初始化可清理状态: 任何后续步骤失败, close() 都能安全走完
        self.ctx = None
        self.in_mems = []
        self.out_mems = []
        self.ctx = C.c_void_p()
        ext = rknn3_init_extend(device_id=device_id)
        ret = self.lib.rknn3_init(C.byref(self.ctx), C.byref(ext))
        if ret != RKNN3_SUCCESS:
            self.ctx = None
            raise Rknn3Error(f"rknn3_init 失败 ret={ret}")
        try:
            ret = self.lib.rknn3_load_model_from_path(self.ctx, model_path.encode(), weight_path.encode())
            if ret != RKNN3_SUCCESS:
                raise Rknn3Error(f"load_model_from_path 失败 ret={ret}")
            if core_mask is None:
                # 掩码必须匹配模型核数: 加载后查询核心数再生成(0x1/0x3/.../0xff)
                n = C.c_uint32(0)
                ret = self.lib.rknn3_query(self.ctx, QUERY_CORE_NUMBER, C.byref(n), C.sizeof(n))
                if ret == RKNN3_SUCCESS and n.value > 0:
                    core_mask = (1 << n.value) - 1
                else:
                    core_mask = 0xFF  # 查询失败时的回退(core8 模型)
            cfg = rknn3_config(run_core_mask=core_mask)
            ret = self.lib.rknn3_model_init(self.ctx, C.byref(cfg))
            if ret != RKNN3_SUCCESS:
                raise Rknn3Error(f"model_init 失败 ret={ret} (core_mask={core_mask:#x})")
            self.core_mask = core_mask
            self._sync = self._maybe_sync  # 非缓存内存跳过 sync

            io = rknn3_input_output_num()
            self._q(QUERY_IN_OUT_NUM, C.byref(io), C.sizeof(io))
            self.n_in, self.n_out = io.n_input, io.n_output
            self._rebuild_io()
        except Exception:
            # 任何一步失败: 安全释放已建资源(ctx/mems), 不在卡上留孤儿 context
            self.close()
            raise

    def _rebuild_io(self):
        """按当前(激活)形状查询属性并重建内存与张量数组。__init__ 和 set_shape 共用。"""
        self.in_attrs = self._query_attrs(QUERY_INPUT_ATTR, self.n_in)
        self.out_attrs = self._query_attrs(QUERY_OUTPUT_ATTR, self.n_out)
        self.in_mems = [self._alloc(a) for a in self.in_attrs]
        self.out_mems = [self._alloc(a) for a in self.out_attrs]
        self._in_tensors = (rknn3_tensor * self.n_in)()
        self._out_tensors = (rknn3_tensor * self.n_out)()
        self._in_attr_keep = []
        self._out_attr_keep = []
        for i in range(self.n_in):
            a = rknn3_tensor_attr()
            C.memmove(C.byref(a), C.byref(self.in_attrs[i]), C.sizeof(a))
            self._in_attr_keep.append(a)
            self._in_tensors[i].mem = self.in_mems[i]
            self._in_tensors[i].attr = C.pointer(self._in_attr_keep[i])
        for i in range(self.n_out):
            a = rknn3_tensor_attr()
            C.memmove(C.byref(a), C.byref(self.out_attrs[i]), C.sizeof(a))
            self._out_attr_keep.append(a)
            self._out_tensors[i].mem = self.out_mems[i]
            self._out_tensors[i].attr = C.pointer(self._out_attr_keep[i])

    def query_dynamic_shapes(self):
        """返回 [(shape_id, [各输入形状], is_default)]; 非动态模型返回 []。"""
        cfg = rknn3_shape_config()
        ret = self.lib.rknn3_query(self.ctx, QUERY_DYNAMIC_SHAPE_CONFIG, C.byref(cfg), C.sizeof(cfg))
        if ret != RKNN3_SUCCESS or cfg.n_shapes == 0:
            return []
        keep, infos = [], []
        for i in range(cfg.n_shapes):
            si = rknn3_shape_info()
            si.shape_id = i
            ia = (rknn3_tensor_attr * self.n_in)()
            oa = (rknn3_tensor_attr * self.n_out)()
            si.n_inputs, si.n_outputs = self.n_in, self.n_out
            si.input_attrs, si.output_attrs = ia, oa
            keep.append((si, ia, oa))
            infos.append(si)
        arr = (rknn3_shape_info * cfg.n_shapes)(*infos)
        self._q(QUERY_DYNAMIC_SHAPE_INFO, arr, C.sizeof(arr))
        out = []
        for si in arr:
            shapes = [[int(si.input_attrs[j].shape[k]) for k in range(si.input_attrs[j].n_dims)]
                      for j in range(si.n_inputs)]
            out.append((si.shape_id, shapes, bool(si.is_default)))
        return out

    def set_shape(self, shape_id):
        """切换动态形状: rknn3_set_shape + 销毁旧内存 + 按新形状重建。切换后输入需全部重喂。"""
        ret = self.lib.rknn3_set_shape(self.ctx, shape_id)
        if ret != RKNN3_SUCCESS:
            raise Rknn3Error(f"rknn3_set_shape({shape_id}) 失败 ret={ret}")
        for m in self.in_mems + self.out_mems:
            self.lib.rknn3_destroy_mem(self.ctx, m)
        self._rebuild_io()
        return self.current_shapes()

    def current_shapes(self):
        return [[int(a.shape[k]) for k in range(a.n_dims)] for a in self.in_attrs]

    def _q(self, cmd, ptr, size):
        ret = self.lib.rknn3_query(self.ctx, cmd, ptr, size)
        if ret != RKNN3_SUCCESS:
            raise Rknn3Error(f"rknn3_query(cmd={cmd}) 失败 ret={ret}")

    def _query_attrs(self, cmd, n):
        out = []
        for i in range(n):
            a = rknn3_tensor_attr()
            a.index = i
            self._q(cmd, C.byref(a), C.sizeof(a))
            out.append(a)
        return out

    def _alloc(self, attr):
        mem = self.lib.rknn3_create_mem(self.ctx, C.c_uint64(attr.aligned_size),
                                        C.c_int32(attr.core_id if attr.core_id >= 0 else 0),
                                        C.c_int32(self._mem_flags))
        if not mem:
            raise Rknn3Error("rknn3_create_mem 失败")
        return C.cast(mem, C.POINTER(rknn3_tensor_mem))

    def _maybe_sync(self, mem, direction):
        """non_cacheable 内存无需 sync; cacheable 才走 mem_sync。"""
        self.sync_count = getattr(self, "sync_count", 0) + (0 if self.non_cacheable else 1)
        if self.non_cacheable:
            return
        ret = self.lib.rknn3_mem_sync(self.ctx, mem, direction)
        if ret != RKNN3_SUCCESS:
            raise Rknn3Error(f"mem_sync 失败 ret={ret}")

    @property
    def input_names(self):
        return [a.name.split(b"\0")[0].decode() for a in self.in_attrs]

    @property
    def output_names(self):
        return [a.name.split(b"\0")[0].decode() for a in self.out_attrs]

    def _pack_input(self, arr, attr):
        """host f32/fp16 逻辑形状 -> 设备 fp16 字节串。
        layout==NC1HWC2 时按 demo 算法打包(NCHW -> [N,C1,H,W,C2] 含通道补零);
        其余(UNDEFINED/NCHW/NHWC)直接 row-major fp16。"""
        a = np.ascontiguousarray(arr, dtype=np.float16) if getattr(arr, "dtype", None) == np.float16 \
            else np.ascontiguousarray(arr, dtype=np.float32)
        if attr.layout == 3:  # RKNN3_TENSOR_NC1HWC2: 设备形状含通道补零, 逻辑元素数不能用
            n_c, c1, h_, w_, sub_c = (int(attr.shape[j]) for j in range(5))
            if a.ndim != 4 or a.shape[0] != n_c or a.shape[2] != h_ or a.shape[3] != w_:
                raise Rknn3Error(f"NC1HWC2 输入形状不符: {a.shape} vs 设备期望 N{n_c} H{h_} W{w_}")
            align_stride = int(attr.stride[2]) // sub_c
            align_hw = int(attr.stride[1]) // sub_c
            N, Ch, H, W = a.shape
            # 逐通道逐行打包(实测 5ms, 比向量化版快——向量化的大数组补零+转置反而更贵, 见 test_pack_equiv.py)
            buf = np.zeros((n_c, c1, align_hw, sub_c), dtype=np.float16)
            x = a.astype(np.float16)
            for c in range(Ch):
                plane, off = c // sub_c, c % sub_c
                for hh in range(H):
                    buf[:, plane, hh * align_stride: hh * align_stride + W, off] = x[:, c, hh, :]
            return buf.tobytes()
        # 逻辑元素数校验: 优先用原始形状(未补零)
        logical = int(np.prod(list(attr.orig_shape[: attr.n_orig_dims]))) if attr.n_orig_dims > 0 else attr.n_elems
        shape_prod = int(np.prod([int(attr.shape[k]) for k in range(attr.n_dims)])) if attr.n_dims > 0 else 0
        if logical != shape_prod and shape_prod > 0:
            # 属性异常(驱动查询返回垃圾): 保存原始数据, 立即停止——不用可疑属性做任何内存操作
            raw = C.string_at(C.byref(attr), C.sizeof(attr))
            dump = f"/userdata/pi05-deploy/logs/attr_anomaly_{attr.name.split(bytes([0]))[0].decode()}_{int(time.time())}.bin"
            import time
            with open(dump, "wb") as f:
                f.write(raw)
            raise Rknn3Error(f"属性异常: {attr.name.split(bytes([0]))[0].decode()} n_elems={attr.n_elems} "
                             f"n_orig_dims={attr.n_orig_dims} shape积={shape_prod}; 原始字节已存 {dump}; 停止本档")
        if a.size != logical:
            raise Rknn3Error(f"输入元素数不符: {a.size} != {logical} (attr: {attr.name.split(bytes([0]))[0].decode()})")
        return a.astype(np.float16).tobytes()

    def set_input(self, i, arr):
        """更新单路输入(打包+写设备内存+同步)。不变更的输入保持设备侧原值。"""
        h = self._pack_input(arr, self.in_attrs[i])
        if len(h) > self.in_mems[i].contents.size:
            raise Rknn3Error(f"输入 {i} 超对齐大小")
        C.memmove(self.in_mems[i].contents.virt_addr, h, len(h))
        self._maybe_sync(self.in_mems[i], SYNC_TO_DEVICE)

    def run_now(self):
        """用当前输入缓冲执行一次推理并读回输出。"""
        ret = self.lib.rknn3_run(self.ctx, self._in_tensors, self.n_in, self._out_tensors, self.n_out)
        if ret != RKNN3_SUCCESS:
            raise Rknn3Error(f"rknn3_run 失败 ret={ret}")
        return self._read_outputs()

    def _read_outputs(self):
        outs = []
        for i in range(self.n_out):
            self._maybe_sync(self.out_mems[i], SYNC_FROM_DEVICE)
            n = self.out_attrs[i].n_elems
            raw = C.string_at(self.out_mems[i].contents.virt_addr, n * 2)
            arr = np.frombuffer(raw, dtype=np.float16).astype(np.float32)
            shape = list(self.out_attrs[i].shape[: self.out_attrs[i].n_dims])
            outs.append(arr.reshape(shape))
        return outs

    def run(self, inputs):
        """inputs: list[np.ndarray](f32, 逻辑形状), 返回 list[np.ndarray](f32)。"""
        assert len(inputs) == self.n_in, (len(inputs), self.n_in)
        for i, arr in enumerate(inputs):
            self.set_input(i, arr)
        return self.run_now()

    # ── 零拷贝/裸字节通道(debug 读回仍走 run/run_now) ──

    def set_input_bytes(self, i, data: bytes, offset=0, sync=True):
        """写裸字节(已是设备 dtype/布局)到输入缓冲, 不做 dtype 转换。"""
        mem = self.in_mems[i].contents
        if offset + len(data) > mem.size:
            raise Rknn3Error(f"输入 {i} 写入越界: {offset}+{len(data)} > {mem.size}")
        C.memmove(mem.virt_addr + offset, data, len(data))
        if sync:
            self._maybe_sync(self.in_mems[i], SYNC_TO_DEVICE)

    def get_output_fp16(self, i, sync=True):
        """读回输出为 fp16 numpy 数组(不转 f32, 供跨模型直传+打包布局)。"""
        raw = self.get_output_bytes(i, sync=sync)
        shape = list(self.out_attrs[i].shape[: self.out_attrs[i].n_dims])
        return np.frombuffer(raw, dtype=np.float16).reshape(shape)

    def get_output_bytes(self, i, sync=True):
        """读回输出缓冲的裸 fp16 字节(不转 f32)。"""
        if sync:
            self._maybe_sync(self.out_mems[i], SYNC_FROM_DEVICE)
        n = self.out_attrs[i].n_elems
        return C.string_at(self.out_mems[i].contents.virt_addr, n * 2)

    def run_raw(self):
        """只执行推理, 不读回输出(输出供下一模型直传时用)。"""
        ret = self.lib.rknn3_run(self.ctx, self._in_tensors, self.n_in, self._out_tensors, self.n_out)
        if ret != RKNN3_SUCCESS:
            raise Rknn3Error(f"rknn3_run 失败 ret={ret}")

    def handoff(self, out_i, next_model, in_i, dst_offset=0, nbytes=None):
        """本模型输出 -> 下一模型输入: 主机映射裸字节直拷(同 dtype 同布局), 不做转换。
        返回拷贝字节数。同步语义: 先 FROM_DEVICE 读本输出, 拷, 再 TO_DEVICE 写下一输入。"""
        src = self.out_mems[out_i].contents
        dst = next_model.in_mems[in_i].contents
        n = nbytes or self.out_attrs[out_i].n_elems * 2
        if dst_offset + n > dst.size:
            raise Rknn3Error("handoff 越界")
        self._maybe_sync(self.out_mems[out_i], SYNC_FROM_DEVICE)
        C.memmove(dst.virt_addr + dst_offset, src.virt_addr, n)
        next_model._maybe_sync(next_model.in_mems[in_i], SYNC_TO_DEVICE)
        return n

    def close(self):
        """幂等安全释放: 部分初始化(如 model_init 失败)也能走完; 返回码不静默。
        注意所有权: 只销毁 self.in_mems/out_mems(本对象 create_mem 所得);
        别名缓冲(实验中外建共享 mem)不归这里管, 由创建方在销毁其 ctx 前自行 destroy。"""
        ctx = getattr(self, "ctx", None)
        if not ctx:
            return
        if not getattr(ctx, "value", None):
            self.ctx = None
            return
        ok = True
        for m in getattr(self, "in_mems", []) + getattr(self, "out_mems", []):
            ret = self.lib.rknn3_destroy_mem(ctx, C.cast(m, C.c_void_p))
            if ret != RKNN3_SUCCESS:
                ok = False
                print(f"[rknn3_ctypes] 警告: destroy_mem ret={ret}", file=sys.stderr)
        ret = self.lib.rknn3_destroy(ctx)
        if ret != RKNN3_SUCCESS:
            ok = False
            print(f"[rknn3_ctypes] 警告: destroy ret={ret}", file=sys.stderr)
        self.ctx = None
        self.in_mems = []
        self.out_mems = []
        if not ok:
            print("[rknn3_ctypes] close 有非零返回码(见上)", file=sys.stderr)

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


def find_devices():
    lib = _bind(C.CDLL(LIB))
    devs = rknn3_devices()
    ret = lib.rknn3_find_devices(C.byref(devs))
    if ret != 0:
        return []
    return [devs.devices[i].id.split(b"\0")[0].decode() for i in range(devs.n_devices)]


if __name__ == "__main__":
    import sys, time
    print("设备:", find_devices())
    mp, wp, inp = sys.argv[1], sys.argv[2], sys.argv[3]
    m = Rknn3Model(mp, wp)
    print("输入:", m.input_names, "输出:", m.output_names[:3], f"(共{len(m.output_names)}个)")
    x = np.load(inp)
    t0 = time.time()
    outs = m.run([x])
    print(f"run 耗时 {(time.time()-t0)*1000:.1f}ms, 输出[0] shape={outs[0].shape} absmax={np.abs(outs[0]).max():.4f}")
    m.close()
