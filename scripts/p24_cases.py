#!/usr/bin/env python3
"""P2-4 视觉塔 patches: 三组已存样本验证 (seed7 / validation_t4_f0091 / validation_t8_f0118)。
- 校验 patches_fp16.npy 与 numpy 参考排列逐字节一致
- validation 样本(8bit网格)校验 RGBPacker(patches=True) 与参考排列逐字节一致
- 新模型(vision_patches) 输入 patches_fp16 -> 输出 features 与 reference.npy 比较
- 旧模型(vision_full) 输入 imgs_norm(旧NC1HWC2打包) -> 输出与 reference / 新模型比较
输出: /userdata/pi05-deploy/p2-test/results/p24_cases.json
"""
import ctypes as C
import json, os, sys
import numpy as np

SC = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SC)
from rknn3_ctypes import Rknn3Model, SYNC_TO_DEVICE, SYNC_FROM_DEVICE

CASES_DIR = "/userdata/pi05-deploy/p2-test/P2-4/cases"
sys.path.insert(0, CASES_DIR)
from p2_pack import RGBPacker  # noqa: E402

OLD = ("/userdata/pi05-deploy/vision-full-core8/vision_full.rknn",
       "/userdata/pi05-deploy/vision-full-core8/vision_full.weight")
NEW = ("/userdata/pi05-deploy/p2-test/P2-4/vision_patches.rknn",
       "/userdata/pi05-deploy/p2-test/P2-4/vision_patches.weight")
OUT = "/userdata/pi05-deploy/p2-test/results/p24_cases.json"
CARD0 = b"0000:01:00.0"
CASES = ["seed7", "validation_t4_f0091", "validation_t8_f0118"]


def ref_patches(x):
    return np.ascontiguousarray(
        x.reshape(2, 3, 16, 14, 16, 14).transpose(0, 2, 4, 1, 3, 5).reshape(512, 588),
        dtype=np.float16)


def metrics(got, ref):
    g = got.astype(np.float64).ravel()
    r = ref.astype(np.float64).ravel()
    d = g - r
    rel = float(np.linalg.norm(d) / (np.linalg.norm(r) + 1e-30))
    cos = float((g * r).sum() / ((np.linalg.norm(g) * np.linalg.norm(r)) + 1e-30))
    return {"finite": bool(np.isfinite(got).all()), "max_abs": float(np.abs(d).max()),
            "rel_l2": rel, "cosine": cos, "max_abs_ref": float(np.abs(r).max())}


def run_new(m, patches_fp16):
    b = np.ascontiguousarray(patches_fp16, dtype=np.float16).tobytes()
    mem = m.in_mems[0].contents
    assert len(b) <= mem.size, (len(b), mem.size)
    C.memmove(mem.virt_addr, b, len(b))
    m._maybe_sync(m.in_mems[0], SYNC_TO_DEVICE)
    m.run_raw()
    m._maybe_sync(m.out_mems[0], SYNC_FROM_DEVICE)
    n = m.out_attrs[0].n_elems
    raw = C.string_at(m.out_mems[0].contents.virt_addr, n * 2)
    return np.frombuffer(raw, dtype=np.float16).reshape(512, 2048).copy()


def run_old(m, imgs_norm):
    h = m._pack_input(imgs_norm, m.in_attrs[0])
    mem = m.in_mems[0].contents
    C.memmove(mem.virt_addr, h, len(h))
    m._maybe_sync(m.in_mems[0], SYNC_TO_DEVICE)
    m.run_raw()
    m._maybe_sync(m.out_mems[0], SYNC_FROM_DEVICE)
    n = m.out_attrs[0].n_elems
    raw = C.string_at(m.out_mems[0].contents.virt_addr, n * 2)
    return np.frombuffer(raw, dtype=np.float16).reshape(512, 2048).copy()


def main():
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    m_new = Rknn3Model(*NEW, CARD0)
    m_old = Rknn3Model(*OLD, CARD0)
    packer = RGBPacker(patches=True)
    out = {"cases": {}}
    for name in CASES:
        d = os.path.join(CASES_DIR, name)
        x = np.load(os.path.join(d, "imgs_norm.npy"), allow_pickle=False)
        p16 = np.load(os.path.join(d, "patches_fp16.npy"), allow_pickle=False)
        p32 = np.load(os.path.join(d, "patches.npy"), allow_pickle=False)
        ref = np.load(os.path.join(d, "reference.npy"), allow_pickle=False)
        rp = ref_patches(x)
        row = {"imgs_norm": [list(x.shape), str(x.dtype)],
               "patches_fp16": [list(p16.shape), str(p16.dtype)],
               "patches_fp32": [list(p32.shape), str(p32.dtype)],
               "reference": [list(ref.shape), str(ref.dtype)],
               "patches_fp16_matches_ref_transform": bool(np.array_equal(p16, rp)),
               "patches_fp16_bytes_eq": bool(p16.tobytes() == rp.tobytes())}
        # 8bit 网格检查 + 快速打包
        pix = (x + np.float32(1.0)) * np.float32(127.5)
        rounded = np.rint(pix)
        dev = float(np.abs(pix - rounded).max())
        row["grid_max_dev"] = dev
        row["is_8bit_grid"] = bool(dev <= 1e-4)
        if row["is_8bit_grid"]:
            views = np.ascontiguousarray(rounded.transpose(0, 2, 3, 1), dtype=np.uint8)
            fast = packer.pack(views[0], views[1])
            row["fast_pack_bytes_eq_patches_fp16"] = bool(fast.tobytes() == p16.tobytes())
            row["fast_pack_bytes_eq_ref_transform"] = bool(fast.tobytes() == rp.tobytes())
        else:
            row["fast_pack"] = "skipped: not 8-bit grid (continuous float, use numpy transform)"
        got_new = run_new(m_new, p16)
        got_old = run_old(m_old, x)
        row["new_vs_reference"] = metrics(got_new, ref)
        row["old_vs_reference"] = metrics(got_old, ref)
        row["new_vs_old"] = metrics(got_new, got_old)
        row["new_output_finite"] = bool(np.isfinite(got_new).all())
        out["cases"][name] = row
        print(f"[{name}] p16_match={row['patches_fp16_matches_ref_transform']} 8bit={row['is_8bit_grid']} "
              f"dev={dev:.2e} fast_eq={row.get('fast_pack_bytes_eq_patches_fp16')}", flush=True)
        print(f"   new vs ref: max_abs={row['new_vs_reference']['max_abs']:.4g} rel_l2={row['new_vs_reference']['rel_l2']:.4g} "
              f"cos={row['new_vs_reference']['cosine']:.8f} finite={row['new_vs_reference']['finite']}", flush=True)
        print(f"   old vs ref: max_abs={row['old_vs_reference']['max_abs']:.4g} rel_l2={row['old_vs_reference']['rel_l2']:.4g} "
              f"cos={row['old_vs_reference']['cosine']:.8f}", flush=True)
        print(f"   new vs old: max_abs={row['new_vs_old']['max_abs']:.4g} rel_l2={row['new_vs_old']['rel_l2']:.4g} "
              f"cos={row['new_vs_old']['cosine']:.8f}", flush=True)
    m_new.close(); m_old.close()
    json.dump(out, open(OUT, "w"), indent=1, ensure_ascii=False)
    print("已存", OUT, flush=True)


if __name__ == "__main__":
    main()
