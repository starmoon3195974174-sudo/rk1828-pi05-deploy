#!/usr/bin/env python3
"""ONNX -> RKNN3 转换(在 WSL2 Ubuntu x86_64 上运行, 板端不装 Toolkit)。

API 已按厂商文档核对(03_RKNN3_Toolkit_Python_API_参考_V1.2.0.pdf):
  from rknn.api import RKNN
  config(target_platform='rk182x', float_dtype=...)  # float16(默认)/bfloat16
  load_onnx(model=...) -> build(do_quantization=False) -> export_rknn(...)
  非量化模型 do_quantization=False 且不需要 dataset。
  (exMatMul 仅支持 int8/fp16 → 本项目浮点转换选 float16)

用法:
  python convert_onnx_to_rknn.py --onnx vision_block0.onnx --out out/ [--dtype float16]
可选精度预验(模拟器, 文档 10.2 节): --sim-eval io_block0.npz:hidden_in
"""
import argparse, json, os, sys, time


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--dtype", default="float16", choices=["float16", "bfloat16"])
    ap.add_argument("--core-num", type=int, default=8,
                    help="NPU 核心数(文档: load_onnx 默认只用1核, 单核内存~639MB; Transformer 类建议 8)")
    ap.add_argument("--sim-eval", help="转换后用 PyTorch 模拟器对拍: io npz 路径,如 io_block0.npz")
    ap.add_argument("--sim-key", default="hidden_in")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    name = os.path.splitext(os.path.basename(args.onnx))[0]
    rknn_path = os.path.join(args.out, f"{name}.rknn")

    from rknn.api import RKNN  # 模块名按 v1.2.0 文档

    rknn = RKNN(verbose=True)
    t0 = time.time()
    ret = rknn.config(target_platform="rk182x", float_dtype=args.dtype,
                      core_num=args.core_num)
    assert ret == 0, f"config 失败: {ret}"
    ret = rknn.load_onnx(model=args.onnx)
    assert ret == 0, f"load_onnx 失败: {ret}"
    ret = rknn.build(do_quantization=False)
    assert ret == 0, f"build 失败: {ret}"
    ret = rknn.export_rknn(rknn_path)
    assert ret == 0, f"export_rknn 失败: {ret}"
    dt = time.time() - t0

    rec = {"onnx": os.path.abspath(args.onnx), "rknn": rknn_path,
           "dtype": args.dtype, "target_platform": "rk182x",
           "core_num": args.core_num,
           "do_quantization": False, "convert_seconds": round(dt, 1),
           "runtime_on_board": "librknn3_api 1.2.0 (b4806e01@2026-10-29)"}
    print(json.dumps(rec, indent=2, ensure_ascii=False))

    # 产物清单(图/权重可能分离)
    for f in sorted(os.listdir(args.out)):
        if f.startswith(name):
            print("  产物:", f, f"{os.path.getsize(os.path.join(args.out, f))/1e6:.1f}MB")

    if args.sim_eval:
        import numpy as np
        io = np.load(args.sim_eval)
        inp = io[args.sim_key] if hasattr(io, "keys") else io
        ret = rknn.init_runtime(target="simulator")
        assert ret == 0, f"init_runtime(simulator) 失败: {ret}"
        out = rknn.inference(inputs=[inp])[0]
        rknn.release()
        ref = io["ref_out"].astype("float64")
        got = np.asarray(out, dtype="float64").reshape(ref.shape)
        d = abs(got - ref)
        import numpy.linalg as la
        m = {"max_abs": float(d.max()),
             "rel_l2": float(la.norm(got - ref) / la.norm(ref)),
             "cosine": float((got * ref).sum() / (la.norm(got) * la.norm(ref)))}
        print("模拟器对拍:", json.dumps(m))
        json.dump({"convert": rec, "sim_eval": m},
                  open(os.path.join(args.out, f"{name}.report.json"), "w"),
                  indent=2, ensure_ascii=False)
    else:
        rknn.release()


if __name__ == "__main__":
    main()
