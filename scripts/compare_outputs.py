#!/usr/bin/env python3
"""三向误差比较: PyTorch参考 / ONNX(Runtime) / RK1828(.rknn 输出)。

运行机器: 任一装了 numpy 的机器(开发机或板端; 板端用 ONNX 结果文件 + rknn 输出文件)。

用法:
  python compare_outputs.py --ref io_block0.npz:ref_out --got rknn_out.npy \
      --label rk1828-fp16 --report report_block0.json
  # --got 支持 .npy / .npz:键名 / .bin(需 --shape "256,1152")

指标: max_abs, mean_abs, rel_l2 = ||a-b||/||b||, cosine。
通过门槛(建议值, 可在计划文档调整):
  torch vs onnxruntime(fp32): max_abs < 1e-4
  torch vs rk1828(fp16):      rel_l2 < 2e-2, cosine > 0.999  (初值, 实测后校准)
"""
import argparse, json, time
import numpy as np


def load(spec, shape=None):
    if spec.endswith(".npy"):
        return np.load(spec)
    if ".npz:" in spec:
        path, key = spec.rsplit(":", 1)
        return np.load(path)[key]
    if spec.endswith(".bin"):
        if not shape:
            raise SystemExit(".bin 需要 --shape 'R,C'")
        return np.fromfile(spec, dtype=np.float32).reshape(tuple(int(x) for x in shape.split(",")))
    raise SystemExit(f"不支持的输入: {spec}")


def metrics(a, b):
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    assert a.shape == b.shape, f"形状不一致: {a.shape} vs {b.shape}"
    d = np.abs(a - b)
    return {
        "max_abs": float(d.max()),
        "mean_abs": float(d.mean()),
        "rel_l2": float(np.linalg.norm(a - b) / (np.linalg.norm(b) + 1e-30)),
        "cosine": float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30)),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True, help="参考: io_blockN.npz:ref_out")
    ap.add_argument("--got", required=True, help="被测输出 .npy/.npz:key/.bin")
    ap.add_argument("--shape", help=".bin 的形状, 如 256,1152")
    ap.add_argument("--label", required=True, help="被测对象标签, 如 onnx-fp32 / rk1828-fp16")
    ap.add_argument("--report", help="追加写入的 JSON 报告路径")
    args = ap.parse_args()

    ref, got = load(args.ref), load(args.got, args.shape)
    m = metrics(got, ref)
    rec = {"label": args.label, "ref": args.ref, "got": args.got,
           "time": time.strftime("%Y-%m-%d %H:%M:%S"), **m}
    print(json.dumps(rec, indent=2, ensure_ascii=False))
    if args.report:
        try:
            data = json.load(open(args.report))
        except Exception:
            data = []
        data.append(rec)
        json.dump(data, open(args.report, "w"), indent=2, ensure_ascii=False)
        print("已追加到", args.report)


if __name__ == "__main__":
    main()
