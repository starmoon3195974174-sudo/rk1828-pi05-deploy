#!/usr/bin/env python3
"""P2-4 视觉塔 patches 候选: 运行时接口/属性核查(旧 imgs_norm NC1HWC2 vs 新 patches [512,588])。
只加载模型查询属性, 不做推理。输出 /userdata/pi05-deploy/p2-test/results/p24_attrs.json
"""
import json, os, sys

SC = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SC)
from rknn3_ctypes import Rknn3Model

OLD = ("/userdata/pi05-deploy/vision-full-core8/vision_full.rknn",
       "/userdata/pi05-deploy/vision-full-core8/vision_full.weight")
NEW = ("/userdata/pi05-deploy/p2-test/P2-4/vision_patches.rknn",
       "/userdata/pi05-deploy/p2-test/P2-4/vision_patches.weight")
MANIFEST = "/userdata/pi05-deploy/p2-test/P2-4/manifest.json"
OUT = "/userdata/pi05-deploy/p2-test/results/p24_attrs.json"
CARD0 = b"0000:01:00.0"
DT = {0: "FLOAT32", 1: "FLOAT16", 2: "INT8", 3: "UINT8"}
LAYOUT = {0: "UNDEFINED", 1: "NCHW", 2: "NHWC", 3: "NC1HWC2"}


def dump(a):
    return {"name": a.name.split(b"\0")[0].decode(), "n_dims": int(a.n_dims),
            "shape": [int(a.shape[k]) for k in range(a.n_dims)],
            "aligned_size": int(a.aligned_size), "n_elems": int(a.n_elems),
            "dtype": DT.get(a.dtype, str(a.dtype)), "layout": LAYOUT.get(a.layout, str(a.layout)),
            "layout_id": int(a.layout), "stride": [int(a.stride[k]) for k in range(a.n_stride)],
            "core_id": int(a.core_id)}


def query_all(rknn, weight):
    m = Rknn3Model(rknn, weight, CARD0)
    out = {"core_mask": hex(int(m.core_mask)), "n_in": int(m.n_in), "n_out": int(m.n_out),
           "input_names": m.input_names, "output_names": m.output_names,
           "dynamic_shape_ids": [(int(i), sh) for i, sh, _ in m.query_dynamic_shapes()],
           "inputs": [dump(a) for a in m.in_attrs], "outputs": [dump(a) for a in m.out_attrs]}
    m.close()
    return out


def main():
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    old = query_all(*OLD)
    new = query_all(*NEW)
    man = json.load(open(MANIFEST))
    cm = man["compiled_io"][0]
    checks = []
    for a, c in zip(new["inputs"], cm["inputs"]):
        checks.append({"io": "input", "name": a["name"], "attr": a, "manifest": c,
                       "shape_eq": a["shape"] == c["shape"],
                       "dtype_eq": a["dtype"] == "FLOAT16" and c["type"] == "float16",
                       "layout_eq": a["layout"] == "UNDEFINED" and c["layout"] == "undefined",
                       "stride_eq": a["stride"] == c["stride"],
                       "plan_size_eq": a["aligned_size"] == c["plan_size"],
                       "core_id_eq": a["core_id"] == c["plan_core_id"]})
    for a, c in zip(new["outputs"], cm["outputs"]):
        checks.append({"io": "output", "name": a["name"], "attr": a, "manifest": c,
                       "shape_eq": a["shape"] == c["shape"],
                       "dtype_eq": a["dtype"] == "FLOAT16" and c["type"] == "float16",
                       "layout_eq": a["layout"] == "UNDEFINED" and c["layout"] == "undefined",
                       "stride_eq": a["stride"] == c["stride"],
                       "plan_size_eq": a["aligned_size"] == c["plan_size"],
                       "core_id_eq": a["core_id"] == c["plan_core_id"]})
    res = {"old": old, "new": new, "manifest_checks": checks,
           "old_in_bytes": old["inputs"][0]["aligned_size"], "new_in_bytes": new["inputs"][0]["aligned_size"],
           "input_shrink_pct": round((1 - new["inputs"][0]["aligned_size"] / old["inputs"][0]["aligned_size"]) * 100, 2),
           "old_out_eq_new_out": old["outputs"] == new["outputs"]}
    print("old:", old["input_names"], old["inputs"], old["outputs"], "core_mask", old["core_mask"], flush=True)
    print("new:", new["input_names"], new["inputs"], new["outputs"], "core_mask", new["core_mask"], flush=True)
    for ch in checks:
        ok = all(v for k, v in ch.items() if k.endswith("_eq"))
        print(f"manifest {ch['io']} {ch['name']}: ok={ok} shape={ch['shape_eq']} dtype={ch['dtype_eq']} "
              f"layout={ch['layout_eq']} stride={ch['stride_eq']} plan={ch['plan_size_eq']} core={ch['core_id_eq']}", flush=True)
    print(f"input buffer {old['inputs'][0]['aligned_size']} -> {new['inputs'][0]['aligned_size']} "
          f"(-{res['input_shrink_pct']}%)", flush=True)
    json.dump(res, open(OUT, "w"), indent=1, ensure_ascii=False)
    print("已存", OUT, flush=True)


if __name__ == "__main__":
    main()
