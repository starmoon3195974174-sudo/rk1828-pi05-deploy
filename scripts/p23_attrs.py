#!/usr/bin/env python3
"""P2-3 前缀A less_subgraph 候选: 运行时接口/属性核查(旧 less_mem vs 新 less_subgraph)。
只加载模型查询属性, 不做推理。输出 /userdata/pi05-deploy/p2-test/results/p23_attrs.json
"""
import json, os, sys

SC = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SC)
from rknn3_ctypes import Rknn3Model

OLD = ("/userdata/pi05-deploy/converted_dyn_fused/prefix_chunk_a_dyn_fused.rknn",
       "/userdata/pi05-deploy/converted_dyn_fused/prefix_chunk_a_dyn_fused.weight")
NEW = ("/userdata/pi05-deploy/p2-test/P2-3/prefix_chunk_a_dyn_fused.rknn",
       "/userdata/pi05-deploy/p2-test/P2-3/prefix_chunk_a_dyn_fused.weight")
MANIFEST = "/userdata/pi05-deploy/p2-test/P2-3/manifest.json"
OUT = "/userdata/pi05-deploy/p2-test/results/p23_attrs.json"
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


def query_all(tag, rknn, weight):
    m = Rknn3Model(rknn, weight, CARD0)
    out = {"core_mask": hex(int(m.core_mask)), "n_in": int(m.n_in), "n_out": int(m.n_out),
           "input_names": m.input_names, "output_names": m.output_names, "shapes": []}
    ds = m.query_dynamic_shapes()
    out["dynamic_shape_ids"] = [(int(i), sh) for i, sh, _ in ds]
    for sid, shapes, is_def in ds:
        m.set_shape(sid)
        P = int(shapes[0][0])
        out["shapes"].append({
            "shape_id": int(sid), "P": P, "is_default": bool(is_def),
            "inputs": [dump(a) for a in m.in_attrs],
            "outputs": [dump(a) for a in m.out_attrs]})
    m.close()
    return out


def main():
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    old = query_all("old", *OLD)
    new = query_all("new", *NEW)
    man = json.load(open(MANIFEST))
    res = {"old": old, "new": new, "compare": [], "manifest_match": []}
    print("old shape_ids:", old["dynamic_shape_ids"], flush=True)
    print("new shape_ids:", new["dynamic_shape_ids"], flush=True)
    for so in old["shapes"]:
        P = so["P"]
        sn = next((x for x in new["shapes"] if x["P"] == P), None)
        if sn is None:
            res["compare"].append({"P": P, "missing_in_new": True})
            continue
        row = {"P": P, "old_shape_id": so["shape_id"], "new_shape_id": sn["shape_id"],
               "inputs_eq": so["inputs"] == sn["inputs"], "outputs_eq": so["outputs"] == sn["outputs"]}
        # 逐字段列出差异
        diffs = []
        for io in ("inputs", "outputs"):
            for a, b in zip(so[io], sn[io]):
                for k in a:
                    if a[k] != b[k]:
                        diffs.append({"io": io, "name": a["name"], "field": k, "old": a[k], "new": b[k]})
        row["diffs"] = diffs
        res["compare"].append(row)
        # manifest 对照
        cm = next((x for x in man["compiled_io"] if x["shape_id"] == sn["shape_id"]), None)
        mrow = {"P": P, "new_shape_id": sn["shape_id"], "manifest_found": cm is not None}
        if cm:
            checks = []
            for io, key in (("inputs", "inputs"), ("outputs", "outputs")):
                for a, c in zip(sn[io], cm[key]):
                    checks.append({"name": a["name"],
                                   "shape_eq": a["shape"] == c["shape"],
                                   "dtype_eq": a["dtype"] == "FLOAT16" and c["type"] == "float16",
                                   "layout_eq": a["layout"] == "UNDEFINED" and c["layout"] == "undefined",
                                   "stride_eq": a["stride"] == c["stride"],
                                   "plan_size_eq": a["aligned_size"] == c["plan_size"],
                                   "core_id_eq": a["core_id"] == c["plan_core_id"],
                                   "attr": a, "manifest": c})
            mrow["checks"] = checks
            mrow["all_ok"] = all(all(v for k, v in ch.items() if k.endswith("_eq")) for ch in checks)
        res["manifest_match"].append(mrow)
        print(f"P{P}: old_id={so['shape_id']} new_id={sn['shape_id']} inputs_eq={row['inputs_eq']} "
              f"outputs_eq={row['outputs_eq']} diffs={len(diffs)} manifest_ok={mrow.get('all_ok')}", flush=True)
        for d in diffs:
            print(f"   diff {d['io']} {d['name']}.{d['field']}: old={d['old']} new={d['new']}", flush=True)
        for ch in mrow.get("checks", []):
            if not all(v for k, v in ch.items() if k.endswith("_eq")):
                print(f"   manifest mismatch {ch['name']}: { {k:v for k,v in ch.items() if k.endswith('_eq')} }", flush=True)
    json.dump(res, open(OUT, "w"), indent=1, ensure_ascii=False)
    print("已存", OUT, flush=True)


if __name__ == "__main__":
    main()
