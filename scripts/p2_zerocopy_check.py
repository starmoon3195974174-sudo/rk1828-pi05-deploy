#!/usr/bin/env python3
"""P2-2 视觉塔输出 → 前缀A输入 零拷贝可行性只读核查(不实施绑定实验)。

核查: core_id / dtype / layout / stride / aligned_size / n_elems / 覆盖分析 / 切档重绑需求。
输出: /userdata/pi05-deploy/logs/p2_zerocopy_check.json
"""
import json, os, sys
import numpy as np

SC = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SC)
from p2_policy import P2Policy

OUT = "/userdata/pi05-deploy/logs/p2_zerocopy_check.json"
DT = {0: "FLOAT32", 1: "FLOAT16", 2: "INT8", 3: "UINT8"}
LAYOUT = {0: "NCHW", 1: "NHWC", 2: "NC1HWC2", 3: "CHWN", 4: "HWIO", 5: "OIHW", 6: "O1I1HWI2O2"}
P_LIST = [522, 526, 527, 528, 532, 533]


def dump(a):
    return {"name": a.name.split(b"\0")[0].decode(), "n_dims": int(a.n_dims),
            "shape": [int(a.shape[k]) for k in range(a.n_dims)],
            "aligned_size": int(a.aligned_size), "n_elems": int(a.n_elems),
            "dtype": DT.get(a.dtype, str(a.dtype)), "layout": LAYOUT.get(a.layout, str(a.layout)),
            "stride": [int(a.stride[k]) for k in range(a.n_stride)], "core_id": int(a.core_id),
            "orig_dims": int(a.n_orig_dims), "orig_shape": [int(a.orig_shape[k]) for k in range(a.n_orig_dims)]}


def main():
    policy = P2Policy()
    vis_in = dump(policy.m_vis.in_attrs[0])
    vis_out = dump(policy.m_vis.out_attrs[0])
    print("视觉输入:", vis_in, flush=True)
    print("视觉输出:", vis_out, flush=True)
    rows = []
    for P in P_LIST:
        sid = next(i for i, sh, _ in policy.m_pa.query_dynamic_shapes() if sh[0] == [P, 2048])
        policy.m_pa.set_shape(sid)
        pin = dump(policy.m_pa.in_attrs[policy.ia["prefix_in"]])
        vis_bytes = vis_out["n_elems"] * 2
        tail_off = 512 * 2048 * 2
        row = {"P": P, "prefix_in": pin,
               "dtype_eq": pin["dtype"] == vis_out["dtype"],
               "layout_eq": pin["layout"] == vis_out["layout"],
               "core_id_eq": pin["core_id"] == vis_out["core_id"],
               "vis_out_aligned": vis_out["aligned_size"], "prefix_in_aligned": pin["aligned_size"],
               "aligned_fits": vis_out["aligned_size"] <= pin["aligned_size"],
               "vis_write_bytes": vis_bytes, "tail_offset": tail_off,
               "overlap_with_tail": vis_bytes > tail_off,
               "prefix_in_elems": pin["n_elems"]}
        rows.append(row)
        print(f"P{P}: dtype={pin['dtype']}(eq={row['dtype_eq']}) layout={pin['layout']}(eq={row['layout_eq']}) "
              f"core_id={pin['core_id']}(eq={row['core_id_eq']}) stride={pin['stride']} "
              f"aligned: vis_out={vis_out['aligned_size']} vs prefix_in={pin['aligned_size']} fits={row['aligned_fits']} "
              f"tail_off={tail_off} overlap={row['overlap_with_tail']}", flush=True)
    out = {"vision_in": vis_in, "vision_out": vis_out, "per_P": rows}
    json.dump(out, open(OUT, "w"), indent=1)
    print("已存", OUT, flush=True)


if __name__ == "__main__":
    main()
