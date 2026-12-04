#!/usr/bin/env python3
"""联调 5 点合规审计:
1. 工具输出导出验证(逐输出 名称/索引/shape/dtype 表, 独立目录)
2. 接线核对(端口序 vs 我的映射)
3. 固定输入文件存在性 + 各自轨迹独立
4. 逐步 velocity+state 对比 + 最终动作幅值判定
5. 卡号从日志核对 + 墙钟/纯推理分开计时
输出: e2e_single_card/compliance_report.json + 控制台摘要
"""
import json, os, re
import numpy as np

E = "/userdata/pi05-deploy/e2e_single_card"
GOLD_STEPS = "/userdata/pi05-deploy/results/action_10step_ref/steps.npz"
report = {"checks": {}}


def parse_outputs(logpath):
    """从 run.log 提取工具报告的输出端口表。"""
    log = open(logpath).read()
    devs = re.findall(r"Device \d+: transfer_type=\w+, id=([\d:.]+)", log)
    used = re.search(r"using the first one \(id=([\d:.]+)\)", log)
    outs = []
    in_output_section = False
    for line in log.splitlines():
        if "output tensors:" in line:
            in_output_section = True
            continue
        if in_output_section:
            m = re.search(r"name=(\S+?), n_dims=\d+, shape=\[([\d, ]+)\], .*dtype=(\w+)", line)
            if m:
                outs.append({"name": m.group(1),
                             "shape": [int(x) for x in m.group(2).split(",")],
                             "dtype": m.group(3)})
            elif "Input" in line or "Running" in line:
                break
    return devs, (used.group(1) if used else None), outs


def metrics(got, gold):
    got = np.asarray(got, np.float64).ravel(); gold = np.asarray(gold, np.float64).ravel()
    d = np.abs(got - gold)
    return {"max_abs": float(d.max()), "rel_l2": float(np.linalg.norm(got-gold)/(np.linalg.norm(gold)+1e-30)),
            "cosine": float((got*gold).sum()/(np.linalg.norm(got)*np.linalg.norm(gold)+1e-30)),
            "finite": bool(np.isfinite(got).all())}


# ── 点1+2: 端口表与接线 ──
_, card_a, outs_a = parse_outputs(f"{E}/02_prefix_a/run.log")
_, card_b, outs_b = parse_outputs(f"{E}/03_prefix_b/run.log")
_, card_v, outs_v = parse_outputs(f"{E}/01_vision/run.log")
_, card_s0, outs_s0 = parse_outputs(f"{E}/04_step_00/run.log")

expect_a = ["hidden_mid"] + [f"{kv}_layer{i}" for i in range(9) for kv in ("k", "v")]
expect_b = [f"{kv}_layer{i}" for i in range(9, 18) for kv in ("k", "v")]
report["checks"]["port_order_a"] = {
    "actual": [o["name"] for o in outs_a], "match_expected": [o["name"] for o in outs_a] == expect_a}
report["checks"]["port_order_b"] = {
    "actual": [o["name"] for o in outs_b], "match_expected": [o["name"] for o in outs_b] == expect_b}
report["checks"]["output_table"] = {"vision": outs_v, "prefix_a_first3": outs_a[:3], "step0": outs_s0}
report["checks"]["cards"] = {"vision": card_v, "prefix_a": card_a, "prefix_b": card_b, "step0": card_s0,
                             "all_card0": len({card_v, card_a, card_b, card_s0}) == 1}

# ── 点3: 固定输入文件 ──
report["checks"]["fixed_inputs"] = {
    f: {"exists": os.path.exists(f"{E}/{f}"), }
    for f in ["inputs_imgs.npy", "inputs_tokens.npy", "inputs_noise.npy"]}

# ── 点4: 逐步 state 重放对比 + 最终动作幅值 ──
gold = np.load(GOLD_STEPS)
state_card = np.load(f"{E}/inputs_noise.npy").astype(np.float64)
step_rows = []
for i in range(10):
    v_card = np.load(f"{E}/04_step_{i:02d}/velocity.npy").astype(np.float64)
    state_card = state_card + v_card * (-0.1)
    row = {"step": i,
           "velocity": metrics(v_card, gold[f"velocity_{i}"]),
           "state": metrics(state_card, gold[f"state_{i+1}"])}
    step_rows.append(row)
    state_card = state_card  # 轨迹独立: 卡上用卡上 velocity 更新
report["checks"]["per_step"] = step_rows

final_card = np.load(f"{E}/final_action.npy").astype(np.float64)
final_gold = gold["state_10"].astype(np.float64)
report["checks"]["final_action"] = {
    **metrics(final_card, final_gold),
    "card_norm": float(np.linalg.norm(final_card)),
    "gold_norm": float(np.linalg.norm(final_gold)),
    "norm_ratio": float(np.linalg.norm(final_card) / np.linalg.norm(final_gold)),
    "card_std": float(final_card.std()), "gold_std": float(final_gold.std()),
    "card_mean": float(final_card.mean()), "gold_mean": float(final_gold.mean()),
}

# 重放一致性: final_action.npy vs 逐步重放的 state
report["checks"]["replay_consistency"] = metrics(final_card, state_card)

# ── 点5: 计时分解 ──
ej = json.load(open(f"{E}/e2e_report.json"))
t = ej["timing"]
report["checks"]["timing"] = {
    "wall_s": t["total_wall_s"],
    "init_total_s": round(sum(v.get("init_ms", 0) for k, v in t.items() if isinstance(v, dict)) / 1000, 1),
    "pure_run_ms": round(sum(v.get("run_ms", 0) for v in [t["vision"], t["prefix_a"], t["prefix_b"]]) +
                         sum(t[f"step_{i}"]["run_ms"] for i in range(10)), 1),
    "sync_total_ms": round(sum(v.get("in_sync_ms", 0) + v.get("out_sync_ms", 0)
                               for k, v in t.items() if isinstance(v, dict)), 1),
}

json.dump(report, open(f"{E}/compliance_report.json", "w"), indent=2, ensure_ascii=False)

# 摘要
print("== 点1 输出导出表 ==")
print("  vision 输出:", outs_v)
print("  step0 输出:", outs_s0)
print("== 点2 接线 ==")
print("  A 端口序符合预期:", report["checks"]["port_order_a"]["match_expected"])
print("  B 端口序符合预期:", report["checks"]["port_order_b"]["match_expected"])
print("== 点5 卡号 ==", report["checks"]["cards"])
print("== 点4 逐步 state 对比 ==")
for r in step_rows:
    print(f"  step {r['step']}: velocity rel_l2={r['velocity']['rel_l2']:.2e} | state rel_l2={r['state']['rel_l2']:.3e} cosine={r['state']['cosine']:.6f}")
fa = report["checks"]["final_action"]
print(f"== 最终动作 == rel_l2={fa['rel_l2']:.3e} cosine={fa['cosine']:.6f}")
print(f"  幅值: |card|={fa['card_norm']:.3f} |gold|={fa['gold_norm']:.3f} 比值={fa['norm_ratio']:.4f}")
print(f"  均值 card={fa['card_mean']:.4f} gold={fa['gold_mean']:.4f} | 标准差 card={fa['card_std']:.3f} gold={fa['gold_std']:.3f}")
print("  重放一致性(最终动作 vs 逐步重放):", report["checks"]["replay_consistency"])
print("== 计时 ==", json.dumps(report["checks"]["timing"], ensure_ascii=False))
print("报告:", f"{E}/compliance_report.json")
