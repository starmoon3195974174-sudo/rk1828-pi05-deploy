#!/bin/bash
# 今晚 V5+warm1 + P2-4视觉塔 + B组(+KV_A补同步交叠) 50局评测(备好不启动)
# 协议不变: 种子7~11, 520步上限, V2传输配置, 7步去噪; 断点续跑+超时告警+逐局保存
set -u
LPY=/userdata/pi05-deploy/libero_env/bin/python
VPY=/userdata/pi05-deploy/venv/bin/python
SC=/home/linaro/.cline/data/workspaces/chat/apxinf/devlocal/rk1828-pi05-deploy/scripts
LOG=/userdata/pi05-deploy/logs
OUT=/userdata/pi05-deploy/results/nightly_v5opt_b_7step

count_done() {
  $VPY -c "
import json, glob
seen = set()
for f in glob.glob('$OUT/eval_dyn_report.json') + glob.glob('$OUT/retry520/eval_dyn_report.json'):
    try:
        for r in json.load(open(f))['results']:
            seen.add((r['task'], r['seed']))
    except Exception: pass
print(len(seen))" 2>/dev/null || echo 0
}

remaining() {
  $VPY -c "
import json, glob
seen = set()
for f in glob.glob('$OUT/eval_dyn_report.json') + glob.glob('$OUT/retry520/eval_dyn_report.json'):
    try:
        for r in json.load(open(f))['results']:
            seen.add((r['task'], r['seed']))
    except Exception: pass
f = {}
for t in range(10):
    for s in (7, 8, 9, 10, 11):
        if (t, s) not in seen:
            f.setdefault(t, []).append(s)
print(';'.join(f'{t}:{\",\".join(map(str, ss))}' for t, ss in sorted(f.items())))" 2>/dev/null
}

echo "=== V5+warm1+优化组合(B) 50局(每任务独立进程) 启动 $(date '+%F %T') ==="
while true; do
  N=$(count_done)
  if [ "$N" -ge 50 ]; then echo "=== 50局齐 $(date '+%F %T') ==="; break; fi
  # 找下一个未完成任务, 一个进程只跑它(任务内常驻, 不跨任务切档)
  NEXT=$($VPY -c "
import json, glob
seen = set()
for f in glob.glob('$OUT/eval_dyn_report.json') + glob.glob('$OUT/retry520/eval_dyn_report.json'):
    try:
        for r in json.load(open(f))['results']:
            seen.add((r['task'], r['seed']))
    except Exception: pass
for t in range(10):
    miss = [s for s in (7,8,9,10,11) if (t,s) not in seen]
    if miss:
        print(f'{t}:' + ','.join(map(str, miss))); break
" 2>/dev/null)
  if [ -z "$NEXT" ]; then echo "计数异常, 停"; break; fi
  T=${NEXT%%:*}; SEEDS=${NEXT#*:}
  echo "=== task $T 剩种子 $SEEDS 启动 $(date '+%F %T') ==="
  env DISPLAY=:0 MUJOCO_GL=glx MEM_SYNC_CHUNK_SIZE=16777216 EVAL_V5=1 EVAL_WARM_N=1 EVAL_DENOISE_STEPS=7 EVAL_OPT_ZC=0 EVAL_OPT_KV=1 \
    EVAL_TASKS=$T EVAL_SEEDS=$SEEDS EVAL_MAX_STEPS=520 EVAL_OUT=$OUT \
    $LPY $SC/run_closed_loop_opt.py >> $LOG/eval_v5opt_b_7step.log 2>&1
  RC=$?
  echo "=== task $T 段退出码 $RC $(date '+%F %T') ==="
  if [ $RC -ne 0 ]; then echo "!!! task $T 失败, 不自动重试, 停止待查"; exit $RC; fi
done
echo "=== V5warm-OPT(B) 50局结束 $(date '+%F %T') ==="
