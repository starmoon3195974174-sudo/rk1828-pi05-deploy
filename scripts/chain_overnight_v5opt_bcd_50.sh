#!/bin/bash
# 隔夜串行跑完今日优化 B/C/D 三组各 50 局(共 150 局; 每任务独立进程; 断点续跑; 失败即停)
# B=+KV_A补同步交叠; C=+P2-2视觉零拷贝; D=两项组合; 均基于 P2-4 视觉塔 + V5 FP16 + warm1
# 预计总时长 ~14~15h
set -u
SC=/home/linaro/.cline/data/workspaces/chat/apxinf/devlocal/rk1828-pi05-deploy/scripts
VPY=/userdata/pi05-deploy/venv/bin/python
LOG=/userdata/pi05-deploy/logs
MASTER=$LOG/chain_overnight_v5opt_bcd_50.log
echo "=== 隔夜 V5-OPT B/C/D 三组 50局 启动 $(date '+%F %T') ===" | tee -a "$MASTER"
for G in b c d; do
  GG=$(echo "$G" | tr 'a-z' 'A-Z')
  echo "=== [$(date '+%F %T')] 开始 OPT-${GG} 组 ===" | tee -a "$MASTER"
  bash "$SC/chain_nightly_v5opt_${G}_50.sh" 2>&1 | tee -a "$MASTER"
  RC=${PIPESTATUS[0]}
  echo "=== [$(date '+%F %T')] OPT-${GG} 组结束 rc=$RC ===" | tee -a "$MASTER"
  if [ "$RC" -ne 0 ]; then echo "!!! OPT-${GG} 失败 rc=$RC, 停止待查" | tee -a "$MASTER"; exit "$RC"; fi
done
echo "=== [$(date '+%F %T')] 三组完成, 生成合并报告 ===" | tee -a "$MASTER"
$VPY "$SC/nightly_report_v5opt_bcd.py" 2>&1 | tee -a "$MASTER"
echo "=== 全部结束 $(date '+%F %T') ===" | tee -a "$MASTER"
