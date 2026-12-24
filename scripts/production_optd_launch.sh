#!/bin/bash
# OPT-D 生产启动脚本(默认参数与 50 局评测 chain_nightly_v5opt_d_50.sh 完全一致)
# 用法: bash production_optd_launch.sh [EVAL_TASKS=0-9] [EVAL_SEEDS=7,8,9,10,11] [EVAL_MAX_STEPS=520] [EVAL_OUT=/userdata/pi05-deploy/results/production_optd]
set -u
SC=/home/linaro/.cline/data/workspaces/chat/apxinf/devlocal/rk1828-pi05-deploy/scripts
LPY=/userdata/pi05-deploy/libero_env/bin/python
TASKS=${1:-0-9}
SEEDS=${2:-7,8,9,10,11}
MAXSTEPS=${3:-520}
OUT=${4:-/userdata/pi05-deploy/results/production_optd}
mkdir -p "$OUT"
env DISPLAY=:0 MUJOCO_GL=glx MEM_SYNC_CHUNK_SIZE=16777216 \
    EVAL_V5=1 EVAL_WARM_N=1 EVAL_DENOISE_STEPS=7 \
    EVAL_OPT_ZC=1 EVAL_OPT_KV=1 \
    EVAL_TASKS=$TASKS EVAL_SEEDS=$SEEDS EVAL_MAX_STEPS=$MAXSTEPS EVAL_OUT=$OUT \
    $LPY $SC/run_closed_loop_dyn.py
