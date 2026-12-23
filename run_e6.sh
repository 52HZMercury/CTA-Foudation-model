#!/bin/bash
# 用法: bash run_e6.sh --fold N [其余 e6_rl.py 参数]
#   E6 RL 精修：bash run_e6.sh --fold 0
#
# 每次启动：
#   logs/<YYYYmmdd_HHMMSS>/   ← best/last.pth、log.csv
#   out.log                   ← 本次 stdout（覆盖上一次），终端 tail 实时看

set -u
cd "$(dirname "$0")" || exit 1
PY=${PY:-$HOME/anaconda3/envs/ctafdm/bin/python}

TS=$(date +%Y%m%d_%H%M%S)
OUT=logs/$TS
mkdir -p "$OUT"

setsid nohup "$PY" -u -m valve_train.e6_rl "$@" --out "$OUT" > out.log 2>&1 < /dev/null &
PID=$!
echo "== e6  $OUT  (pid $PID)"
echo "== log  $(pwd)/out.log   权重 $OUT"
tail -f --pid="$PID" out.log
wait "$PID"
rc=$?
echo "== exit $rc -> $OUT"
exit $rc
