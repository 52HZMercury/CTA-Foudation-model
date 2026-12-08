#!/bin/bash
# 用法: bash run_seg.sh --target root|calc [其余 seg.py 参数]
#   主动脉根: bash run_seg.sh --target root --arch merlin --adabn --merlin-ckpt logs/20261125_184020/encoder.pth
#   钙化:     bash run_seg.sh --target calc --arch merlin --adabn --merlin-ckpt logs/20261125_184020/encoder.pth \
#               --patch 64,64,32 --w-bce 0.1 --sw --val-interval 20
#   E4b:      上面的基础上再加 --fg-jitter 0.25 --tversky-alpha 0.3 --tversky-beta 0.7 \
#               --epochs 600 --val-interval 40 --patience 80
#   从零基线: bash run_seg.sh --target root --arch segresnet
#
# 每次启动：
#   logs/<YYYYmmdd_HHMMSS>/   ← best/last.pth、log.csv
#   out.log                   ← 本次 stdout（覆盖上一次），终端 tail 实时看
#
# 训练用 setsid nohup 后台跑；Ctrl-C 只停 tail，不停训练。

set -u
cd "$(dirname "$0")" || exit 1
PY=${PY:-$HOME/anaconda3/envs/ctafdm/bin/python}

TS=$(date +%Y%m%d_%H%M%S)
OUT=logs/$TS
mkdir -p "$OUT"

setsid nohup "$PY" -u -m valve_train.seg "$@" --out "$OUT" > out.log 2>&1 < /dev/null &
PID=$!
echo "== seg  $OUT  (pid $PID)"
echo "== log  $(pwd)/out.log   权重 $OUT"
echo "== Ctrl-C 只退出预览，训练继续；再看: tail -f out.log"
tail -f --pid="$PID" out.log
wait "$PID"
rc=$?
echo "== exit $rc -> $OUT"
exit $rc
