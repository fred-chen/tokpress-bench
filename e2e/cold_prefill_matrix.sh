#!/bin/bash
# 冷 prefill 部署形态对比：PD / TP4 / PP / DP + TP2 基线；prompt 56K decode 700，c=1/4/8。
# 每格用未用过的数据集行保证全不命中；形态间 docker 重建切换；
# 统一 /generate（PD 的 Rust 路由对 /v1/completions 的 token-id 数组回 422）。
# 注意：PD c1 如需重测必须换 fresh 行（探针/首轮会预热该行的前缀）。
set -u
cd /Volumes/share/agent_space/sglang_mooncake/tokpress_bench
PY=.venv/bin/python
DS=datasets/dataset-Qwen3.8-27B-INT4-rows512-len1000000-77567833.ids
LC=/home/fred/llm-config/create_sgl-qwen3.8-27b-int4

wait_healthy() {
  for i in $(seq 1 270); do
    for r in health v1/models; do
      code=$(curl -s -o /dev/null -w "%{http_code}" --max-time 4 "http://ai4090:$1/$r" 2>/dev/null || true)
      [ "$code" = "200" ] && { echo "[coldp] port $1 healthy"; return 0; }
    done
    sleep 10
  done
  echo "[coldp] FATAL: port $1 never healthy"; return 1
}

wave() { # $1=cfg $2=model $3=port $4=c $5=off
  echo "[coldp] $1 c$4 off$5 $(date +%H:%M:%S)"
  $PY tokpress send --endpoint "http://ai4090:$3" --api generate --model "$2" \
     --dataset "$DS" --prompt-tokens 56000 --decode-tokens 700 \
     --num-requests "$4" --dataset-offset "$5" \
     --label "coldp-$1-c$4" --no-verify-dataset \
     > "/tmp/coldp-$1-c$4.log" 2>&1 || { echo "[coldp] FATAL wave $1 c$4"; exit 1; }
  # 每波后核一眼全绿，早停早诊断
  $PY - "$1" "$4" <<'PYCHK'
import glob, json, sys
f = sorted(glob.glob("runs/tokpress-coldp-%s-c%s-*.json" % (sys.argv[1], sys.argv[2])))[-1]
d = json.load(open(f))
ss = d["samples"]
oks = sum(1 for s in ss if s.get("ok"))
cached = sum(int(s.get("cached_tokens") or 0) for s in ss)
if oks != len(ss) or cached:
    print("[coldp] WARN %s c%s: ok=%d/%d cached=%d" % (sys.argv[1], sys.argv[2], oks, len(ss), cached))
PYCHK
}

sweep() { # $1=cfg $2=model $3=port [$4=offset base]
  local base=${4:-0}
  wave "$1" "$2" "$3" 1 $((base))
  wave "$1" "$2" "$3" 4 $((base+32))
  wave "$1" "$2" "$3" 8 $((base+64))
}

cleanup() {
  ssh fred@ai4090 'docker ps -aq --filter name=Qwen3.8 | xargs -r docker rm -f >/dev/null'
  sleep 5
}

echo "[coldp] === pd (router 30000, already up) ==="
sweep pd Qwen3.8-27B-INT4-SGL 30000 0

cleanup
echo "[coldp] === tp4 (30200) ==="
ssh fred@ai4090 "$LC-tp4.sh g1" || exit 1
wait_healthy 30200 || exit 1
sweep tp4 Qwen3.8-27B-INT4-SGL-TP4 30200

cleanup
echo "[coldp] === pp (30100) ==="
ssh fred@ai4090 "$LC-pp.sh g1" || exit 1
wait_healthy 30100 || exit 1
sweep pp Qwen3.8-27B-INT4-SGL-PP 30100

cleanup
echo "[coldp] === dp (30300) ==="
ssh fred@ai4090 "$LC-dp.sh g1" || exit 1
wait_healthy 30300 || exit 1
sweep dp Qwen3.8-27B-INT4-SGL-DP 30300

cleanup
echo "[coldp] === tp2 baseline (30000) ==="
ssh fred@ai4090 "$LC.sh g1" || exit 1
wait_healthy 30000 || exit 1
sweep tp2 Qwen3.8-27B-INT4-SGL 30000

echo "[coldp] ALL_DONE $(date +%H:%M:%S)"
