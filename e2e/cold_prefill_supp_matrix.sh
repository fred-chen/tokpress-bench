#!/bin/bash
# 冷 prefill 补充矩阵：4 卡形态各补 c16（fresh 行 320）+ g3（HBM+L2/SSD）全轮 c1/4/8/16。
# 行号 >=320 全部从未使用，规避 g3 持久化 SSD 上的历史前缀；主矩阵见 cold_prefill_matrix.sh。
set -u
cd /Volumes/share/agent_space/sglang_mooncake/tokpress_bench
PY=.venv/bin/python
DS=datasets/dataset-Qwen3.8-27B-INT4-rows512-len1000000-77567833.ids
LC=/home/fred/llm-config/create_sgl-qwen3.8-27b-int4

wait_healthy() {
  for i in $(seq 1 270); do
    for r in health v1/models; do
      code=$(curl -s -o /dev/null -w "%{http_code}" --max-time 4 "http://ai4090:$1/$r" 2>/dev/null || true)
      [ "$code" = "200" ] && { echo "[coldp-suppl] port $1 healthy"; return 0; }
    done
    sleep 10
  done
  echo "[coldp-suppl] FATAL: port $1 never healthy"; return 1
}

wave() { # $1=cfg $2=model $3=port $4=c $5=off
  echo "[coldp-suppl] $1 c$4 off$5 $(date +%H:%M:%S)"
  $PY tokpress send --endpoint "http://ai4090:$3" --api generate --model "$2" \
     --dataset "$DS" --prompt-tokens 56000 --decode-tokens 700 \
     --num-requests "$4" --dataset-offset "$5" \
     --label "coldp-$1-c$4" --no-verify-dataset \
     > "/tmp/coldp4-$1-c$4.log" 2>&1 || { echo "[coldp-suppl] FATAL wave $1 c$4"; exit 1; }
  $PY - "$1" "$4" <<'PYCHK'
import glob, json, sys
f = sorted(glob.glob("runs/tokpress-coldp-%s-c%s-*.json" % (sys.argv[1], sys.argv[2])))[-1]
d = json.load(open(f))
ss = d["samples"]
oks = sum(1 for s in ss if s.get("ok"))
cached = sum(int(s.get("cached_tokens") or 0) for s in ss)
if oks != len(ss) or cached:
    print("[coldp-suppl] WARN %s c%s: ok=%d/%d cached=%d"
          % (sys.argv[1], sys.argv[2], oks, len(ss), cached))
PYCHK
}

cleanup() {
  ssh fred@ai4090 'docker ps -aq --filter name=Qwen3.8 | xargs -r docker rm -f >/dev/null'
  sleep 5
}

boot() { # $1=script-suffix-or-empty $2=tier $3=port
  cleanup
  local scr="$LC${1:+-$1}.sh"
  echo "[coldp-suppl] === boot $scr $2 (port $3) ==="
  ssh fred@ai4090 "$scr $2" || exit 1
  wait_healthy "$3" || exit 1
}

boot pd  g1 30000;  wave pd  Qwen3.8-27B-INT4-SGL        30000 16 320
boot tp4 g1 30200;  wave tp4 Qwen3.8-27B-INT4-SGL-TP4    30200 16 320
boot pp  g1 30100;  wave pp  Qwen3.8-27B-INT4-SGL-PP     30100 16 320
boot dp  g1 30300;  wave dp  Qwen3.8-27B-INT4-SGL-DP     30300 16 320

boot ""  g3 30000   # HBM + L2 host(buffer_only) + mooncake L3/SSD
wave g3 Qwen3.8-27B-INT4-SGL 30000 1  320
wave g3 Qwen3.8-27B-INT4-SGL 30000 4  352
wave g3 Qwen3.8-27B-INT4-SGL 30000 8  384
wave g3 Qwen3.8-27B-INT4-SGL 30000 16 416

boot "" g1 30000    # 恢复常态
echo "[coldp-suppl] ALL_DONE $(date +%H:%M:%S)"
