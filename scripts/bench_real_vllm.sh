#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# 实验室多卡 GPU 真机一键压测脚本：Round-Robin vs Prefix-Aware + KV 水位感知
#
# 默认用法（自动在 GPU 0、1 启动两个真实 vLLM 实例并依次对比压测）：
#   MODEL=/path/to/Qwen2.5-7B-Instruct GPUS="0,1" bash scripts/bench_real_vllm.sh
#
# 如果你已经手动启动好了多台 vLLM（例如 8001,8002），跳过自动拉起：
#   SKIP_START_VLLM=1 BACKENDS="http://127.0.0.1:8001,http://127.0.0.1:8002" \
#   MODEL="Qwen/Qwen2.5-7B-Instruct" bash scripts/bench_real_vllm.sh
# ==============================================================================

MODEL="${MODEL:-Qwen/Qwen2.5-7B-Instruct}"
GPUS="${GPUS:-0,1}"
BASE_PORT="${BASE_PORT:-8001}"
ROUTER_PORT="${ROUTER_PORT:-8000}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-8192}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.85}"
SKIP_START_VLLM="${SKIP_START_VLLM:-0}"
BACKENDS="${BACKENDS:-}"

# 压测参数（默认构造 120 条 ~1.8K token 长共享前缀混合轨迹，真卡下缓存收益极直观）
REQUESTS="${REQUESTS:-120}"
CONCURRENCY="${CONCURRENCY:-16}"
PREFIX_SCALE="${PREFIX_SCALE:-6}"
OUTPUT_TOKENS="${OUTPUT_TOKENS:-64}"
SLO_TTFT="${SLO_TTFT:-500ms}"
SLO_ITL="${SLO_ITL:-50ms}"
TRACE_FILE="${TRACE_FILE:-}"
KV_WATERMARK="${KV_WATERMARK:-0.90}"

mkdir -p logs bin
if [[ -d ".venv/bin" ]]; then
  export PATH="$PWD/.venv/bin:$PATH"
fi
PIDS_TO_CLEAN=()
rpid=""

cleanup() {
  echo ""
  echo "[Cleanup] 正在关闭脚本启动的网关与推理进程..."
  if [[ -n "$rpid" ]]; then kill "$rpid" 2>/dev/null || true; fi
  for pid in "${PIDS_TO_CLEAN[@]:-}"; do
    if kill -0 "$pid" 2>/dev/null; then
      kill "$pid" 2>/dev/null || true
    fi
  done
  wait 2>/dev/null || true
}
trap cleanup EXIT

echo "================================================================================"
echo "  LLM-Router 真机多卡 vLLM 压测脚本"
echo "  MODEL=${MODEL} | GPUS=${GPUS} | REQUESTS=${REQUESTS} | CONCURRENCY=${CONCURRENCY}"
echo "  PREFIX_SCALE=${PREFIX_SCALE} | OUTPUT_TOKENS=${OUTPUT_TOKENS} | SLO: TTFT<=${SLO_TTFT}, ITL<=${SLO_ITL}"
echo "================================================================================"

if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=index,name,memory.total,memory.free --format=csv
fi

# 1. 编译或复用预编译的 Go 网关 (bin/router) 与压测工具 (bin/bench)
if [[ -x "bin/router" && -x "bin/bench" ]] && ./bin/bench -help 2>&1 | grep -F -- '-prompt-salt' >/dev/null; then
  echo "[Step 1/4] 检测到预编译二进制 bin/router 与 bin/bench，跳过 go build。"
else
  echo "[Step 1/4] 编译 Go 网关 (bin/router) 与压测工具 (bin/bench)..."
  go build -o bin/router ./cmd/router
  go build -o bin/bench ./cmd/bench
fi

# 2. 启动或检查多卡/同卡多实例真实 vLLM
BACKEND_LIST=()
if [[ "$SKIP_START_VLLM" == "0" ]]; then
  IFS=',' read -ra GPU_ARR <<< "$GPUS"
  idx=0
  for gpu_id in "${GPU_ARR[@]}"; do
    port=$((BASE_PORT + idx))
    url="http://127.0.0.1:${port}"
    BACKEND_LIST+=("$url")
    log_file="logs/vllm_gpu${gpu_id}_${port}.log"
    echo "[Step 2/4] 在 GPU ${gpu_id} 启动 vLLM 实例 (${url})，开启 Automatic Prefix Caching..."
    CUDA_VISIBLE_DEVICES="${gpu_id}" vllm serve "${MODEL}" \
      --host 127.0.0.1 \
      --port "${port}" \
      --enable-prefix-caching \
      --attention-backend TRITON_ATTN \
      --enable-prompt-tokens-details \
      --max-model-len "${MAX_MODEL_LEN}" \
      --gpu-memory-utilization "${GPU_MEM_UTIL}" \
      > "${log_file}" 2>&1 &
    vpid=$!
    PIDS_TO_CLEAN+=("${vpid}")

    # 关键：逐个等待就绪再起下一个！防止同卡双实例并发加载权重时，
    # vLLM 显存 Profiling (init_free - cur_free) 把对方刚加载的权重误算成自己的 non_torch_memory 导致 Available KV < 0！
    echo "[Step 2/4] 等待 ${url} /health 就绪 (PID=${vpid})..."
    for retry in $(seq 1 180); do
      if curl -sf "${url}/health" >/dev/null 2>&1; then
        echo "  [OK] ${url} 已就绪！"
        break
      fi
      if ! kill -0 "${vpid}" 2>/dev/null; then
        echo "  [ERR] ${url} 进程已提前退出，请查看 ${log_file}："
        tail -n 20 "${log_file}" || true
        exit 1
      fi
      if [[ "$retry" -eq 180 ]]; then
        echo "  [ERR] ${url} 启动超时，请检查 ${log_file}！"
        exit 1
      fi
      sleep 2
    done
    idx=$((idx + 1))
  done
  BACKENDS=$(IFS=','; echo "${BACKEND_LIST[*]}")
else
  if [[ -z "$BACKENDS" ]]; then
    echo "错误：SKIP_START_VLLM=1 时必须指定 BACKENDS，例如 BACKENDS=http://127.0.0.1:8001,http://127.0.0.1:8002"
    exit 1
  fi
  IFS=',' read -ra BACKEND_LIST <<< "$BACKENDS"
  echo "[Step 2/4] 检查外部 vLLM 实例 /health 就绪..."
  for url in "${BACKEND_LIST[@]}"; do
    curl -sf "${url}/health" >/dev/null 2>&1 || { echo "  [ERR] ${url} 不可达"; exit 1; }
    echo "  [OK] ${url} 已就绪！"
  done
fi

# 辅助函数：汇总所有 vLLM 实例暴露的真实 Prefix Cache 命中 token / 查询 token
snapshot_vllm_prefix_stats() {
  local hits=0
  local queries=0
  for url in "${BACKEND_LIST[@]}"; do
    local metrics
    metrics=$(curl -fsS "${url}/metrics") || return 1
    local h q
    h=$(echo "$metrics" | awk '/^vllm:prefix_cache_hits(_total)?(\{| )/ {s+=$NF} END {printf "%.0f", s+0}')
    q=$(echo "$metrics" | awk '/^vllm:prefix_cache_queries(_total)?(\{| )/ {s+=$NF} END {printf "%.0f", s+0}')
    hits=$((hits + h))
    queries=$((queries + q))
  done
  echo "${hits} ${queries}"
}

run_phase() {
  local strat="$1"
  local title="$2"

  echo ""
  echo "--------------------------------------------------------------------------------"
  echo "  开始压测：${title} (strategy=${strat})"
  echo "--------------------------------------------------------------------------------"

  ./bin/router \
    -port "${ROUTER_PORT}" \
    -strategy "${strat}" \
    -backends "${BACKENDS}" \
    -health-path /health \
    -metrics-interval 500ms \
    -kv-watermark "${KV_WATERMARK}" \
    > "logs/router_${strat}.log" 2>&1 &
  rpid=$!

  for _ in $(seq 1 30); do
    if ! kill -0 "$rpid" 2>/dev/null; then
      tail -n 10 "logs/router_${strat}.log" >&2
      exit 1
    fi
    if curl -sf "http://127.0.0.1:${ROUTER_PORT}/health" >/dev/null 2>&1; then
      break
    fi
    sleep 0.2
  done

  curl -fsS "http://127.0.0.1:${ROUTER_PORT}/health" >/dev/null
  local before after hits_before queries_before hits_after queries_after
  before=$(snapshot_vllm_prefix_stats)
  read -r hits_before queries_before <<< "$before"

  local trace_args=()
  if [[ -n "$TRACE_FILE" ]]; then
    trace_args=(-trace "$TRACE_FILE")
  else
    trace_args=(-requests "$REQUESTS")
  fi

  ./bin/bench \
    -target "http://127.0.0.1:${ROUTER_PORT}" \
    -endpoint /v1/chat/completions \
    -model "${MODEL}" \
    -prompt-salt "${strat}" \
    -results "logs/bench_${strat}.json" \
    "${trace_args[@]}" \
    -prefix-scale "${PREFIX_SCALE}" \
    -output-tokens "${OUTPUT_TOKENS}" \
    -concurrency "${CONCURRENCY}" \
    -slo-ttft "${SLO_TTFT}" \
    -slo-itl "${SLO_ITL}"

  after=$(snapshot_vllm_prefix_stats)
  read -r hits_after queries_after <<< "$after"
  echo "  [vLLM 累计计数] hits: ${hits_before} -> ${hits_after}, queries: ${queries_before} -> ${queries_after}"
  local dhits=$((hits_after - hits_before))
  local dqueries=$((queries_after - queries_before))
  if [[ "$dqueries" -gt 0 ]]; then
    local rate
    rate=$(awk -v h="$dhits" -v q="$dqueries" 'BEGIN {printf "%.2f%%", (h/q)*100}')
    echo "  [vLLM 引擎实测 Prefix Cache] 命中 Token = ${dhits} / 查询 Token = ${dqueries} | 真实前缀命中率 = ${rate}"
  else
    echo "  [WARN] 缺少有效的前缀缓存查询增量，不能据此计算命中率。" >&2
  fi
  echo "  [网关实时 KV 水位快照] $(curl -sf "http://127.0.0.1:${ROUTER_PORT}/gateway/metrics" || true)"

  kill "$rpid" 2>/dev/null || true
  wait "$rpid" 2>/dev/null || true
  rpid=""
  sleep 1
}

# 3. 依次跑 Round-Robin 基线 vs Prefix-Aware + KV 水位感知
echo "[Step 3/4] 启动双策略公平对比压测..."
run_phase "rr" "Round-Robin 轮询基线"
run_phase "prefix" "Prefix-Aware + 真实 KV 水位感知"

echo ""
echo "[Step 4/4] 全部真机压测完成！详细日志见 logs/ 目录。"
