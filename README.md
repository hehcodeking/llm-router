# LLM-Router: KV-Cache 感知的 Go 分布式大模型推理网关

一个**零第三方依赖、纯 Go 标准库**实现的大模型推理网关与轨迹回放压测框架，对标 **SGLang Router / vLLM AIBrix / llm-d** 的核心路由与治理架构：
- 同时兼容 OpenAI / vLLM / SGLang 的 **`/v1/completions`** 与 **`/v1/chat/completions`** SSE 流式协议；
- 实时抓取真实推理引擎 Prometheus `/metrics`（KV Cache 显存水位 + 队列深度），基于 **`atomic.Pointer`** 实现热路径无锁读；
- 内置支持 **Mooncake Trace JSONL** 的端到端流式压测工具 (`cmd/bench`) 与多卡真机 vLLM 一键对比脚本 (`scripts/bench_real_vllm.sh`)。

---

## 系统架构

```mermaid
flowchart LR
    Client["Client / OpenAI SDK / Mooncake Bench"] -->|"POST /v1/(chat/)completions"| RL["TokenBucket Rate Limiter<br/>(HTTP 429)"]
    RL --> Router["Prefix-Aware + KV-Watermark Router<br/>score = hitRatio - load - kvPenalty - queuePenalty"]
    Router <--> LRU["Bounded O(1) LRU Prefix Index<br/>(Chained FNV-64a Hash)"]
    Router -->|"All Nodes > Watermark"| Shed["Admission Control<br/>(HTTP 429 kv_cache_watermark)"]
    Scrap["Async Prometheus Scraper<br/>vllm/sglang /metrics → atomic.Pointer"] -.-> Router
    HC["Background Health Checker<br/>(故障摘除 / 恢复重入 / 503)"] -.-> Router
    Router --> Proxy["Zero-Buffer SSE ReverseProxy<br/>(FlushInterval = -1, Tuned Transport)"]
    Proxy --> W0["vLLM / SGLang GPU-0"]
    Proxy --> W1["vLLM / SGLang GPU-1"]
    Proxy --> W2["vLLM / SGLang GPU-N"]
```

---

## 核心特性

1. **Prefix-Aware + 真实 KV 水位联合调度 & 过载准入保护** (`pkg/router/prefix_router.go`, `pkg/router/metrics_scraper.go`)
   - **链式前缀哈希 + 有界 `O(1)` LRU** (`pkg/router/lru_cache.go`)：按固定块计算链式 FNV-64a 前缀哈希，基于 `map + container/list` 构建固定容量前缀索引，防止网关长跑 OOM。
   - **零依赖 Prometheus `/metrics` 抓取**：自动解析 `vLLM (V0/V1)`（`vllm:kv_cache_usage_perc` / `vllm:gpu_cache_usage_perc` / `num_requests_running` / `num_requests_waiting`）与 `SGLang`（`sglang:token_usage` / `num_queue_reqs`），通过 **`atomic.Pointer[BackendMetrics]`** 实现无锁 Copy-on-Write 热路径读取。
   - **KV 非线性高压惩罚 + 安全水位保护**：显存水位超过 80% 启用陡峭惩罚提前疏散流量；支持 `-kv-watermark 0.90 -reject-on-overload`，全集群超水位时直接返回 `HTTP 429`（`X-Overload-Reason: kv_cache_watermark`），保护存量请求的 Decode SLO。
2. **高可用流式代理与并发治理** (`pkg/router/proxy.go`, `pkg/router/ratelimit.go`, `pkg/router/singleflight.go`)
   - **零缓冲 SSE 透传 & 连接池调优**：`httputil.ReverseProxy` 设置 `FlushInterval = -1`，调优 `http.Transport`（`MaxIdleConns: 512`、`MaxIdleConnsPerHost: 256`），消除默认 2 连接瓶颈；支持 `SIGINT/SIGTERM` 优雅关机。
   - **探活摘除 / 令牌桶限流 / Singleflight**：并发健康探活（全挂 `503`）、懒计算令牌桶（`429`）、`Singleflight` 热点合并（100 并发 → 1 次回源）。
   - **可观测性**：暴露 `GET /gateway/metrics` 实时查看各节点健康状态、并发与 KV 显存水位。
3. **Mooncake Trace 回放压测工具 & 真机多卡脚本** (`cmd/bench/main.go`, `scripts/bench_real_vllm.sh`)
   - 兼容开源 **Mooncake Trace JSONL**（将 `hash_ids` 确定性映射为复用前缀块，确保真实 vLLM Prefix Cache 命中），逐 token 采集 `TTFT (Avg/P50/P95/P99)`、`ITL (Avg/P95/P99)`、`Goodput (SLO 达标率)` 与输出吞吐。
4. **云原生容器化与 K8s 编排** (`Dockerfile`, `deploy/k8s.yaml`)
   - 多阶段静态编译 `Dockerfile`（镜像体积 **~800MB → ~15MB**），提供 K8s Deployment/Service 与 vLLM StatefulSet + Headless Service + `startupProbe` 编排清单。

---

## 压测与单元测试结果（`go test -v ./...` 10/10 全绿）

### 1. 本地 Mooncake Trace 回放对比（`go run ./cmd/bench --compare-local --trace traces/sample_mooncake_trace.jsonl --concurrency 4 --slo-ttft 60ms`）

| 路由策略 | Avg TTFT | P50 TTFT | P95 TTFT | Goodput (SLO 达标率) | 缓存命中率 | 输出吞吐 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Round-Robin（传统轮询） | 74 ms | 92 ms | 106 ms | 33.3% | 33.3% | 299.7 tok/s |
| **Prefix-Aware + KV 水位** | **47 ms (-35.8%)** | **32 ms** | **89 ms (-16.1%)** | **66.7% (+33.3 pp)** | **66.7%** | **357.1 tok/s (+19.2%)** |

### 2. 60 请求 / 8 并发混合压测与单测覆盖
- **Avg TTFT**：`72 ms → 40 ms`（**-44%**），**Prefix Cache 命中率**：`53.3% → 81.7%`，多轮共享前缀 TTFT 加速 **22×**。
- **10 组单测全覆盖**：vLLM V0/V1 & SGLang Prometheus 解析、KV=93% 自动避让、全集群超水位 `429` 保护、`/v1/chat/completions` 多轮路由、LRU 淘汰、探活摘除/恢复、令牌桶限流、`Singleflight` 防击穿。

---

## 快速运行

### 1. 运行全套单元测试与本地 Mooncake Trace 对比
```bash
go test -v ./...
go run ./cmd/bench --compare-local --trace traces/sample_mooncake_trace.jsonl --concurrency 4 --slo-ttft 60ms
```

### 2. 在多卡 GPU 服务器上一键压测真实 vLLM（Round-Robin vs Prefix-Aware）
```bash
# 方式 A：脚本自动在 GPU 0,1 拉起两个 vLLM（开启 Automatic Prefix Caching）并完成双策略对比
MODEL=/path/to/Qwen2.5-7B-Instruct GPUS="0,1" bash scripts/bench_real_vllm.sh

# 方式 B：如果你已经手动起好了两台 vLLM（例如 8001, 8002），直接挂载压测
SKIP_START_VLLM=1 \
BACKENDS="http://127.0.0.1:8001,http://127.0.0.1:8002" \
MODEL="Qwen/Qwen2.5-7B-Instruct" \
bash scripts/bench_real_vllm.sh
```

### 3. Docker 构建与 K8s 部署
```bash
docker build -t llm-router:v1 .
kubectl apply -f deploy/k8s.yaml
```
