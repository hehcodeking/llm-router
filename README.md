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

## 真实 GPU 多实例 vLLM 压测结果（`cache_salt` 严格冷启动隔离）

测试环境：**NVIDIA RTX PRO 5000 72GB Blackwell**，单卡同机部署 **2× `vLLM 0.36.0`（`Qwen2.5-7B-Instruct` BF16，`TRITON_ATTN`，单实例 13.9 GiB KV Cache / `max_model_len=8192`，开启 Automatic Prefix Caching）**；负载为 120 条请求 / 16 并发 / 8 共享前缀模板（~1.9K tokens 输入 + 64 tokens 输出），两轮通过 vLLM 原生 **`cache_salt`** 严格隔离冷启动缓存，结果经逐请求 JSON 与 vLLM Prometheus 计数器双口径交叉验算。

| 路由策略 | Avg TTFT | P95 TTFT | P99 TTFT | Avg ITL | SLO 达标率 (`TTFT≤500ms & ITL≤50ms`) | 输出吞吐 | 未命中 Prefill Token | vLLM 实测前缀命中率 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Round-Robin（传统轮询） | 302.3 ms | 1,660.7 ms | 1,902.6 ms | 30.8 ms | 86.7% (104/120) | 433.9 tok/s | 30,518 | 86.77% (14 次冷未命中) |
| Prefix-Aware（调优前 `wLoad=0.35`） | 374.0 ms | 1,696.0 ms | 1,697.0 ms | 29.0 ms | 70.0% (84/120) | 447.6 tok/s | 34,358 | 85.11% (16 次未命中) |
| **Prefix-Aware + KV 水位（调优后 `wLoad=0.05`）** | **248.7 ms (-17.7%)** | **1,440.5 ms (-13.3%)** | **1,443.4 ms (-24.1%)** | **29.6 ms (-3.7%)** | **88.3% (106/120)** | **457.6 tok/s (+5.5%)** | **19,254 (-36.9%)** | **91.65% (8 次，触及冷启动理论极限)** |

### 关键工程调优发现（实测驱动闭环）
1. **严格冷启动隔离**：首次测试发现连续跑两轮会导致第二轮吃到残留热缓存；引入 vLLM 原生 **`cache_salt`** 按轮次隔离后，彻底消除热缓存污染。
2. **定位稳态缓存误驱逐并校准权重**：在 `cache_salt` 隔离压测中发现原 `wInFlight=0.35` 过高——当两节点并发仅相差 3 个请求（`3×0.35=1.05 > 1.0`）时，路由放弃 1,900-token 缓存命中并把稳态请求踢到冷节点，引发 7 次额外冷 Prefill；结合 GPU 真实代价校准至 **`wInFlight=0.05`** 后，8 个模板**全部精准收敛为“1 次冷启动 + 14 次热命中”**（冷未命中 `16 → 8`，未命中 Prefill Token 降 **36.9%**），同时两节点 KV 水位保持 `3.32% vs 3.16%`（`4 vs 4` 并发）完全均衡。
3. **单测全覆盖**（`go test -v ./...` 11/11 全绿）：涵盖 `cache_salt` 与内容计时、vLLM V0/V1 & SGLang Prometheus 解析、KV=93% 避让、全集群超水位 `429` 准入保护、`/v1/chat/completions` 多轮路由、LRU 淘汰、探活摘除/恢复、令牌桶限流与 `Singleflight` 防击穿。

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
