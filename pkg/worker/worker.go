package worker

import (
	"encoding/json"
	"fmt"
	"hash/fnv"
	"net/http"
	"sync"
	"sync/atomic"
	"time"
)

// CompletionRequest 模拟 OpenAI / vLLM 的推理请求体
type CompletionRequest struct {
	Prompt    string `json:"prompt"`
	MaxTokens int    `json:"max_tokens"`
}

// WorkerMetrics 暴露给网关（Router）的实时负载指标（兼容网关 KV 水位采集）
type WorkerMetrics struct {
	WorkerID      string  `json:"worker_id"`
	InFlight      int64   `json:"in_flight"`      // 当前正在处理的并发请求数
	TotalRequests int64   `json:"total_requests"` // 累计处理请求数
	CacheHits     int64   `json:"cache_hits"`     // 命中 Prefix Cache 的请求数
	CachedBlocks  int     `json:"cached_blocks"`  // 当前显存中缓存的块数
	KVCacheUsage  float64 `json:"kv_cache_usage"` // 模拟 GPU KV Cache 使用率 [0.0, 1.0]
	WaitingReqs   int64   `json:"waiting_reqs"`   // 模拟引擎排队等待数
}

// MockWorker 模拟一个真实的 vLLM/SGLang 推理节点
type MockWorker struct {
	ID        string
	BlockSize int // 每多少个字符算 1 个前缀缓存块（类比 PagedAttention 的 block_size）

	// 并发安全计数：atomic 不需要加锁，性能极高，适合记录实时并发数
	inFlight      atomic.Int64
	totalRequests atomic.Int64
	cacheHits     atomic.Int64

	// 模拟该节点显存里的 Prefix Cache（记录缓存过的链式前缀哈希）
	// map 在 Go 里并发读写会直接 panic，所以必须配一把互斥锁 sync.Mutex！
	mu          sync.Mutex
	prefixCache map[uint64]struct{}
}

// NewMockWorker 创建一个模拟推理节点
func NewMockWorker(id string) *MockWorker {
	return &MockWorker{
		ID:          id,
		BlockSize:   16,
		prefixCache: make(map[uint64]struct{}),
	}
}

// Handler 返回标准 http.Handler，方便直接挂到 http.ListenAndServe 或 httptest
func (w *MockWorker) Handler() http.Handler {
	mux := http.NewServeMux()
	mux.HandleFunc("POST /v1/completions", w.handleCompletions)
	mux.HandleFunc("POST /v1/chat/completions", w.handleCompletions)
	mux.HandleFunc("GET /metrics", w.handleMetrics)
	mux.HandleFunc("GET /health", func(rw http.ResponseWriter, r *http.Request) {
		rw.WriteHeader(http.StatusOK)
		_, _ = rw.Write([]byte(`{"status":"ok"}`))
	})
	return mux
}

// matchAndInsertPrefix 模拟节点的 Prefix Caching（链式哈希匹配 + 写入新块）
// 返回：命中的字符数 cachedChars，需要重算的字符数 uncachedChars
func (w *MockWorker) matchAndInsertPrefix(prompt string) (cachedChars int, uncachedChars int) {
	w.mu.Lock()
	defer w.mu.Unlock()

	numFullBlocks := len(prompt) / w.BlockSize
	var prevHash uint64 = 0
	cacheMiss := false

	for i := 0; i < numFullBlocks; i++ {
		chunk := prompt[i*w.BlockSize : (i+1)*w.BlockSize]
		h := chainHash(prevHash, chunk)
		prevHash = h

		if !cacheMiss {
			if _, ok := w.prefixCache[h]; ok {
				// 命中缓存！这一块 Prefill 直接跳过
				cachedChars += w.BlockSize
				continue
			}
			// 一旦某块没命中，后面的链式前缀也不可能命中
			cacheMiss = true
		}
		// 没命中 -> 算完后存入当前节点的 Prefix Cache
		w.prefixCache[h] = struct{}{}
	}

	uncachedChars = len(prompt) - cachedChars
	return cachedChars, uncachedChars
}

// chainHash 计算链式前缀哈希：Hash(上一块哈希, 当前块文本)
func chainHash(prev uint64, chunk string) uint64 {
	h := fnv.New64a()
	var buf [8]byte
	for i := 0; i < 8; i++ {
		buf[i] = byte(prev >> (i * 8))
	}
	_, _ = h.Write(buf[:])
	_, _ = h.Write([]byte(chunk))
	return h.Sum64()
}

// handleCompletions 处理推理请求（同时兼容 /v1/completions 与 /v1/chat/completions），并以 SSE 逐 token 返回
func (w *MockWorker) handleCompletions(rw http.ResponseWriter, r *http.Request) {
	var rawReq struct {
		Prompt    string `json:"prompt"`
		MaxTokens int    `json:"max_tokens"`
		Messages  []struct {
			Role    string `json:"role"`
			Content string `json:"content"`
		} `json:"messages"`
	}
	if err := json.NewDecoder(r.Body).Decode(&rawReq); err != nil {
		http.Error(rw, "invalid json body", http.StatusBadRequest)
		return
	}
	prompt := rawReq.Prompt
	if prompt == "" && len(rawReq.Messages) > 0 {
		for _, m := range rawReq.Messages {
			prompt += m.Role + ":" + m.Content + "\n"
		}
	}
	req := CompletionRequest{Prompt: prompt, MaxTokens: rawReq.MaxTokens}
	if req.MaxTokens <= 0 {
		req.MaxTokens = 10
	}

	// 进入请求：并发数 +1；函数退出时 defer 自动 -1（无论正常结束还是客户端断开）
	active := w.inFlight.Add(1)
	defer w.inFlight.Add(-1)
	w.totalRequests.Add(1)

	// 1. 查 Prefix Cache，算出有多少字符可以跳过计算
	cachedChars, uncachedChars := w.matchAndInsertPrefix(req.Prompt)
	if cachedChars > 0 {
		w.cacheHits.Add(1)
	}

	// 2. 模拟 Prefill 耗时（TTFT）：
	//    - 未命中部分：每 100 字符耗时 ~15ms（算力开销）
	//    - 排队拥堵惩罚：当前节点每多 1 个并发请求，额外增加 12ms 排队等待
	prefillMs := 2 + (uncachedChars*15)/100 + int(active-1)*12
	select {
	case <-time.After(time.Duration(prefillMs) * time.Millisecond):
	case <-r.Context().Done():
		return // 如果客户端中途取消请求，立刻退出不浪费资源
	}

	// 3. 设置 SSE（Server-Sent Events）响应头，实现流式打字机推送
	rw.Header().Set("Content-Type", "text/event-stream")
	rw.Header().Set("Cache-Control", "no-cache")
	rw.Header().Set("Connection", "keep-alive")
	rw.Header().Set("X-Worker-ID", w.ID)
	rw.Header().Set("X-Cache-Hit-Chars", fmt.Sprintf("%d", cachedChars))

	flusher, ok := rw.(http.Flusher)
	if !ok {
		http.Error(rw, "streaming unsupported", http.StatusInternalServerError)
		return
	}

	// 4. 模拟 Decode 阶段：逐字生成并立刻 Flush 推给客户端
	for i := 0; i < req.MaxTokens; i++ {
		if i > 0 {
			// 第 1 个 token 在 Prefill 结束时已吐出，后续每个 token 模拟 5ms TPOT
			select {
			case <-time.After(5 * time.Millisecond):
			case <-r.Context().Done():
				return
			}
		}
		// 标准 SSE 格式：每条消息以 "data: " 开头，以 "\n\n" 结尾
		_, _ = fmt.Fprintf(rw, "data: {\"worker\":\"%s\",\"token\":\"tok_%d\"}\n\n", w.ID, i)
		flusher.Flush() // 关键！不 Flush 数据会憋在缓冲区里，用户看不到打字机效果
	}

	// 结束标记（与 OpenAI / vLLM 流式协议完全一致）
	_, _ = fmt.Fprint(rw, "data: [DONE]\n\n")
	flusher.Flush()
}

// handleMetrics 返回节点当前实时负载与缓存统计
func (w *MockWorker) handleMetrics(rw http.ResponseWriter, r *http.Request) {
	w.mu.Lock()
	cachedBlocks := len(w.prefixCache)
	w.mu.Unlock()

	inFlight := w.inFlight.Load()
	kvUsage := float64(inFlight) * 0.12
	if kvUsage > 1.0 {
		kvUsage = 1.0
	}
	var waiting int64
	if inFlight > 4 {
		waiting = inFlight - 4
	}

	metrics := WorkerMetrics{
		WorkerID:      w.ID,
		InFlight:      inFlight,
		TotalRequests: w.totalRequests.Load(),
		CacheHits:     w.cacheHits.Load(),
		CachedBlocks:  cachedBlocks,
		KVCacheUsage:  kvUsage,
		WaitingReqs:   waiting,
	}
	rw.Header().Set("Content-Type", "application/json")
	_ = json.NewEncoder(rw).Encode(metrics)
}
