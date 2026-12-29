package router

import (
	"bytes"
	"context"
	"encoding/json"
	"io"
	"net/http"
	"strings"
	"sync/atomic"
)

// Backend 代表网关后面的一个推理节点（既可以是本地模拟节点，也可以是远程真实 vLLM / SGLang 的反向代理）
type Backend struct {
	ID             string
	Handler        http.Handler
	InFlight       atomic.Int64                                              // 网关视角下，发往该节点且尚未结束的实时并发请求数
	Healthy        atomic.Bool                                               // 节点健康状态（true=正常服务，false=故障已摘除）
	HealthCheck    func(ctx context.Context) bool                            // 可选探活函数，供后台健康检查协程定时调用
	Metrics        atomic.Pointer[BackendMetrics]                            // 无锁原子快照：后台定时从引擎 /metrics 抓取的真实 KV 水位与排队指标
	MetricsScraper func(ctx context.Context) (*BackendMetrics, error)        // 可选指标抓取函数
}

// SnapshotMetrics 无锁读取该节点最新的后端指标快照（如果尚未采集则返回零值 HasData=false）
func (b *Backend) SnapshotMetrics() BackendMetrics {
	if p := b.Metrics.Load(); p != nil {
		return *p
	}
	return BackendMetrics{}
}

// extractRoutingPrompt 同时兼容 OpenAI / vLLM / SGLang 的两种核心协议：
//   - POST /v1/completions      -> {"prompt": "..."}
//   - POST /v1/chat/completions -> {"messages": [{"role":"system","content":"..."}, ...]}
// 返回拼接后的前缀文本用于链式块哈希计算；如果 JSON 非法则返回 error。
func extractRoutingPrompt(rawBody []byte) (string, error) {
	var payload struct {
		Prompt   json.RawMessage `json:"prompt"`
		Messages []struct {
			Role    string          `json:"role"`
			Content json.RawMessage `json:"content"`
		} `json:"messages"`
	}
	if err := json.Unmarshal(rawBody, &payload); err != nil {
		return "", err
	}

	if len(payload.Prompt) > 0 && string(payload.Prompt) != "null" {
		var s string
		if err := json.Unmarshal(payload.Prompt, &s); err == nil {
			return s, nil
		}
		return string(payload.Prompt), nil
	}

	if len(payload.Messages) > 0 {
		var sb strings.Builder
		for _, m := range payload.Messages {
			sb.WriteString(m.Role)
			sb.WriteByte(':')
			var text string
			if err := json.Unmarshal(m.Content, &text); err == nil {
				sb.WriteString(text)
			} else {
				sb.Write(m.Content)
			}
			sb.WriteByte('\n')
		}
		return sb.String(), nil
	}
	return "", nil
}

// NewBackend 创建一个默认健康的后端节点
func NewBackend(id string, handler http.Handler) *Backend {
	b := &Backend{
		ID:      id,
		Handler: handler,
	}
	b.Healthy.Store(true)
	return b
}

// Router 大模型推理网关（轮询 Round-Robin 基线实现，用于压测对比）
type Router struct {
	backends []*Backend
	rrCursor atomic.Uint64
}

// NewRoundRobinRouter 创建一个最简单的轮询网关
func NewRoundRobinRouter(backends []*Backend) *Router {
	return &Router{
		backends: backends,
	}
}

// pickBackend 用轮询策略选出下一个健康节点
func (rt *Router) pickBackend(prompt string) *Backend {
	n := uint64(len(rt.backends))
	if n == 0 {
		return nil
	}
	for i := uint64(0); i < n; i++ {
		idx := (rt.rrCursor.Add(1) - 1) % n
		if rt.backends[idx].Healthy.Load() {
			return rt.backends[idx]
		}
	}
	return nil
}

// ServeHTTP 实现标准 http.Handler 接口：收到请求 -> 选节点 -> 透传流式响应
func (rt *Router) ServeHTTP(rw http.ResponseWriter, r *http.Request) {
	rawBody, err := io.ReadAll(r.Body)
	if err != nil {
		http.Error(rw, "failed to read body", http.StatusBadRequest)
		return
	}
	promptKey, err := extractRoutingPrompt(rawBody)
	if err != nil {
		http.Error(rw, "invalid json", http.StatusBadRequest)
		return
	}
	r.Body = io.NopCloser(bytes.NewReader(rawBody))

	target := rt.pickBackend(promptKey)
	if target == nil {
		http.Error(rw, "no healthy backend available", http.StatusServiceUnavailable)
		return
	}
	target.Handler.ServeHTTP(rw, r)
}
