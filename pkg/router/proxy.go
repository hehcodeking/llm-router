package router

import (
	"context"
	"fmt"
	"net/http"
	"net/http/httputil"
	"net/url"
	"strings"
	"time"
)

// NewHTTPBackend 将一个真实 HTTP 地址（如模拟节点或真实 vLLM / SGLang 实例）包装成 Backend。
// 核心细节：
//   1. FlushInterval = -1 确保 SSE 流式 token 零缓冲立刻透传给客户端；
//   2. 调优 http.Transport 连接池（MaxIdleConnsPerHost=256），消除 Go 默认 2 连接导致的高并发重建 TCP 瓶颈；
//   3. 自动挂载 /metrics 抓取器，兼容 vLLM (V0/V1) / SGLang Prometheus 指标及 MockWorker JSON 指标。
func NewHTTPBackend(id string, rawURL string, healthPath string) (*Backend, error) {
	parsed, err := url.Parse(strings.TrimSpace(rawURL))
	if err != nil || parsed.Scheme == "" || parsed.Host == "" {
		return nil, fmt.Errorf("invalid backend url %q: %w", rawURL, err)
	}
	if healthPath == "" {
		healthPath = "/metrics" // mock-worker 用 /metrics，真实 vLLM 也同时提供 /health 和 /metrics
	}

	transport := &http.Transport{
		MaxIdleConns:        512,
		MaxIdleConnsPerHost: 256,
		IdleConnTimeout:     90 * time.Second,
	}

	proxy := httputil.NewSingleHostReverseProxy(parsed)
	proxy.Transport = transport
	// 面试超高频细节：默认 ReverseProxy 会攒包缓冲，导致大模型 SSE 打字机失效；
	// 设为 -1 表示每收到后端一段流式数据立刻 Flush 给客户端，保证真实 TTFT！
	proxy.FlushInterval = -1

	baseURL := strings.TrimRight(parsed.String(), "/")
	healthURL := baseURL + healthPath
	metricsURL := baseURL + "/metrics"
	client := &http.Client{Transport: transport}

	b := NewBackend(id, proxy)
	b.HealthCheck = func(ctx context.Context) bool {
		req, err := http.NewRequestWithContext(ctx, http.MethodGet, healthURL, nil)
		if err != nil {
			return false
		}
		resp, err := client.Do(req)
		if err != nil {
			return false
		}
		_ = resp.Body.Close()
		return resp.StatusCode >= 200 && resp.StatusCode < 400
	}
	b.MetricsScraper = NewHTTPMetricsScraper(client, metricsURL)
	return b, nil
}
