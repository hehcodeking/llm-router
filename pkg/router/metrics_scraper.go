package router

import (
	"bufio"
	"context"
	"encoding/json"
	"io"
	"net/http"
	"strconv"
	"strings"
	"time"
)

// BackendMetrics 保存从真实推理引擎（vLLM / SGLang）或 MockWorker 抓取到的实时负载快照。
// 通过 Backend.Metrics (atomic.Pointer[BackendMetrics]) 做无锁 Copy-on-Write 读取，
// 保证高并发路由热路径零锁竞争！
type BackendMetrics struct {
	KVCacheUsage float64   // GPU KV Cache 使用率，范围 [0.0, 1.0]
	RunningReqs  int64     // 引擎内部正在 GPU 上执行的请求数
	WaitingReqs  int64     // 引擎内部正在排队等待 KV 块的请求数
	UpdatedAt    time.Time // 最近一次成功抓取时间
	HasData      bool      // 是否已成功抓取过至少一次有效指标
}

// ParsePrometheusMetrics 零第三方依赖解析 vLLM (V0/V1) 与 SGLang 的 Prometheus 文本格式指标。
//
// 兼容的关键指标名：
//   - vLLM V1: vllm:kv_cache_usage_perc / vllm:num_requests_running / vllm:num_requests_waiting
//   - vLLM V0: vllm:gpu_cache_usage_perc / vllm:num_requests_running / vllm:num_requests_waiting
//   - SGLang : sglang:token_usage / sglang:num_running_reqs / sglang:num_queue_reqs
//
// 示例输入行：
//   vllm:kv_cache_usage_perc{engine="0",model_name="Qwen/Qwen2.5-7B-Instruct"} 0.742
//   vllm:num_requests_waiting{engine="0"} 5.0
func ParsePrometheusMetrics(r io.Reader) (*BackendMetrics, bool) {
	snap := &BackendMetrics{UpdatedAt: time.Now()}
	scanner := bufio.NewScanner(r)
	// Prometheus 指标单行可能带较多 labels，调大 buffer 避免截断
	scanner.Buffer(make([]byte, 0, 16*1024), 256*1024)

	var (
		kvSum      float64
		kvCount    int
		runningSum float64
		waitingSum float64
		matched    bool
	)

	for scanner.Scan() {
		line := strings.TrimSpace(scanner.Text())
		if line == "" || strings.HasPrefix(line, "#") {
			continue
		}

		name, val, ok := parsePromLine(line)
		if !ok {
			continue
		}

		switch name {
		case "vllm:kv_cache_usage_perc", "vllm:gpu_cache_usage_perc", "sglang:token_usage":
			// 多 DP/Engine 实例可能在同一个 /metrics 输出多条带标签的指标，取均值
			kvSum += val
			kvCount++
			matched = true
		case "vllm:num_requests_running", "sglang:num_running_reqs":
			runningSum += val
			matched = true
		case "vllm:num_requests_waiting", "sglang:num_queue_reqs":
			waitingSum += val
			matched = true
		}
	}

	if !matched {
		return nil, false
	}
	if kvCount > 0 {
		kv := kvSum / float64(kvCount)
		if kv < 0 {
			kv = 0
		}
		if kv > 1 {
			kv = 1
		}
		snap.KVCacheUsage = kv
	}
	snap.RunningReqs = int64(runningSum + 0.5)
	snap.WaitingReqs = int64(waitingSum + 0.5)
	snap.HasData = true
	return snap, true
}

// parsePromLine 从单行 Prometheus 指标提取指标名和 float64 数值。
// 支持带标签（metric{k="v"} 1.23）和不带标签（metric 1.23 1700000000）两种格式。
func parsePromLine(line string) (string, float64, bool) {
	var name string
	var rest string

	if braceIdx := strings.IndexByte(line, '{'); braceIdx >= 0 {
		name = line[:braceIdx]
		closeIdx := strings.LastIndexByte(line, '}')
		if closeIdx < braceIdx {
			return "", 0, false
		}
		rest = strings.TrimSpace(line[closeIdx+1:])
	} else {
		fields := strings.Fields(line)
		if len(fields) < 2 {
			return "", 0, false
		}
		name = fields[0]
		rest = fields[1]
	}

	// rest 可能形如 "0.85" 或 "0.85 1700000000000"（带可选时间戳），只取第一个字段
	valFields := strings.Fields(rest)
	if len(valFields) == 0 {
		return "", 0, false
	}
	val, err := strconv.ParseFloat(valFields[0], 64)
	if err != nil {
		return "", 0, false
	}
	return name, val, true
}

// mockJSONMetrics 兼容本地 MockWorker 返回的 JSON 格式 /metrics
type mockJSONMetrics struct {
	InFlight     int64   `json:"in_flight"`
	KVCacheUsage float64 `json:"kv_cache_usage"`
	WaitingReqs  int64   `json:"waiting_reqs"`
}

// ParseWorkerMetrics 自动识别 Prometheus 文本格式（真实 vLLM / SGLang）或 JSON 格式（本地 MockWorker）。
func ParseWorkerMetrics(body []byte) (*BackendMetrics, bool) {
	trimmed := strings.TrimSpace(string(body))
	if trimmed == "" {
		return nil, false
	}
	if strings.HasPrefix(trimmed, "{") {
		var m mockJSONMetrics
		if err := json.Unmarshal([]byte(trimmed), &m); err != nil {
			return nil, false
		}
		return &BackendMetrics{
			KVCacheUsage: m.KVCacheUsage,
			RunningReqs:  m.InFlight,
			WaitingReqs:  m.WaitingReqs,
			UpdatedAt:    time.Now(),
			HasData:      true,
		}, true
	}
	return ParsePrometheusMetrics(strings.NewReader(trimmed))
}

// NewHTTPMetricsScraper 构造一个从指定 URL（如 http://host:8001/metrics）抓取指标的函数。
func NewHTTPMetricsScraper(client *http.Client, metricsURL string) func(ctx context.Context) (*BackendMetrics, error) {
	return func(ctx context.Context) (*BackendMetrics, error) {
		req, err := http.NewRequestWithContext(ctx, http.MethodGet, metricsURL, nil)
		if err != nil {
			return nil, err
		}
		resp, err := client.Do(req)
		if err != nil {
			return nil, err
		}
		defer resp.Body.Close()

		if resp.StatusCode < 200 || resp.StatusCode >= 300 {
			return nil, nil
		}
		body, err := io.ReadAll(io.LimitReader(resp.Body, 2<<20)) // 限制最大读取 2MB 防异常响应打爆内存
		if err != nil {
			return nil, err
		}
		snap, ok := ParseWorkerMetrics(body)
		if !ok {
			return nil, nil
		}
		return snap, nil
	}
}
