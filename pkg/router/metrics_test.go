package router

import (
	"bytes"
	"context"
	"encoding/json"
	"math"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"llm-router/pkg/worker"
)

func TestParsePrometheusMetrics_vLLM_And_SGLang(t *testing.T) {
	// 1. 真实 vLLM V1 Prometheus 暴露文本（带 labels 与注释）
	vllmV1 := `
# HELP vllm:kv_cache_usage_perc KV-cache usage. 1 means 100 percent usage.
# TYPE vllm:kv_cache_usage_perc gauge
vllm:kv_cache_usage_perc{engine="0",model_name="Qwen/Qwen2.5-7B-Instruct"} 0.875
# TYPE vllm:num_requests_running gauge
vllm:num_requests_running{engine="0",model_name="Qwen/Qwen2.5-7B-Instruct"} 14.0
# TYPE vllm:num_requests_waiting gauge
vllm:num_requests_waiting{engine="0",model_name="Qwen/Qwen2.5-7B-Instruct"} 6.0
`
	snap, ok := ParsePrometheusMetrics(strings.NewReader(vllmV1))
	if !ok || !snap.HasData {
		t.Fatalf("应成功解析 vLLM V1 Prometheus 指标")
	}
	if math.Abs(snap.KVCacheUsage-0.875) > 1e-6 || snap.RunningReqs != 14 || snap.WaitingReqs != 6 {
		t.Fatalf("vLLM V1 解析结果错误: %+v", snap)
	}

	// 2. 真实 vLLM V0（gpu_cache_usage_perc）
	vllmV0 := `
vllm:gpu_cache_usage_perc{model_name="Llama-3-8B"} 0.62
vllm:num_requests_running{model_name="Llama-3-8B"} 8
vllm:num_requests_waiting{model_name="Llama-3-8B"} 2
`
	snap0, ok := ParsePrometheusMetrics(strings.NewReader(vllmV0))
	if !ok || math.Abs(snap0.KVCacheUsage-0.62) > 1e-6 || snap0.RunningReqs != 8 || snap0.WaitingReqs != 2 {
		t.Fatalf("vLLM V0 解析结果错误: %+v", snap0)
	}

	// 3. 真实 SGLang Prometheus 暴露文本
	sglang := `
sglang:token_usage{model_name="Qwen2.5-7B"} 0.55
sglang:num_running_reqs{model_name="Qwen2.5-7B"} 12
sglang:num_queue_reqs{model_name="Qwen2.5-7B"} 3
`
	snapSG, ok := ParsePrometheusMetrics(strings.NewReader(sglang))
	if !ok || math.Abs(snapSG.KVCacheUsage-0.55) > 1e-6 || snapSG.RunningReqs != 12 || snapSG.WaitingReqs != 3 {
		t.Fatalf("SGLang 解析结果错误: %+v", snapSG)
	}
	t.Log("vLLM V0 / vLLM V1 / SGLang Prometheus 指标解析全部通过！")
}

func TestKVWatermarkRoutingAvoidanceAndOverloadShedding(t *testing.T) {
	backends := makeBackends(2)
	rt := NewPrefixAwareRouter(backends)
	rt.SetAdmissionPolicy(AdmissionPolicy{
		MaxKVCacheUsage:  0.90,
		MaxWaitingQueue:  16,
		RejectOnOverload: true,
	})

	sysPrompt := strings.Repeat("You are an AI Infra expert. ", 25)
	send := func(suffix string) *ttftRec {
		body, _ := json.Marshal(worker.CompletionRequest{Prompt: sysPrompt + suffix, MaxTokens: 2})
		req := httptest.NewRequest(http.MethodPost, "/v1/completions", bytes.NewReader(body))
		rec := &ttftRec{ResponseRecorder: httptest.NewRecorder(), start: time.Now()}
		rt.ServeHTTP(rec, req)
		return rec
	}

	// 1. 冷启动建立热缓存：落在 worker-0
	r1 := send("q1")
	if r1.Code != http.StatusOK || r1.Header().Get("X-Worker-ID") != "worker-0" {
		t.Fatalf("第 1 次应落在 worker-0，实际 code=%d worker=%s", r1.Code, r1.Header().Get("X-Worker-ID"))
	}

	// 2. 模拟 worker-0 GPU KV Cache 飙升至 93%（突破 90% 安全水位），worker-1 仅 20%
	//    即使 worker-0 有完整前缀缓存，网关也必须主动避让，把请求切给 worker-1 防抢占雪崩！
	backends[0].Metrics.Store(&BackendMetrics{KVCacheUsage: 0.93, RunningReqs: 12, WaitingReqs: 4, HasData: true})
	backends[1].Metrics.Store(&BackendMetrics{KVCacheUsage: 0.20, RunningReqs: 2, WaitingReqs: 0, HasData: true})

	r2 := send("q2")
	if r2.Code != http.StatusOK || r2.Header().Get("X-Worker-ID") != "worker-1" {
		t.Fatalf("worker-0 KV 水位超限后应避让到 worker-1，实际 code=%d worker=%s", r2.Code, r2.Header().Get("X-Worker-ID"))
	}
	t.Log("KV 水位避让验证通过：worker-0 KV=93% 突破安全水位，自动避让至 worker-1 (KV=20%)！")

	// 3. 模拟全集群 KV Cache 均突破 90% 安全水位 -> 触发过载准入保护，返回 429 保护存量 Decode SLO！
	backends[1].Metrics.Store(&BackendMetrics{KVCacheUsage: 0.95, RunningReqs: 16, WaitingReqs: 8, HasData: true})
	r3 := send("q3")
	if r3.Code != http.StatusTooManyRequests || r3.Header().Get("X-Overload-Reason") != "kv_cache_watermark" {
		t.Fatalf("全集群 KV 超水位时应返回 429 + X-Overload-Reason=kv_cache_watermark，实际 code=%d reason=%q",
			r3.Code, r3.Header().Get("X-Overload-Reason"))
	}
	t.Log("全集群 KV 过载保护验证通过：准确返回 429 Too Many Requests (kv_cache_watermark)！")
}

func TestChatCompletionsPrefixRouting(t *testing.T) {
	rt := NewPrefixAwareRouter(makeBackends(4))
	sysMsg := strings.Repeat("You are an AI Infra assistant helping optimize vLLM. ", 15)

	sendChat := func(userMsg string) *ttftRec {
		payload := map[string]any{
			"model":      "Qwen/Qwen2.5-7B-Instruct",
			"max_tokens": 2,
			"messages": []map[string]string{
				{"role": "system", "content": sysMsg},
				{"role": "user", "content": userMsg},
			},
		}
		body, _ := json.Marshal(payload)
		req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", bytes.NewReader(body))
		rec := &ttftRec{ResponseRecorder: httptest.NewRecorder(), start: time.Now()}
		rt.ServeHTTP(rec, req)
		return rec
	}

	r1 := sendChat("What is PagedAttention?")
	r2 := sendChat("What is Chunked Prefill?")
	if r1.Code != http.StatusOK || r2.Code != http.StatusOK {
		t.Fatalf("chat completions 请求失败: r1=%d r2=%d", r1.Code, r2.Code)
	}
	if r1.Header().Get("X-Worker-ID") != r2.Header().Get("X-Worker-ID") {
		t.Fatalf("共享相同 System Message 的多轮 chat 请求应路由到同一节点，实际 r1=%s r2=%s",
			r1.Header().Get("X-Worker-ID"), r2.Header().Get("X-Worker-ID"))
	}
	if r2.Header().Get("X-Cache-Hit-Chars") == "0" {
		t.Fatalf("第 2 轮 chat 请求应命中 Prefix Cache")
	}
	t.Logf("Chat Completions 多轮路由验证通过：均落在 %s，第 2 轮命中前缀 %s chars！",
		r2.Header().Get("X-Worker-ID"), r2.Header().Get("X-Cache-Hit-Chars"))
}

func TestScrapeMetricsOnceFromHTTPServer(t *testing.T) {
	// 模拟一台真实暴露 Prometheus /metrics 的 vLLM 实例
	vllmSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/metrics" {
			_, _ = w.Write([]byte("vllm:kv_cache_usage_perc{engine=\"0\"} 0.72\nvllm:num_requests_running 9\nvllm:num_requests_waiting 4\n"))
			return
		}
		w.WriteHeader(http.StatusOK)
	}))
	defer vllmSrv.Close()

	b, err := NewHTTPBackend("vllm-0", vllmSrv.URL, "/health")
	if err != nil {
		t.Fatalf("NewHTTPBackend failed: %v", err)
	}
	rt := NewPrefixAwareRouter([]*Backend{b})
	rt.ScrapeMetricsOnce(context.Background())

	snap := b.SnapshotMetrics()
	if !snap.HasData || math.Abs(snap.KVCacheUsage-0.72) > 1e-6 || snap.RunningReqs != 9 || snap.WaitingReqs != 4 {
		t.Fatalf("HTTP /metrics 抓取结果不符合预期: %+v", snap)
	}
	t.Logf("端到端 HTTP Prometheus /metrics 抓取验证通过: KV=%.0f%% Running=%d Waiting=%d",
		snap.KVCacheUsage*100, snap.RunningReqs, snap.WaitingReqs)
}
