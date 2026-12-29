package worker

import (
	"bufio"
	"bytes"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"
)

// ttftRecorder 包装 httptest.ResponseRecorder，在第一次收到 Flush() 时记录精确的 TTFT！
type ttftRecorder struct {
	*httptest.ResponseRecorder
	start time.Time
	ttft  time.Duration
}

func (r *ttftRecorder) Flush() {
	if r.ttft == 0 {
		r.ttft = time.Since(r.start)
	}
	r.ResponseRecorder.Flush()
}

// sendAndMeasureTTFT 通过纯内存调用 Handler，测量首字延迟 (TTFT) 和收到的 token 数量
func sendAndMeasureTTFT(t *testing.T, handler http.Handler, prompt string, maxTokens int) (ttft time.Duration, tokenCount int, hitHeader string) {
	t.Helper()
	body, _ := json.Marshal(CompletionRequest{Prompt: prompt, MaxTokens: maxTokens})
	req := httptest.NewRequest(http.MethodPost, "/v1/completions", bytes.NewReader(body))
	req.Header.Set("Content-Type", "application/json")

	rec := &ttftRecorder{
		ResponseRecorder: httptest.NewRecorder(),
		start:            time.Now(),
	}
	handler.ServeHTTP(rec, req)

	if rec.Code != http.StatusOK {
		t.Fatalf("期望状态码 200，实际 %d: %s", rec.Code, rec.Body.String())
	}

	hitHeader = rec.Header().Get("X-Cache-Hit-Chars")
	scanner := bufio.NewScanner(rec.Body)
	for scanner.Scan() {
		line := scanner.Text()
		if !strings.HasPrefix(line, "data: ") {
			continue
		}
		payload := strings.TrimPrefix(line, "data: ")
		if payload == "[DONE]" {
			break
		}
		tokenCount++
	}
	return rec.ttft, tokenCount, hitHeader
}

func TestMockWorkerPrefixCacheAndSSE(t *testing.T) {
	w := NewMockWorker("worker-1")
	handler := w.Handler()

	// 构造一段长 System Prompt（644 字符 = 40 个满块）
	systemPrompt := strings.Repeat("You are an AI Infra expert. ", 23)

	// 第 1 次请求（冷启动，无缓存）
	ttftCold, tokens1, hit1 := sendAndMeasureTTFT(t, handler, systemPrompt+"Question 1?", 5)
	// 第 2 次请求（共享同一个 System Prompt，命中 Prefix Cache！）
	ttftWarm, tokens2, hit2 := sendAndMeasureTTFT(t, handler, systemPrompt+"Question 2?", 5)

	t.Logf("第 1 次 (冷启动) -> TTFT: %v | tokens=%d | 命中字符=%s", ttftCold, tokens1, hit1)
	t.Logf("第 2 次 (热命中) -> TTFT: %v | tokens=%d | 命中字符=%s", ttftWarm, tokens2, hit2)

	if tokens1 != 5 || tokens2 != 5 {
		t.Fatalf("期望收到 5 个流式 token，实际收到 %d 和 %d", tokens1, tokens2)
	}
	if hit1 != "0" {
		t.Fatalf("冷启动不应该命中缓存，实际 hit=%s", hit1)
	}
	if hit2 == "0" {
		t.Fatalf("热请求应该命中 Prefix Cache，实际 hit=%s", hit2)
	}
	if ttftWarm >= ttftCold/2 {
		t.Fatalf("命中缓存后 TTFT 应大幅下降，实际冷=%v 热=%v", ttftCold, ttftWarm)
	}

	// 验证 /metrics 接口数据准确
	req := httptest.NewRequest(http.MethodGet, "/metrics", nil)
	rec := httptest.NewRecorder()
	handler.ServeHTTP(rec, req)

	var m WorkerMetrics
	if err := json.NewDecoder(rec.Body).Decode(&m); err != nil {
		t.Fatalf("解析 metrics 失败: %v", err)
	}
	t.Logf("节点指标 /metrics -> %+v", m)
	if m.TotalRequests != 2 || m.CacheHits != 1 || m.InFlight != 0 {
		t.Fatalf("指标异常: %+v", m)
	}
}
