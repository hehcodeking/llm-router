package router

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"sort"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"llm-router/pkg/worker"
)

type ttftRec struct {
	*httptest.ResponseRecorder
	start time.Time
	ttft  time.Duration
}

func (r *ttftRec) Flush() {
	if r.ttft == 0 {
		r.ttft = time.Since(r.start)
	}
	r.ResponseRecorder.Flush()
}

func makeBackends(n int) []*Backend {
	backends := make([]*Backend, 0, n)
	for i := 0; i < n; i++ {
		id := fmt.Sprintf("worker-%d", i)
		w := worker.NewMockWorker(id)
		backends = append(backends, NewBackend(id, w.Handler()))
	}
	return backends
}

func TestMultiTurnComparison(t *testing.T) {
	sysPrompt := strings.Repeat("You are an AI Infra expert. ", 23) // 644 chars

	t.Log("================ 1. 传统轮询 (Round-Robin) ================")
	rr := NewRoundRobinRouter(makeBackends(4))
	for round := 1; round <= 4; round++ {
		body, _ := json.Marshal(worker.CompletionRequest{
			Prompt:    fmt.Sprintf("%s Question %d?", sysPrompt, round),
			MaxTokens: 3,
		})
		req := httptest.NewRequest(http.MethodPost, "/v1/completions", bytes.NewReader(body))
		rec := &ttftRec{ResponseRecorder: httptest.NewRecorder(), start: time.Now()}
		rr.ServeHTTP(rec, req)
		t.Logf("第 %d 轮 -> [%s] | 命中字符=%3s | TTFT=%v",
			round, rec.Header().Get("X-Worker-ID"), rec.Header().Get("X-Cache-Hit-Chars"), rec.ttft)
	}

	t.Log("================ 2. 你写的 Prefix-Aware 网关 ================")
	pa := NewPrefixAwareRouter(makeBackends(4))
	var warmTTFTs []time.Duration
	for round := 1; round <= 4; round++ {
		body, _ := json.Marshal(worker.CompletionRequest{
			Prompt:    fmt.Sprintf("%s Question %d?", sysPrompt, round),
			MaxTokens: 3,
		})
		req := httptest.NewRequest(http.MethodPost, "/v1/completions", bytes.NewReader(body))
		rec := &ttftRec{ResponseRecorder: httptest.NewRecorder(), start: time.Now()}
		pa.ServeHTTP(rec, req)
		t.Logf("第 %d 轮 -> [%s] | 命中字符=%3s | TTFT=%v",
			round, rec.Header().Get("X-Worker-ID"), rec.Header().Get("X-Cache-Hit-Chars"), rec.ttft)
		if round >= 2 {
			warmTTFTs = append(warmTTFTs, rec.ttft)
			if rec.Header().Get("X-Cache-Hit-Chars") == "0" {
				t.Fatalf("第 %d 轮应该命中 Prefix Cache！", round)
			}
		}
	}
	if len(warmTTFTs) != 3 {
		t.Fatalf("缺少热轮次统计")
	}
}

type benchStats struct {
	avgTTFT     time.Duration
	p95TTFT     time.Duration
	hitRate     float64
	workerDist  map[string]int
}

func runConcurrentBench(handler http.Handler, prompts []string, concurrency int) benchStats {
	var (
		mu         sync.Mutex
		wg         sync.WaitGroup
		ttfts      = make([]time.Duration, 0, len(prompts))
		cacheHits  = 0
		workerDist = make(map[string]int)
		sem        = make(chan struct{}, concurrency) // 控制最大并发度的信号量 channel！
	)

	for _, p := range prompts {
		wg.Add(1)
		sem <- struct{}{}
		go func(prompt string) {
			defer wg.Done()
			defer func() { <-sem }()

			body, _ := json.Marshal(worker.CompletionRequest{Prompt: prompt, MaxTokens: 5})
			req := httptest.NewRequest(http.MethodPost, "/v1/completions", bytes.NewReader(body))
			rec := &ttftRec{ResponseRecorder: httptest.NewRecorder(), start: time.Now()}
			handler.ServeHTTP(rec, req)

			mu.Lock()
			ttfts = append(ttfts, rec.ttft)
			if rec.Header().Get("X-Cache-Hit-Chars") != "0" {
				cacheHits++
			}
			workerDist[rec.Header().Get("X-Worker-ID")]++
			mu.Unlock()
		}(p)
	}
	wg.Wait()

	sort.Slice(ttfts, func(i, j int) bool { return ttfts[i] < ttfts[j] })
	var sum time.Duration
	for _, d := range ttfts {
		sum += d
	}
	p95Idx := int(float64(len(ttfts)-1) * 0.95)
	return benchStats{
		avgTTFT:    sum / time.Duration(len(ttfts)),
		p95TTFT:    ttfts[p95Idx],
		hitRate:    float64(cacheHits) / float64(len(prompts)) * 100.0,
		workerDist: workerDist,
	}
}

func TestConcurrentBenchmark_RR_vs_PrefixAware(t *testing.T) {
	// 模拟真实线上混合流量：10 个不同业务的 System Prompt，乱序到达，共发 60 个请求（最大并发 8）
	templates := make([]string, 10)
	for i := 0; i < 10; i++ {
		templates[i] = strings.Repeat(fmt.Sprintf("[System-Agent-%02d] You are a helpful assistant. ", i), 16)
	}
	// 用确定性乱序（避免 i%4 巧合对齐 4 个节点）
	prompts := make([]string, 0, 60)
	for i := 0; i < 60; i++ {
		tplIdx := (i*7 + 3) % len(templates)
		prompts = append(prompts, fmt.Sprintf("%s UserQuery #%d", templates[tplIdx], i))
	}

	rrStats := runConcurrentBench(NewRoundRobinRouter(makeBackends(4)), prompts, 8)
	paStats := runConcurrentBench(NewPrefixAwareRouter(makeBackends(4)), prompts, 8)

	t.Log("==================================================================")
	t.Log("60 请求 / 8 并发 / 4 节点 压测成绩单（Round-Robin vs 你的 Prefix-Aware）")
	t.Log("==================================================================")
	t.Logf("[Round-Robin ] Avg TTFT: %8v | P95 TTFT: %8v | 缓存命中率: %5.1f%% | 节点分布: %v",
		rrStats.avgTTFT.Round(time.Millisecond), rrStats.p95TTFT.Round(time.Millisecond), rrStats.hitRate, rrStats.workerDist)
	t.Logf("[Prefix-Aware] Avg TTFT: %8v | P95 TTFT: %8v | 缓存命中率: %5.1f%% | 节点分布: %v",
		paStats.avgTTFT.Round(time.Millisecond), paStats.p95TTFT.Round(time.Millisecond), paStats.hitRate, paStats.workerDist)
	t.Log("==================================================================")

	if paStats.avgTTFT >= rrStats.avgTTFT {
		t.Fatalf("期望 Prefix-Aware 平均 TTFT 更低，实际 PA=%v, RR=%v", paStats.avgTTFT, rrStats.avgTTFT)
	}
}

func TestLRUPrefixCacheEviction(t *testing.T) {
	cache := NewLRUPrefixCache(2)
	cache.Add(100, "worker-0")
	cache.Add(200, "worker-1")
	// 访问 100，让 100 变最新，200 变最老
	if _, ok := cache.Get(100); !ok {
		t.Fatalf("100 应该命中")
	}
	// 插入第 3 个块 300 -> 超过容量 2，必须淘汰最老的 200，保留 100 和 300！
	cache.Add(300, "worker-2")

	if cache.Len() != 2 {
		t.Fatalf("期望容量严格限制为 2，实际 %d", cache.Len())
	}
	if _, ok := cache.Get(200); ok {
		t.Fatalf("最老的 200 应该已被淘汰！")
	}
	if _, ok := cache.Get(100); !ok {
		t.Fatalf("刚被访问过的 100 不应该被淘汰！")
	}
	if _, ok := cache.Get(300); !ok {
		t.Fatalf("新插入的 300 应该存在！")
	}
	t.Log("LRU 缓存容量上限与淘汰顺序验证通过（零内存泄漏）！")
}

func TestHealthCheckAndFailover(t *testing.T) {
	backends := makeBackends(2)
	var w0Alive atomic.Bool
	w0Alive.Store(true)
	backends[0].HealthCheck = func(ctx context.Context) bool { return w0Alive.Load() }
	backends[1].HealthCheck = func(ctx context.Context) bool { return true }

	rt := NewPrefixAwareRouter(backends)
	sysPrompt := strings.Repeat("You are an AI Infra expert. ", 23)

	send := func() *ttftRec {
		body, _ := json.Marshal(worker.CompletionRequest{Prompt: sysPrompt + "hi", MaxTokens: 2})
		req := httptest.NewRequest(http.MethodPost, "/v1/completions", bytes.NewReader(body))
		rec := &ttftRec{ResponseRecorder: httptest.NewRecorder(), start: time.Now()}
		rt.ServeHTTP(rec, req)
		return rec
	}

	// 1. 正常状态：第 1 次落在 worker-0（建立热缓存）
	r1 := send()
	if r1.Code != http.StatusOK || r1.Header().Get("X-Worker-ID") != "worker-0" {
		t.Fatalf("期望落在 worker-0，实际 code=%d worker=%s", r1.Code, r1.Header().Get("X-Worker-ID"))
	}

	// 2. 模拟 worker-0 突然宕机 -> 探活立刻摘除，流量无缝切到 worker-1！
	w0Alive.Store(false)
	rt.CheckHealthOnce(context.Background())

	r2 := send()
	if r2.Code != http.StatusOK || r2.Header().Get("X-Worker-ID") != "worker-1" {
		t.Fatalf("worker-0 宕机后应自动切流到 worker-1，实际 code=%d worker=%s", r2.Code, r2.Header().Get("X-Worker-ID"))
	}
	t.Log("故障摘除验证通过：worker-0 宕机后，流量自动切至 worker-1！")

	// 3. 模拟全部节点宕机 -> 返回 503 Service Unavailable
	backends[1].Healthy.Store(false)
	r3 := send()
	if r3.Code != http.StatusServiceUnavailable {
		t.Fatalf("全部节点不可用时应返回 503，实际 %d", r3.Code)
	}
	t.Log("全节点故障兜底验证通过：正确返回 503 Service Unavailable！")

	// 4. 模拟 worker-0 恢复 -> 探活自动重新上线！
	w0Alive.Store(true)
	rt.CheckHealthOnce(context.Background())
	r4 := send()
	if r4.Code != http.StatusOK || r4.Header().Get("X-Worker-ID") != "worker-0" {
		t.Fatalf("worker-0 恢复后应自动重新接流，实际 code=%d worker=%s", r4.Code, r4.Header().Get("X-Worker-ID"))
	}
	t.Log("节点恢复验证通过：worker-0 探活通过后自动重新接流！")
}

func TestTokenBucketRateLimiter(t *testing.T) {
	rt := NewPrefixAwareRouter(makeBackends(2))
	// 桶容量=3（最多允许瞬间并发 3 个请求），补充速率=20/秒（每 50ms 补 1 个令牌）
	rt.SetRateLimit(3, 20)

	// 1. 瞬间并发打入 5 个请求：必须严格放行 3 个 (200)，拦截 2 个 (429)！
	var (
		wg       sync.WaitGroup
		okCount  atomic.Int64
		limCount atomic.Int64
	)
	for i := 0; i < 5; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			body, _ := json.Marshal(worker.CompletionRequest{Prompt: "hello", MaxTokens: 1})
			req := httptest.NewRequest(http.MethodPost, "/v1/completions", bytes.NewReader(body))
			rec := &ttftRec{ResponseRecorder: httptest.NewRecorder(), start: time.Now()}
			rt.ServeHTTP(rec, req)
			switch rec.Code {
			case http.StatusOK:
				okCount.Add(1)
			case http.StatusTooManyRequests:
				limCount.Add(1)
			}
		}()
	}
	wg.Wait()

	if okCount.Load() != 3 || limCount.Load() != 2 {
		t.Fatalf("期望 3 个通过、2 个触发 429 限流，实际 ok=%d, 429=%d", okCount.Load(), limCount.Load())
	}
	t.Logf("瞬时突发限流验证通过：5 并发 -> 3 个放行 (200)，2 个精准拦截 (429)！")

	// 2. 等待 120ms（按 20/s 约补充 2 个令牌），再次发请求应恢复放行！
	time.Sleep(120 * time.Millisecond)
	body, _ := json.Marshal(worker.CompletionRequest{Prompt: "hello again", MaxTokens: 1})
	req := httptest.NewRequest(http.MethodPost, "/v1/completions", bytes.NewReader(body))
	rec := &ttftRec{ResponseRecorder: httptest.NewRecorder(), start: time.Now()}
	rt.ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("等待令牌补充后应恢复放行 (200)，实际 %d", rec.Code)
	}
	t.Log("令牌桶时间流逝自动回血验证通过！")
}

func TestSingleflight(t *testing.T) {
	var (
		g         SingleflightGroup
		execCount atomic.Int64
		wg        sync.WaitGroup
	)

	const concurrency = 100
	results := make([]string, concurrency)

	// 1. 100 个并发 goroutine 同时请求同一个热点 key
	for i := 0; i < concurrency; i++ {
		wg.Add(1)
		go func(idx int) {
			defer wg.Done()
			val, err := g.Do("hot-prompt-key", func() (any, error) {
				execCount.Add(1)
				time.Sleep(50 * time.Millisecond) // 模拟回源/推理耗时
				return "cached-answer-v1", nil
			})
			if err != nil {
				t.Errorf("unexpected err: %v", err)
				return
			}
			results[idx] = val.(string)
		}(i)
	}
	wg.Wait()

	if got := execCount.Load(); got != 1 {
		t.Fatalf("期望 fn 只被执行 1 次，实际执行了 %d 次", got)
	}
	for i, r := range results {
		if r != "cached-answer-v1" {
			t.Fatalf("第 %d 个请求拿到的结果不对: %q", i, r)
		}
	}
	t.Logf("Singleflight 第一轮验证通过：%d 个并发请求合并为 %d 次回源，全部拿到一致结果！", concurrency, execCount.Load())

	// 2. 第一轮结束后 key 已被删除，再来一次请求应该重新执行 fn（验证不是永久缓存）
	val, err := g.Do("hot-prompt-key", func() (any, error) {
		execCount.Add(1)
		return "fresh-answer-v2", nil
	})
	if err != nil || val.(string) != "fresh-answer-v2" || execCount.Load() != 2 {
		t.Fatalf("第二轮请求应重新执行 fn：val=%v err=%v execCount=%d", val, err, execCount.Load())
	}
	t.Log("Singleflight 清理逻辑验证通过：飞行结束后新请求会正常重新执行！")
}
