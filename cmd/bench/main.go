package main

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"log"
	"net/http"
	"net/http/httptest"
	"os"
	"sort"
	"strconv"
	"strings"
	"sync"
	"time"

	"llm-router/pkg/router"
	"llm-router/pkg/worker"
)

// TraceItem 统一抽象压测轨迹中的单条请求。
// 兼容 Mooncake FAST'25 Trace 格式（hash_ids / input_length / output_length）与自定义 Prompt JSONL。
type TraceItem struct {
	TimestampMs int64  // 相对到达时间（毫秒）
	Prompt      string // 构造好的输入文本（相同 hash_ids 会映射为严格一致的文本块，确保 vLLM Prefix Cache 可复用）
	MaxTokens   int    // 目标输出 token 数
	CacheSalt   string // vLLM 从首个 KV 块开始隔离，不改变提示词和分词长度
}

// mooncakeRecord 对应开源 Mooncake Trace JSONL 单行字段
type mooncakeRecord struct {
	Timestamp    int64  `json:"timestamp"`
	InputLength  int    `json:"input_length"`
	OutputLength int    `json:"output_length"`
	HashIDs      []int  `json:"hash_ids"`
	Prompt       string `json:"prompt"`
	MaxTokens    int    `json:"max_tokens"`
}

// reqResult 单条请求的端到端性能埋点结果
type reqResult struct {
	StatusCode     int
	Err            error
	TTFT           time.Duration
	ITLs           []time.Duration // 每个生成 token 之间的真实间隔（Inter-Token Latency）
	E2E            time.Duration
	OutputTokens   int
	PromptTokens   int
	CachedTokens   int
	WorkerID       string
	CacheHitChars  int
	PromptChars    int
	OverloadReason string
}

// Summary 完整 AI Infra 压测成绩单（对标工业界 Goodput / P95 / P99 指标体系）
type Summary struct {
	Label            string
	TotalReqs        int
	SuccessReqs      int
	Rejected429      int
	ErrorReqs        int
	TotalDuration    time.Duration
	AvgTTFT          time.Duration
	P50TTFT          time.Duration
	P95TTFT          time.Duration
	P99TTFT          time.Duration
	AvgITL           time.Duration
	P95ITL           time.Duration
	P99ITL           time.Duration
	SLOAttainmentPct float64 // Goodput 达标率：同时满足 TTFT<=sloTTFT 且单请求平均 ITL<=sloITL 的比例
	OutputTokPerSec  float64
	OutputTokens     int
	PromptTokens     int
	CachedTokens     int
	SLOMet           int
	CacheHitRatePct  float64
	SavedPrefillChar int64
	WorkerDist       map[string]int
}

func main() {
	compareLocal := flag.Bool("compare-local", false, "在本地起 4 个 MockWorker，一键对比 Round-Robin vs Prefix-Aware + KV 水位感知的 Trace 回放成绩单")
	target := flag.String("target", "http://127.0.0.1:8000", "目标推理网关或 vLLM 实例地址")
	endpoint := flag.String("endpoint", "/v1/completions", "接口路径（/v1/completions 或 /v1/chat/completions）")
	model := flag.String("model", "Qwen/Qwen2.5-7B-Instruct", "真实 vLLM/SGLang 压测时使用的模型名")
	traceFile := flag.String("trace", "", "可选：Mooncake Trace 或自定义 JSONL 文件路径（留空则使用内置多轮+共享前缀+长短混合轨迹）")
	numReqs := flag.Int("requests", 120, "内置合成轨迹的请求总数（仅当 --trace 为空时生效）")
	prefixScale := flag.Int("prefix-scale", 1, "共享前缀长度倍增系数（本地 mock 用 1；真卡 vLLM 建议设为 6~10 构造 ~2K token 长前缀）")
	outputTokens := flag.Int("output-tokens", 0, "可选：覆盖所有请求的输出 token 数（0 表示沿用轨迹配置；真卡 vLLM 建议 32~64）")
	promptSalt := flag.String("prompt-salt", "", "本轮共用的 vLLM cache_salt，留空不传")
	resultsFile := flag.String("results", "", "可选：保存本轮耗时和逐请求数据的 JSON 文件（时间单位为纳秒）")
	concurrency := flag.Int("concurrency", 12, "最大并发请求数")
	sloTTFT := flag.Duration("slo-ttft", 120*time.Millisecond, "TTFT SLO 达标红线（真实 7B 模型可设为 500ms~1s）")
	sloITL := flag.Duration("slo-itl", 30*time.Millisecond, "ITL/TPOT SLO 达标红线（真实 7B 模型可设为 50ms）")
	flag.Parse()

	if *prefixScale < 1 {
		*prefixScale = 1
	}

	var (
		items []TraceItem
		err   error
	)
	if *traceFile != "" {
		items, err = loadTraceFile(*traceFile, *prefixScale)
		if err != nil {
			log.Fatalf("加载轨迹文件失败: %v", err)
		}
		fmt.Printf("[Bench] 已加载真实轨迹文件 %s，共 %d 条请求 (prefix-scale=%d)\n", *traceFile, len(items), *prefixScale)
	} else {
		items = generateMooncakeLikeTrace(*numReqs, *prefixScale)
		fmt.Printf("[Bench] 使用内置 Mooncake 风格混合轨迹（多轮对话 + RAG 共享前缀 + 长短混合），共 %d 条请求，并发=%d，prefix-scale=%d\n",
			len(items), *concurrency, *prefixScale)
	}
	for i := range items {
		items[i].CacheSalt = *promptSalt
		if *outputTokens > 0 {
			items[i].MaxTokens = *outputTokens
		}
	}
	if *promptSalt != "" {
		fmt.Printf("[Bench] cache_salt=%q\n", *promptSalt)
	}

	if *compareLocal {
		runLocalComparison(items, *concurrency, *sloTTFT, *sloITL)
		return
	}

	summary := runBenchmark("Target ("+*target+")", *target, *endpoint, *model, items, *concurrency, *sloTTFT, *sloITL, *resultsFile)
	printSummary(summary, *sloTTFT, *sloITL)
}

// runLocalComparison 在本机启动 4 个真实 HTTP MockWorker，公平对比 Round-Robin 与 Prefix-Aware+KV水位网关。
func runLocalComparison(items []TraceItem, concurrency int, sloTTFT, sloITL time.Duration) {
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()

	makeCluster := func(usePrefixAware bool) (*httptest.Server, func()) {
		workerSrvs := make([]*httptest.Server, 4)
		backends := make([]*router.Backend, 4)
		for i := 0; i < 4; i++ {
			id := fmt.Sprintf("worker-%d", i)
			w := worker.NewMockWorker(id)
			srv := httptest.NewServer(w.Handler())
			workerSrvs[i] = srv

			b, err := router.NewHTTPBackend(id, srv.URL, "/health")
			if err != nil {
				log.Fatal(err)
			}
			backends[i] = b
		}

		var handler http.Handler
		if usePrefixAware {
			pa := router.NewPrefixAwareRouter(backends)
			pa.StartMetricsScrape(ctx, 100*time.Millisecond)
			handler = pa
		} else {
			handler = router.NewRoundRobinRouter(backends)
		}
		gw := httptest.NewServer(handler)
		cleanup := func() {
			gw.Close()
			for _, s := range workerSrvs {
				s.Close()
			}
		}
		return gw, cleanup
	}

	rrGW, rrClean := makeCluster(false)
	defer rrClean()
	rrSum := runBenchmark("Round-Robin (基线)", rrGW.URL, "/v1/completions", "mock", items, concurrency, sloTTFT, sloITL, "")

	paGW, paClean := makeCluster(true)
	defer paClean()
	paSum := runBenchmark("Prefix-Aware + KV水位", paGW.URL, "/v1/completions", "mock", items, concurrency, sloTTFT, sloITL, "")

	fmt.Println()
	fmt.Println("==========================================================================================")
	fmt.Printf("  Trace 回放压测对比成绩单（%d 条请求 / %d 并发 / 4 节点 | SLO: TTFT<=%v, ITL<=%v）\n",
		len(items), concurrency, sloTTFT, sloITL)
	fmt.Println("==========================================================================================")
	printSummary(rrSum, sloTTFT, sloITL)
	printSummary(paSum, sloTTFT, sloITL)

	if rrSum.P95TTFT > 0 && rrSum.AvgTTFT > 0 {
		avgDrop := (1.0 - float64(paSum.AvgTTFT)/float64(rrSum.AvgTTFT)) * 100
		p95Drop := (1.0 - float64(paSum.P95TTFT)/float64(rrSum.P95TTFT)) * 100
		sloGain := paSum.SLOAttainmentPct - rrSum.SLOAttainmentPct
		fmt.Println("------------------------------------------------------------------------------------------")
		fmt.Printf("  [优化收益汇总] Avg TTFT 降低: %+.1f%% | P95 TTFT 降低: %+.1f%% | SLO 达标率提升: %+.1f pp | 累计节省 Prefill 字符: %d\n",
			avgDrop, p95Drop, sloGain, paSum.SavedPrefillChar-rrSum.SavedPrefillChar)
		fmt.Println("==========================================================================================")
	}
}

func runBenchmark(label, baseURL, endpoint, model string, items []TraceItem, concurrency int, sloTTFT, sloITL time.Duration, resultsFile string) Summary {
	client := &http.Client{
		Transport: &http.Transport{
			MaxIdleConns:        512,
			MaxIdleConnsPerHost: 256,
			IdleConnTimeout:     60 * time.Second,
		},
		Timeout: 120 * time.Second,
	}

	fullURL := strings.TrimRight(baseURL, "/") + endpoint
	results := make([]reqResult, len(items))
	sem := make(chan struct{}, concurrency)
	var wg sync.WaitGroup

	benchStart := time.Now()
	for i, item := range items {
		wg.Add(1)
		sem <- struct{}{}
		go func(idx int, it TraceItem) {
			defer wg.Done()
			defer func() { <-sem }()
			results[idx] = sendStreamingRequest(client, fullURL, endpoint, model, it)
		}(i, item)
	}
	wg.Wait()
	totalDur := time.Since(benchStart)

	summary := aggregate(label, results, totalDur, sloTTFT, sloITL)
	if resultsFile != "" {
		report := map[string]any{"summary": summary, "requests": results, "slo_ttft_ns": sloTTFT, "slo_itl_ns": sloITL}
		if len(items) > 0 {
			report["cache_salt"] = items[0].CacheSalt
		}
		data, err := json.Marshal(report)
		if err != nil {
			log.Fatal(err)
		}
		if err := os.WriteFile(resultsFile, data, 0644); err != nil {
			log.Fatal(err)
		}
	}
	return summary
}

func sendStreamingRequest(client *http.Client, fullURL, endpoint, model string, item TraceItem) reqResult {
	payload := map[string]any{"model": model, "max_tokens": item.MaxTokens, "stream": true}
	if item.CacheSalt != "" {
		payload["cache_salt"] = item.CacheSalt
		payload["stream_options"] = map[string]bool{"include_usage": true}
	}
	if strings.Contains(endpoint, "/chat/completions") {
		payload["messages"] = []map[string]string{
			{"role": "user", "content": item.Prompt},
		}
	} else {
		payload["prompt"] = item.Prompt
	}
	bodyBytes, _ := json.Marshal(payload)

	start := time.Now()
	req, err := http.NewRequest(http.MethodPost, fullURL, bytes.NewReader(bodyBytes))
	if err != nil {
		return reqResult{Err: err, PromptChars: len(item.Prompt)}
	}
	req.Header.Set("Content-Type", "application/json")

	resp, err := client.Do(req)
	if err != nil {
		return reqResult{Err: err, PromptChars: len(item.Prompt)}
	}
	defer resp.Body.Close()

	res := reqResult{
		StatusCode:     resp.StatusCode,
		WorkerID:       resp.Header.Get("X-Worker-ID"),
		OverloadReason: resp.Header.Get("X-Overload-Reason"),
		PromptChars:    len(item.Prompt),
	}
	if hitStr := resp.Header.Get("X-Cache-Hit-Chars"); hitStr != "" {
		res.CacheHitChars, _ = strconv.Atoi(hitStr)
	}
	if resp.StatusCode != http.StatusOK {
		_, _ = io.Copy(io.Discard, resp.Body)
		res.E2E = time.Since(start)
		return res
	}

	// 仅按有内容的 SSE 分片计时。输出 token 数优先使用服务端 usage。
	scanner := bufio.NewScanner(resp.Body)
	scanner.Buffer(make([]byte, 0, 16*1024), 512*1024)
	var prevTokTime time.Time
	done := false
	var usage *streamUsage
	for scanner.Scan() {
		line := strings.TrimSpace(scanner.Text())
		if !strings.HasPrefix(line, "data:") {
			continue
		}
		data := strings.TrimSpace(strings.TrimPrefix(line, "data:"))
		if data == "[DONE]" {
			done = true
			break
		}
		if data == "" {
			continue
		}
		now := time.Now()
		var chunk streamChunk
		if err := json.Unmarshal([]byte(data), &chunk); err != nil {
			res.Err = err
			return res
		}
		if len(chunk.Error) > 0 && string(chunk.Error) != "null" {
			res.Err = fmt.Errorf("SSE error: %s", chunk.Error)
			return res
		}
		if chunk.Usage != nil {
			usage = chunk.Usage
		}
		if !chunk.hasContent() {
			continue
		}
		res.OutputTokens++
		if res.TTFT == 0 {
			res.TTFT = now.Sub(start)
		} else {
			res.ITLs = append(res.ITLs, now.Sub(prevTokTime))
		}
		prevTokTime = now
	}
	res.E2E = time.Since(start)
	if err := scanner.Err(); err != nil {
		res.Err = err
	} else if !done || res.OutputTokens == 0 {
		res.Err = fmt.Errorf("SSE 流无内容或提前结束")
	}
	if usage != nil {
		res.OutputTokens = usage.CompletionTokens
		res.PromptTokens = usage.PromptTokens
		res.CachedTokens = usage.Details.CachedTokens
	}
	return res
}

type streamUsage struct {
	PromptTokens     int `json:"prompt_tokens"`
	CompletionTokens int `json:"completion_tokens"`
	Details          struct {
		CachedTokens int `json:"cached_tokens"`
	} `json:"prompt_tokens_details"`
}

type streamChunk struct {
	Token   string          `json:"token"` // MockWorker
	Error   json.RawMessage `json:"error"`
	Usage   *streamUsage    `json:"usage"`
	Choices []struct {
		Text  string `json:"text"`
		Delta struct {
			Content   string `json:"content"`
			Reasoning string `json:"reasoning"`
		} `json:"delta"`
	} `json:"choices"`
}

func (c streamChunk) hasContent() bool {
	if c.Token != "" {
		return true
	}
	for _, ch := range c.Choices {
		if ch.Text != "" || ch.Delta.Content != "" || ch.Delta.Reasoning != "" {
			return true
		}
	}
	return false
}

func aggregate(label string, results []reqResult, totalDur time.Duration, sloTTFT, sloITL time.Duration) Summary {
	s := Summary{
		Label:         label,
		TotalReqs:     len(results),
		TotalDuration: totalDur,
		WorkerDist:    make(map[string]int),
	}

	var (
		ttfts       []time.Duration
		allITLs     []time.Duration
		cacheHits   int
		sloMetCount int
		ttftSum     time.Duration
		itlSum      time.Duration
	)

	for _, r := range results {
		if r.Err != nil {
			s.ErrorReqs++
			continue
		}
		if r.StatusCode == http.StatusTooManyRequests {
			s.Rejected429++
			continue
		}
		if r.StatusCode != http.StatusOK {
			s.ErrorReqs++
			continue
		}
		s.SuccessReqs++
		ttfts = append(ttfts, r.TTFT)
		ttftSum += r.TTFT
		s.OutputTokens += r.OutputTokens
		s.PromptTokens += r.PromptTokens
		s.CachedTokens += r.CachedTokens
		if r.WorkerID != "" {
			s.WorkerDist[r.WorkerID]++
		}
		if r.CacheHitChars > 0 {
			cacheHits++
			s.SavedPrefillChar += int64(r.CacheHitChars)
		}

		var reqITLSum time.Duration
		for _, itl := range r.ITLs {
			allITLs = append(allITLs, itl)
			itlSum += itl
			reqITLSum += itl
		}
		reqAvgITL := time.Duration(0)
		if len(r.ITLs) > 0 {
			reqAvgITL = reqITLSum / time.Duration(len(r.ITLs))
		}
		if r.TTFT <= sloTTFT && reqAvgITL <= sloITL {
			sloMetCount++
		}
	}

	if len(ttfts) > 0 {
		sort.Slice(ttfts, func(i, j int) bool { return ttfts[i] < ttfts[j] })
		s.AvgTTFT = ttftSum / time.Duration(len(ttfts))
		s.P50TTFT = percentile(ttfts, 0.50)
		s.P95TTFT = percentile(ttfts, 0.95)
		s.P99TTFT = percentile(ttfts, 0.99)
	}
	if len(allITLs) > 0 {
		sort.Slice(allITLs, func(i, j int) bool { return allITLs[i] < allITLs[j] })
		s.AvgITL = itlSum / time.Duration(len(allITLs))
		s.P95ITL = percentile(allITLs, 0.95)
		s.P99ITL = percentile(allITLs, 0.99)
	}
	s.SLOMet = sloMetCount
	if s.TotalReqs > 0 {
		s.SLOAttainmentPct = float64(sloMetCount) / float64(s.TotalReqs) * 100.0
	}
	if s.SuccessReqs > 0 {
		s.CacheHitRatePct = float64(cacheHits) / float64(s.SuccessReqs) * 100.0
	}
	if totalDur.Seconds() > 0 {
		s.OutputTokPerSec = float64(s.OutputTokens) / totalDur.Seconds()
	}
	return s
}

func percentile(sorted []time.Duration, p float64) time.Duration {
	if len(sorted) == 0 {
		return 0
	}
	idx := int(float64(len(sorted)-1) * p)
	if idx < 0 {
		idx = 0
	}
	if idx >= len(sorted) {
		idx = len(sorted) - 1
	}
	return sorted[idx]
}

func printSummary(s Summary, sloTTFT, sloITL time.Duration) {
	fmt.Printf("[%s]\n", s.Label)
	fmt.Printf("  完成情况 : OK=%d/%d | 429过载保护=%d | Err=%d | 耗时=%v | 输出吞吐=%.1f tok/s\n",
		s.SuccessReqs, s.TotalReqs, s.Rejected429, s.ErrorReqs, s.TotalDuration.Round(time.Millisecond), s.OutputTokPerSec)
	fmt.Printf("  TTFT延迟 : Avg=%7v | P50=%7v | P95=%7v | P99=%7v\n",
		s.AvgTTFT.Round(time.Millisecond), s.P50TTFT.Round(time.Millisecond), s.P95TTFT.Round(time.Millisecond), s.P99TTFT.Round(time.Millisecond))
	fmt.Printf("  ITL 延迟 : Avg=%7v | P95=%7v | P99=%7v\n",
		s.AvgITL.Round(time.Millisecond), s.P95ITL.Round(time.Millisecond), s.P99ITL.Round(time.Millisecond))
	fmt.Printf("  SLO达标率=%5.1f%% (%d/%d, TTFT<=%v & 平均ITL<=%v) | 输出=%d tokens\n",
		s.SLOAttainmentPct, s.SLOMet, s.TotalReqs, sloTTFT, sloITL, s.OutputTokens)
	if s.PromptTokens > 0 {
		fmt.Printf("  vLLM usage 输入=%d tokens | 缓存命中=%d tokens\n", s.PromptTokens, s.CachedTokens)
	} else if s.SavedPrefillChar > 0 {
		fmt.Printf("  Mock 缓存命中率=%5.1f%% | 省去Prefill=%d chars\n", s.CacheHitRatePct, s.SavedPrefillChar)
	}
	if len(s.WorkerDist) > 0 {
		fmt.Printf("  节点分布 : %v\n", s.WorkerDist)
	}
}

// loadTraceFile 加载 Mooncake Trace JSONL 或自定义 Prompt JSONL 文件。
// 对于 Mooncake Trace 的 hash_ids（每块 512 token 哈希 ID），将其确定性映射为固定前缀文本块，
// 从而在真实 vLLM / SGLang 上准确复现相同的 Prefix Cache 共享拓扑！
func loadTraceFile(path string, prefixScale int) ([]TraceItem, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()

	var items []TraceItem
	scanner := bufio.NewScanner(f)
	scanner.Buffer(make([]byte, 0, 64*1024), 4*1024*1024)
	lineNo := 0
	for scanner.Scan() {
		lineNo++
		line := strings.TrimSpace(scanner.Text())
		if line == "" {
			continue
		}
		var rec mooncakeRecord
		if err := json.Unmarshal([]byte(line), &rec); err != nil {
			return nil, fmt.Errorf("line %d: %w", lineNo, err)
		}
		prompt := rec.Prompt
		if prompt == "" {
			prompt = materializeMooncakePrompt(rec.HashIDs, rec.InputLength, lineNo, prefixScale)
		}
		maxTok := rec.OutputLength
		if maxTok <= 0 {
			maxTok = rec.MaxTokens
		}
		if maxTok <= 0 {
			maxTok = 16
		}
		items = append(items, TraceItem{
			TimestampMs: rec.Timestamp,
			Prompt:      prompt,
			MaxTokens:   maxTok,
		})
	}
	return items, scanner.Err()
}

// materializeMooncakePrompt 把 Mooncake Trace 中的 hash_ids 确定性地转换成可复用前缀块文本。
func materializeMooncakePrompt(hashIDs []int, inputLength int, reqIdx int, prefixScale int) string {
	var sb strings.Builder
	for _, hid := range hashIDs {
		// 每个 hash_id 生成确定性文本块（相同 hash_id 文本 100% 一致，prefixScale 可放大到真实长上下文）
		unit := fmt.Sprintf("[KV-BLK-%08d] shared prefix context segment for llm serving. ", hid)
		sb.WriteString(strings.Repeat(unit, prefixScale))
	}
	// 补齐末尾唯一用户问题，模拟真实多轮/RAG 的不同后缀
	sb.WriteString(fmt.Sprintf("UserRequest#%d len=%d please summarize.", reqIdx, inputLength))
	return sb.String()
}

// generateMooncakeLikeTrace 生成贴近真实线上分布的混合轨迹（8 个多轮/RAG 共享前缀模板 + 长短请求混合）。
func generateMooncakeLikeTrace(n int, prefixScale int) []TraceItem {
	templates := make([]string, 8)
	for i := 0; i < len(templates); i++ {
		// 长前缀（prefixScale=1 约 1K chars；prefixScale=6 约 6K~9K chars ≈ 1.5K~2.2K tokens，真卡效果极显著）
		repeats := (18 + (i%3)*5) * prefixScale
		templates[i] = strings.Repeat(
			fmt.Sprintf("[AgentSession-%02d] System instructions & retrieved knowledge context. ", i),
			repeats,
		)
	}

	items := make([]TraceItem, 0, n)
	for i := 0; i < n; i++ {
		// 用确定性乱序模拟多用户穿插到达，避免巧合与 Round-Robin 周期对齐
		tplIdx := (i*5 + 3) % len(templates)
		outLen := 6
		if i%5 == 0 {
			outLen = 14 // 20% 偏长 Decode 请求，拉大负载差异
		}
		items = append(items, TraceItem{
			TimestampMs: int64(i * 10),
			Prompt:      fmt.Sprintf("%s Turn#%d question: analyze latency and kv cache usage.", templates[tplIdx], i),
			MaxTokens:   outLen,
		})
	}
	return items
}
