package router

import (
	"bytes"
	"context"
	"errors"
	"hash/fnv"
	"io"
	"net/http"
	"sync"
	"time"
)

// ErrNoHealthyBackend 表示所有后端均宕机或不可用（对应 503）
var ErrNoHealthyBackend = errors.New("no healthy backend available")

// ErrClusterOverloaded 表示所有健康节点均突破 KV Cache 安全水位或排队上限（对应 429 过载保护）
var ErrClusterOverloaded = errors.New("cluster kv cache overloaded")

// AdmissionPolicy 控制基于真实 GPU KV Cache 水位与排队深度的过载准入保护。
type AdmissionPolicy struct {
	MaxKVCacheUsage  float64 // KV Cache 安全水位阈值，默认 0.90（超过 90% 视为高危，优先避让或拒流防抢占雪崩）
	MaxWaitingQueue  int64   // 单节点允许的最大引擎排队数，默认 32
	RejectOnOverload bool    // 全集群均超水位时：true=直接回 429 保护存量 Decode SLO；false=软降级选压力最低节点
}

// DefaultAdmissionPolicy 返回默认软保护策略（优先避开高水位节点，全满时降级选最轻节点）
func DefaultAdmissionPolicy() AdmissionPolicy {
	return AdmissionPolicy{
		MaxKVCacheUsage:  0.90,
		MaxWaitingQueue:  32,
		RejectOnOverload: false,
	}
}

// BackendStatus 用于网关 /gateway/metrics 可观测性输出
type BackendStatus struct {
	ID           string  `json:"id"`
	Healthy      bool    `json:"healthy"`
	InFlight     int64   `json:"in_flight"`
	KVCacheUsage float64 `json:"kv_cache_usage"`
	RunningReqs  int64   `json:"running_reqs"`
	WaitingReqs  int64   `json:"waiting_reqs"`
	Overloaded   bool    `json:"overloaded"`
}

// PrefixAwareRouter 基于【前缀缓存亲和 + KV 水位与队列感知 + 过载准入保护 + LRU防内存泄漏 + 健康检查 + 令牌桶限流】的智能大模型推理网关
type PrefixAwareRouter struct {
	backends  []*Backend
	blockSize int
	limiter   *TokenBucket    // 可选网关入口限流器（nil 表示不限流）
	admission AdmissionPolicy // KV 水位与队列准入策略

	mu          sync.Mutex
	prefixCache *LRUPrefixCache
}

// SetRateLimit 为网关开启令牌桶限流（capacity: 突发上限, rate: 每秒放行速率）
func (rt *PrefixAwareRouter) SetRateLimit(capacity, rate float64) {
	rt.limiter = NewTokenBucket(capacity, rate)
}

// SetAdmissionPolicy 配置 KV Cache 安全水位与过载保护策略
func (rt *PrefixAwareRouter) SetAdmissionPolicy(p AdmissionPolicy) {
	rt.mu.Lock()
	defer rt.mu.Unlock()
	if p.MaxKVCacheUsage <= 0 || p.MaxKVCacheUsage > 1 {
		p.MaxKVCacheUsage = 0.90
	}
	if p.MaxWaitingQueue <= 0 {
		p.MaxWaitingQueue = 32
	}
	rt.admission = p
}

// NewPrefixAwareRouter 创建一个支持 Prefix-Aware + KV 水位感知 + LRU 淘汰的智能网关
func NewPrefixAwareRouter(backends []*Backend) *PrefixAwareRouter {
	return &PrefixAwareRouter{
		backends:    backends,
		blockSize:   16,
		admission:   DefaultAdmissionPolicy(),
		prefixCache: NewLRUPrefixCache(10000),
	}
}

// StartMetricsScrape 启动后台定时指标抓取协程：并发拉取所有节点的 vLLM/SGLang /metrics，
// 原子刷新 KV Cache 使用率与队列深度（单节点超时不会阻塞其他节点）。
func (rt *PrefixAwareRouter) StartMetricsScrape(ctx context.Context, interval time.Duration) {
	if interval <= 0 {
		interval = time.Second
	}
	// 启动时立刻抓一轮，避免冷启动盲路由
	rt.ScrapeMetricsOnce(ctx)
	go func() {
		ticker := time.NewTicker(interval)
		defer ticker.Stop()
		for {
			select {
			case <-ctx.Done():
				return
			case <-ticker.C:
				rt.ScrapeMetricsOnce(ctx)
			}
		}
	}()
}

// ScrapeMetricsOnce 立即并发抓取一轮所有配置了 MetricsScraper 的后端指标
func (rt *PrefixAwareRouter) ScrapeMetricsOnce(ctx context.Context) {
	var wg sync.WaitGroup
	for _, b := range rt.backends {
		if b.MetricsScraper == nil {
			continue
		}
		wg.Add(1)
		go func(backend *Backend) {
			defer wg.Done()
			scrapeCtx, cancel := context.WithTimeout(ctx, time.Second)
			defer cancel()
			snap, err := backend.MetricsScraper(scrapeCtx)
			if err == nil && snap != nil && snap.HasData {
				backend.Metrics.Store(snap)
			}
		}(b)
	}
	wg.Wait()
}

// GatewayStatus 返回所有后端节点的实时健康、并发与 KV 显存水位快照（供 /gateway/metrics 展示）
func (rt *PrefixAwareRouter) GatewayStatus() []BackendStatus {
	rt.mu.Lock()
	policy := rt.admission
	rt.mu.Unlock()

	out := make([]BackendStatus, 0, len(rt.backends))
	for _, b := range rt.backends {
		m := b.SnapshotMetrics()
		overloaded := isOverloaded(m, policy)
		out = append(out, BackendStatus{
			ID:           b.ID,
			Healthy:      b.Healthy.Load(),
			InFlight:     b.InFlight.Load(),
			KVCacheUsage: m.KVCacheUsage,
			RunningReqs:  m.RunningReqs,
			WaitingReqs:  m.WaitingReqs,
			Overloaded:   overloaded,
		})
	}
	return out
}

// StartHealthCheck 启动后台健康检查协程：定时探测所有节点，宕机自动摘除、恢复自动重新上线
func (rt *PrefixAwareRouter) StartHealthCheck(ctx context.Context, interval time.Duration) {
	go func() {
		ticker := time.NewTicker(interval)
		defer ticker.Stop()
		for {
			select {
			case <-ctx.Done():
				return
			case <-ticker.C:
				rt.CheckHealthOnce(ctx)
			}
		}
	}()
}

// CheckHealthOnce 立即并发探测一轮所有配置了 HealthCheck 的后端节点
func (rt *PrefixAwareRouter) CheckHealthOnce(ctx context.Context) {
	var wg sync.WaitGroup
	for _, b := range rt.backends {
		if b.HealthCheck == nil {
			continue
		}
		wg.Add(1)
		go func(backend *Backend) {
			defer wg.Done()
			probeCtx, cancel := context.WithTimeout(ctx, time.Second)
			defer cancel()
			backend.Healthy.Store(backend.HealthCheck(probeCtx))
		}(b)
	}
	wg.Wait()
}

func isOverloaded(m BackendMetrics, policy AdmissionPolicy) bool {
	if !m.HasData {
		return false
	}
	return m.KVCacheUsage >= policy.MaxKVCacheUsage || m.WaitingReqs >= policy.MaxWaitingQueue
}

// scoreBackend 计算单个节点的联合路由得分（越高越优先）：
//   - 正项：前缀缓存命中率 hitRatio * 1.0（减少重复 Prefill 计算、降低 TTFT）
//   - 负项 1：实时在途负载 max(InFlight, RunningReqs) * 0.05（冷启动严格均衡，避免轻微并发差误杀长前缀缓存命中）
//   - 负项 2：真实 GPU KV Cache 使用率惩罚（超过 80% 启用陡峭非线性高压惩罚提前疏散，防止触发 vLLM Preemption）
//   - 负项 3：引擎内部 Waiting 排队深度惩罚（避免新请求钻进长队造成队头阻塞）
func scoreBackend(b *Backend, hits map[string]int, totalBlocks int) float64 {
	hitRatio := 0.0
	if totalBlocks > 0 {
		hitRatio = float64(hits[b.ID]) / float64(totalBlocks)
	}
	inFlight := b.InFlight.Load()
	m := b.SnapshotMetrics()

	effectiveLoad := inFlight
	if m.HasData && m.RunningReqs > effectiveLoad {
		effectiveLoad = m.RunningReqs
	}

	score := hitRatio*1.0 - float64(effectiveLoad)*0.05
	if m.HasData {
		// 线性显存压力项 + 超过 80% 后的陡峭高压惩罚（提前疏散流量，避免触发 vLLM Preemption）
		kvPenalty := m.KVCacheUsage * 0.50
		if m.KVCacheUsage > 0.80 {
			kvPenalty += (m.KVCacheUsage - 0.80) * 6.0
		}
		score -= kvPenalty
		score -= float64(m.WaitingReqs) * 0.25
	}
	return score
}

// 【积木 1】综合打分选最优健康节点（跳过不健康节点 + KV 安全水位准入保护 + 联合打分）
func selectBest(backends []*Backend, hits map[string]int, totalBlocks int) *Backend {
	b, _ := selectBestWithPolicy(backends, hits, totalBlocks, DefaultAdmissionPolicy())
	return b
}

func selectBestWithPolicy(backends []*Backend, hits map[string]int, totalBlocks int, policy AdmissionPolicy) (*Backend, error) {
	var (
		bestSafe     *Backend
		bestSafeSc   = -1e9
		bestFallback *Backend
		bestFallSc   = -1e9
		anyHealthy   = false
	)

	for _, b := range backends {
		if !b.Healthy.Load() {
			continue // 自动跳过已宕机/摘除的节点！
		}
		anyHealthy = true
		sc := scoreBackend(b, hits, totalBlocks)

		if isOverloaded(b.SnapshotMetrics(), policy) {
			if sc > bestFallSc {
				bestFallback = b
				bestFallSc = sc
			}
			continue
		}
		if sc > bestSafeSc {
			bestSafe = b
			bestSafeSc = sc
		}
	}

	if !anyHealthy {
		return nil, ErrNoHealthyBackend
	}
	if bestSafe != nil {
		return bestSafe, nil
	}
	if policy.RejectOnOverload {
		return nil, ErrClusterOverloaded
	}
	return bestFallback, nil
}

// 【积木 2】查前缀 LRU 缓存：统计每台节点命中了多少个连续前缀块
func countHits(hashes []uint64, cache *LRUPrefixCache) map[string]int {
	hits := make(map[string]int)

	for _, h := range hashes {
		workers, ok := cache.Get(h)
		if !ok {
			break
		}
		for workerID := range workers {
			hits[workerID]++
		}
	}
	return hits
}

// 【积木 3】登记前缀 LRU 缓存：记录 workerID 即将拥有这批前缀块缓存（超容量自动淘汰最老块）
func recordPrefix(hashes []uint64, workerID string, cache *LRUPrefixCache) {
	for _, h := range hashes {
		cache.Add(h, workerID)
	}
}

// promptBlockHashes 将 prompt 按 blockSize 切块，算出链式前缀哈希列表
func promptBlockHashes(prompt string, blockSize int) []uint64 {
	numFullBlocks := len(prompt) / blockSize
	hashes := make([]uint64, 0, numFullBlocks)
	var prev uint64 = 0
	for i := 0; i < numFullBlocks; i++ {
		chunk := prompt[i*blockSize : (i+1)*blockSize]
		h := fnv.New64a()
		var buf [8]byte
		for b := 0; b < 8; b++ {
			buf[b] = byte(prev >> (b * 8))
		}
		_, _ = h.Write(buf[:])
		_, _ = h.Write([]byte(chunk))
		prev = h.Sum64()
		hashes = append(hashes, prev)
	}
	return hashes
}

// pickBackend 串起 3 块积木：算哈希 -> 查 LRU 命中 -> KV 水位准入与联合打分 -> 锁内 InFlight+1 -> 更新 LRU 缓存
func (rt *PrefixAwareRouter) pickBackend(prompt string) (*Backend, error) {
	hashes := promptBlockHashes(prompt, rt.blockSize)

	rt.mu.Lock()
	hits := countHits(hashes, rt.prefixCache)
	target, err := selectBestWithPolicy(rt.backends, hits, len(hashes), rt.admission)
	if target != nil {
		// 锁内立刻 +1，避免高并发启动瞬间扎堆到同一节点
		target.InFlight.Add(1)
		recordPrefix(hashes, target.ID, rt.prefixCache)
	}
	rt.mu.Unlock()

	return target, err
}

// ServeHTTP 处理推理请求：入口限流 -> 提取 prompt/messages -> KV 水位准入与智能选节点 -> 流式透传 -> defer 归还 InFlight
func (rt *PrefixAwareRouter) ServeHTTP(rw http.ResponseWriter, r *http.Request) {
	if rt.limiter != nil && !rt.limiter.Allow() {
		rw.Header().Set("X-Overload-Reason", "rate_limit")
		http.Error(rw, "rate limit exceeded", http.StatusTooManyRequests)
		return
	}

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

	target, pickErr := rt.pickBackend(promptKey)
	if pickErr != nil {
		if errors.Is(pickErr, ErrClusterOverloaded) {
			rw.Header().Set("X-Overload-Reason", "kv_cache_watermark")
			http.Error(rw, "cluster kv cache overloaded, shedding load to protect decode SLO", http.StatusTooManyRequests)
			return
		}
		http.Error(rw, "no healthy backend available", http.StatusServiceUnavailable)
		return
	}
	defer target.InFlight.Add(-1)

	target.Handler.ServeHTTP(rw, r)
}
