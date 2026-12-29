package router

import (
	"sync"
	"time"
)

// TokenBucket 并发安全的懒计算令牌桶限流器（支持 RPM 请求限流与 TPM Token 限流）
type TokenBucket struct {
	mu         sync.Mutex
	capacity   float64   // 桶最大容量（允许的最大瞬时突发量）
	rate       float64   // 每秒补充的令牌速率
	tokens     float64   // 当前剩余令牌数
	lastRefill time.Time // 上次补充令牌的时间点
}

// NewTokenBucket 创建一个初始满桶的令牌桶限流器
func NewTokenBucket(capacity, rate float64) *TokenBucket {
	return &TokenBucket{
		capacity:   capacity,
		rate:       rate,
		tokens:     capacity,
		lastRefill: time.Now(),
	}
}

// Allow 判断单个请求是否允许通过（等价于 AllowN(1)）
func (tb *TokenBucket) Allow() bool {
	return tb.AllowN(1.0)
}

// AllowN 判断是否允许消耗 n 个令牌（如按 Token 数做 TPM 限流）
func (tb *TokenBucket) AllowN(n float64) bool {
	tb.mu.Lock()
	defer tb.mu.Unlock()

	now := time.Now()
	elapsed := now.Sub(tb.lastRefill).Seconds()
	if elapsed > 0 {
		tb.tokens += elapsed * tb.rate
		if tb.tokens > tb.capacity {
			tb.tokens = tb.capacity
		}
		tb.lastRefill = now
	}

	if tb.tokens >= n {
		tb.tokens -= n
		return true
	}
	return false
}
