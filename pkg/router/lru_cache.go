package router

import "container/list"

type cacheEntry struct {
	hash    uint64
	workers map[string]struct{}
}

// LRUPrefixCache 带容量上限的 LRU 前缀缓存（哈希表 + 双向链表，O(1) 查询与淘汰，彻底杜绝网关内存泄漏）
type LRUPrefixCache struct {
	maxEntries int
	entries    map[uint64]*list.Element
	lruList    *list.List // Front = 最新使用，Back = 最久未使用（超容量时从队尾淘汰）
}

func NewLRUPrefixCache(maxEntries int) *LRUPrefixCache {
	if maxEntries <= 0 {
		maxEntries = 10000
	}
	return &LRUPrefixCache{
		maxEntries: maxEntries,
		entries:    make(map[uint64]*list.Element, maxEntries),
		lruList:    list.New(),
	}
}

func (c *LRUPrefixCache) Len() int {
	return c.lruList.Len()
}

// Get 查询某块哈希对应的节点集合，命中时将其挪到链表队头（最近使用）
func (c *LRUPrefixCache) Get(h uint64) (map[string]struct{}, bool) {
	elem, ok := c.entries[h]
	if !ok {
		return nil, false
	}
	c.lruList.MoveToFront(elem)
	entry := elem.Value.(*cacheEntry)
	return entry.workers, true
}

// Add 将 (哈希块 h -> 节点 workerID) 登记进 LRU 缓存；超过 maxEntries 自动淘汰最老的队尾块
func (c *LRUPrefixCache) Add(h uint64, workerID string) {
	if elem, ok := c.entries[h]; ok {
		c.lruList.MoveToFront(elem)
		elem.Value.(*cacheEntry).workers[workerID] = struct{}{}
		return
	}

	entry := &cacheEntry{
		hash:    h,
		workers: map[string]struct{}{workerID: {}},
	}
	elem := c.lruList.PushFront(entry)
	c.entries[h] = elem

	if c.lruList.Len() > c.maxEntries {
		oldest := c.lruList.Back()
		c.lruList.Remove(oldest)
		oldEntry := oldest.Value.(*cacheEntry)
		delete(c.entries, oldEntry.hash)
	}
}
