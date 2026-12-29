package main

import (
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"log"
	"net/http"
	"os/signal"
	"strings"
	"syscall"
	"time"

	"llm-router/pkg/router"
)

func main() {
	port := flag.Int("port", 8000, "网关监听端口")
	strategy := flag.String("strategy", "prefix", "路由策略：prefix（Prefix-Aware + KV水位感知）或 rr（Round-Robin 基线对比）")
	backendsFlag := flag.String(
		"backends",
		"http://127.0.0.1:8001,http://127.0.0.1:8002",
		"逗号分隔的后端推理节点 URL 列表（兼容 mock-worker 与真实 vLLM / SGLang）",
	)
	healthPath := flag.String("health-path", "/metrics", "后端健康检查路径（真实 vLLM 可设为 /health）")
	healthInterval := flag.Duration("health-interval", 3*time.Second, "后台健康检查间隔")
	metricsInterval := flag.Duration("metrics-interval", 1*time.Second, "后台 vLLM/SGLang /metrics KV 水位抓取间隔")
	kvWatermark := flag.Float64("kv-watermark", 0.90, "KV Cache 安全水位阈值 (0~1)，超过此水位触发避让或过载拒流")
	maxWaiting := flag.Int64("max-waiting", 32, "单节点最大引擎排队数阈值")
	rejectOnOverload := flag.Bool("reject-on-overload", false, "全集群均突破安全水位时是否直接返回 429 保护 Decode SLO")
	flag.Parse()

	urls := strings.Split(*backendsFlag, ",")
	backends := make([]*router.Backend, 0, len(urls))
	for i, u := range urls {
		u = strings.TrimSpace(u)
		if u == "" {
			continue
		}
		b, err := router.NewHTTPBackend(fmt.Sprintf("worker-%d", i), u, *healthPath)
		if err != nil {
			log.Fatalf("初始化后端失败: %v", err)
		}
		backends = append(backends, b)
	}
	if len(backends) == 0 {
		log.Fatal("至少需要配置 1 个后端节点")
	}

	// 优雅退出 Context
	ctx, stop := signal.NotifyContext(context.Background(), syscall.SIGINT, syscall.SIGTERM)
	defer stop()

	mux := http.NewServeMux()
	switch strings.ToLower(strings.TrimSpace(*strategy)) {
	case "rr", "round-robin":
		rr := router.NewRoundRobinRouter(backends)
		mux.Handle("POST /v1/completions", rr)
		mux.Handle("POST /v1/chat/completions", rr)
		mux.HandleFunc("GET /gateway/metrics", func(rw http.ResponseWriter, r *http.Request) {
			rw.Header().Set("Content-Type", "application/json")
			_, _ = rw.Write([]byte(`{"strategy":"round-robin"}`))
		})
		log.Printf("[LLM-Router] Round-Robin 基线网关已启动，监听 :%d，挂载 %d 个后端节点", *port, len(backends))
	case "prefix", "":
		rt := router.NewPrefixAwareRouter(backends)
		rt.SetAdmissionPolicy(router.AdmissionPolicy{
			MaxKVCacheUsage:  *kvWatermark,
			MaxWaitingQueue:  *maxWaiting,
			RejectOnOverload: *rejectOnOverload,
		})
		rt.StartHealthCheck(ctx, *healthInterval)
		rt.StartMetricsScrape(ctx, *metricsInterval)

		mux.Handle("POST /v1/completions", rt)
		mux.Handle("POST /v1/chat/completions", rt)
		mux.HandleFunc("GET /gateway/metrics", func(rw http.ResponseWriter, r *http.Request) {
			rw.Header().Set("Content-Type", "application/json")
			_ = json.NewEncoder(rw).Encode(rt.GatewayStatus())
		})
		log.Printf("[LLM-Router] Prefix-Aware + KV 水位感知网关已启动，监听 :%d，挂载 %d 个后端节点 (kv-watermark=%.2f, reject=%v)",
			*port, len(backends), *kvWatermark, *rejectOnOverload)
	default:
		log.Fatalf("未知路由策略 %q，仅支持 prefix 或 rr", *strategy)
	}

	mux.HandleFunc("GET /health", func(rw http.ResponseWriter, r *http.Request) {
		rw.WriteHeader(http.StatusOK)
		_, _ = rw.Write([]byte(`{"status":"ok"}`))
	})

	addr := fmt.Sprintf(":%d", *port)
	srv := &http.Server{Addr: addr, Handler: mux}
	go func() {
		<-ctx.Done()
		log.Println("收到退出信号，正在优雅关闭网关...")
		shutdownCtx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		defer cancel()
		_ = srv.Shutdown(shutdownCtx)
	}()

	if err := srv.ListenAndServe(); err != nil && err != http.ErrServerClosed {
		log.Fatal(err)
	}
}
