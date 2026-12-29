package main

import (
	"flag"
	"fmt"
	"log"
	"net/http"

	"llm-router/pkg/worker"
)

func main() {
	port := flag.Int("port", 8001, "监听端口")
	id := flag.String("id", "worker-1", "节点 ID")
	flag.Parse()

	w := worker.NewMockWorker(*id)
	addr := fmt.Sprintf(":%d", *port)
	log.Printf("[%s] 模拟大模型推理节点已启动，监听 %s", *id, addr)
	log.Fatal(http.ListenAndServe(addr, w.Handler()))
}
