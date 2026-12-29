# 阶段 1：编译阶段（用完整的 Go 工具链编译出静态二进制文件）
FROM golang:1.24-alpine AS builder

WORKDIR /src

# 先拷贝 go.mod 利用 Docker 层缓存，避免每次改业务代码都重新下载依赖
COPY go.mod ./
RUN go mod download

COPY . .

# CGO_ENABLED=0 编译纯静态 Linux 二进制，不依赖宿主机 glibc
RUN CGO_ENABLED=0 GOOS=linux GOARCH=amd64 go build -ldflags="-s -w" -o /out/llm-router ./cmd/router

# 阶段 2：运行阶段（极简 Alpine 镜像，总大小仅 ~15MB，而非 800MB+）
FROM alpine:3.21

RUN apk add --no-cache ca-certificates tzdata
WORKDIR /app

COPY --from=builder /out/llm-router /app/llm-router

EXPOSE 8000

ENTRYPOINT ["/app/llm-router"]
CMD ["-port", "8000", "-health-path", "/health"]
