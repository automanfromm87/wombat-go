# syntax=docker/dockerfile:1
# wombatd for Kubernetes (long-running daemon mode, not the Vercel
# serverless handler). The image carries the web UI and the agent's shell
# tools (bash, git); the model stays outside the image — in this deployment
# it is host Ollama, reached over plain HTTP. Configuration comes from a
# Secret mounted at /etc/wombatd/wombatd.yaml, never from this image.

# Stage 1: the web UI. ui/dist must exist before the Go build embeds it.
FROM node:24-bookworm-slim AS ui
WORKDIR /src/ui
COPY ui/package.json ui/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY ui/ ./
RUN npm run build

# Stage 2: the Go binary, linux/arm64 for the Docker Desktop node.
FROM golang:1.25-bookworm AS build
ARG TARGETARCH=arm64
WORKDIR /src
COPY go.mod go.sum ./
RUN go mod download
COPY . .
COPY --from=ui /src/ui/dist ./ui/dist
RUN CGO_ENABLED=0 GOOS=linux GOARCH=$TARGETARCH go build -trimpath -o /out/wombatd ./cmd/wombatd

# Stage 3: runtime. A shell is required: the agent's bash/git tools run
# commands in this container, and python3 is the coding-task runtime the
# agent expects. This runs as root, as the local deployment does on a
# developer machine; harden the user before any shared use.
FROM debian:bookworm-slim
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates bash git curl python3 \
    && rm -rf /var/lib/apt/lists/*
COPY --from=build /out/wombatd /usr/local/bin/wombatd
WORKDIR /workspace
EXPOSE 8080
HEALTHCHECK --interval=30s --timeout=3s CMD curl -fsS http://localhost:8080/api/health || exit 1
ENTRYPOINT ["/usr/local/bin/wombatd"]
CMD ["-config", "/etc/wombatd/wombatd.yaml"]
