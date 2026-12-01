#!/usr/bin/env bash
# Deploy wombatd to the local Docker Desktop Kubernetes cluster with real
# components: Postgres (StatefulSet + PVC), a durable workspace PVC, and
# host Ollama as the model. Secrets are generated once, kept only in the
# cluster, and never written to this repo: the rendered wombatd.yaml lives
# only in /tmp and in the wombatd-config Secret.
#
# Usage, from the repo root:
#   ./deploy/kubernetes/setup.sh
# Re-running is safe: existing secrets are kept, the config Secret is
# re-rendered from them, and the manifests are re-applied.
set -euo pipefail

cd "$(dirname "$0")/../.."

command -v kubectl >/dev/null || { echo "kubectl not found" >&2; exit 1; }
command -v docker >/dev/null || { echo "docker not found" >&2; exit 1; }
command -v python3 >/dev/null || { echo "python3 not found" >&2; exit 1; }

CTX="$(kubectl config current-context)"
if [ "$CTX" != "docker-desktop" ]; then
  echo "Refusing: kubectl context is '$CTX', expected 'docker-desktop'. Switch contexts first." >&2
  exit 1
fi
echo "Cluster context: $CTX"

# A locally built image is not visible to the Docker Desktop node
# (ErrImageNeverPull: the node's containerd store is separate from the
# Docker daemon's). Load it directly into the node's k8s.io image store
# with a debug pod: docker save, kubectl cp into the pod, ctr import
# from the host root. Idempotent: re-importing the same image is a no-op.
if ! docker image inspect wombatd:local >/dev/null 2>&1; then
  echo "Building image wombatd:local ..."
  docker build -t wombatd:local .
fi

load_image() {
  local image="$1" node tar pod
  node="$(kubectl get nodes -o jsonpath='{.items[0].metadata.name}')"
  tar="$(mktemp /tmp/wombat-image-XXXXXX.tar)"
  trap 'rm -f "$tar"; [ -n "${pod:-}" ] && kubectl delete pod "$pod" -n default --wait=false >/dev/null 2>&1 || true' RETURN
  docker save "$image" -o "$tar"
  pod="$(kubectl debug "node/$node" --image=alpine:3.21 --profile=sysadmin --attach=false --namespace=default -- sleep 300 2>&1 | sed -n 's/.*pod \([^ ]*\) .*/\1/p')"
  [ -n "$pod" ] || { echo "kubectl debug node did not report a pod name" >&2; return 1; }
  kubectl wait --for=condition=ready "pod/$pod" -n default --timeout=120s >/dev/null
  kubectl cp "$tar" "default/$pod:/tmp/image.tar" >/dev/null
  kubectl exec -n default "$pod" -- sh -c 'cp /tmp/image.tar /host/tmp/ && chroot /host ctr -n k8s.io images import /tmp/image.tar && rm -f /host/tmp/image.tar' >/dev/null
  echo "Image $image loaded into the node image store."
}
load_image wombatd:local
if ! docker image inspect eval-e2e:local >/dev/null 2>&1; then
  echo "Building image eval-e2e:local ..."
  docker build -f Dockerfile.eval -t eval-e2e:local .
fi
load_image eval-e2e:local

kubectl apply -f deploy/kubernetes/namespace.yaml

# Secrets: generate once, keep forever. Values are never echoed.
if ! kubectl get secret wombatd-secrets -n wombat >/dev/null 2>&1; then
  PG_PASSWORD="$(python3 -c 'import secrets; print(secrets.token_hex(24))')"
  SERVER_TOKEN="$(python3 -c 'import secrets; print(secrets.token_hex(32))')"
  kubectl create secret generic wombatd-secrets -n wombat \
    --from-literal=postgres-password="$PG_PASSWORD" \
    --from-literal=server-token="$SERVER_TOKEN" >/dev/null
  echo "Created Secret wombatd-secrets (password + server token, cluster only)."
else
  echo "Keeping existing Secret wombatd-secrets."
fi

# Render the config Secret from the template, using the stored secrets.
TMP_CFG="$(mktemp)"
trap 'rm -f "$TMP_CFG"' EXIT
PG_PASSWORD="$(kubectl get secret wombatd-secrets -n wombat -o "jsonpath={.data.postgres-password}" | base64 -d)"
SERVER_TOKEN="$(kubectl get secret wombatd-secrets -n wombat -o "jsonpath={.data.server-token}" | base64 -d)"
PG_PASSWORD="$PG_PASSWORD" SERVER_TOKEN="$SERVER_TOKEN" python3 -c '
import os, sys
src = open("deploy/kubernetes/wombatd.yaml.template").read()
out = src.replace("__POSTGRES_PASSWORD__", os.environ["PG_PASSWORD"]).replace("__SERVER_TOKEN__", os.environ["SERVER_TOKEN"])
assert "__POSTGRES_PASSWORD__" not in out and "__SERVER_TOKEN__" not in out, "placeholder left unreplaced"
open(sys.argv[1], "w").write(out)
' "$TMP_CFG"
kubectl create secret generic wombatd-config -n wombat \
  --from-file=wombatd.yaml="$TMP_CFG" --dry-run=client -o yaml | kubectl apply -f - >/dev/null
echo "Applied Secret wombatd-config (rendered config, cluster only)."

kubectl apply -f deploy/kubernetes/postgres.yaml
kubectl apply -f deploy/kubernetes/workspace-pvc.yaml
kubectl apply -f deploy/kubernetes/wombatd.yaml
kubectl apply -f deploy/kubernetes/eval-cronjob.yaml

kubectl wait --for=condition=ready pod -l app=wombat-postgres -n wombat --timeout=300s >/dev/null
echo "Postgres is Ready."
kubectl wait --for=condition=ready pod -l app=wombatd -n wombat --timeout=300s >/dev/null
echo "wombatd is Ready."
echo
echo "Access it with a port-forward (stops when the command stops):"
echo "  kubectl port-forward -n wombat svc/wombatd 8080:8080"
echo "Then open http://127.0.0.1:8080 — every API call needs this bearer token:"
echo "  TOKEN=\$(kubectl get secret wombatd-secrets -n wombat -o jsonpath='{.data.server-token}' | base64 -d)"
echo "  curl -s localhost:8080/api/health -H \"Authorization: Bearer \$TOKEN\""
