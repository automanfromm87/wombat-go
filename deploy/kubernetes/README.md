# wombatd on Kubernetes (local, Docker Desktop)

A long-running wombatd Deployment against real components. Nothing here
uses the in-memory store, and no model runs in a pod: inference stays on
host Ollama, where the GPU/Metal memory actually is.

## What runs where

| Component | Real component | Notes |
|---|---|---|
| wombatd | Deployment, 1 replica, image `wombatd:local` | Built locally from `Dockerfile`; UI embedded; bash/git in the image for agent tools |
| Store | Postgres 17 StatefulSet + 10Gi PVC | Tables created on first start; sessions survive pod restarts |
| Workspace | 10Gi PVC at `/workspace` | Files the agent writes survive pod restarts |
| Model | Host Ollama via `host.docker.internal:11434` | `gemma4:31b`; verified reachable from a pod; Ollama must stay running on the Mac |
| Config + secrets | Secrets `wombatd-config`, `wombatd-secrets` | Rendered by `setup.sh`; never committed |
| Image | `wombatd:local`, loaded into the node store | Locally built images are not visible to the node, so `setup.sh` imports them with `docker save` + `ctr` via a debug pod |
| Access | ClusterIP Service + `kubectl port-forward` | No Ingress in this cluster; `/api/health` needs no token, everything else does |

## Prerequisites

- Docker Desktop Kubernetes, context `docker-desktop`, single node.
- Ollama running on the Mac with `gemma4:31b` pulled.
- `kubectl`, `docker`, `python3` on PATH.

## Deploy

```bash
./deploy/kubernetes/setup.sh
```

`setup.sh` checks the context, builds `wombatd:local` if missing,
generates the Postgres password and server token once (kept only in the
cluster), renders `wombatd.yaml.template` into the `wombatd-config`
Secret, applies the manifests, and waits for both pods to be Ready.
Re-running it keeps the existing secrets and re-applies everything.

## Use it

```bash
kubectl port-forward -n wombat svc/wombatd 8080:8080
```

Open http://127.0.0.1:8080. Get the bearer token without printing other
secrets with:

```bash
TOKEN=$(kubectl get secret wombatd-secrets -n wombat -o jsonpath='{.data.server-token}' | base64 -d)
curl -s localhost:8080/api/sessions -H "Authorization: Bearer $TOKEN" \
  -H 'Content-Type: application/json' -d '{"prompt":"Reply with exactly: wombat-k8s-ok"}'
curl -s 'localhost:8080/api/outbox?after=0&wait=60s' -H "Authorization: Bearer $TOKEN"
```

## Persistence check

Delete the wombatd pod and wait for its replacement; the session created
above must still be listed — that is Postgres, not memory, holding it:

```bash
kubectl delete pod -n wombat -l app=wombatd
kubectl wait --for=condition=ready pod -l app=wombatd -n wombat --timeout=180s
```

## End-to-end evaluation

`eval-cronjob.yaml` runs the eval runner (`cmd/eval-e2e`, image
`eval-e2e:local`) weekly on Sundays at 03:00 Asia/Shanghai. It tests the
real chain: both models (`gemma4:31b`, `qwen3:32b`) against the live
wombatd Service and Postgres, three tasks the repo defines
(`file-compile`, `approval`, `timer`), an LLM judge (`gemma4:31b`, the
same judge for both arms), and a pod-deletion restart check. The judge
is also one of the models under test, so cross-model gaps are relative,
not absolute; the report says so. Trigger a run now and read it with:

```bash
kubectl create job --from=cronjob/wombat-eval wombat-eval-manual-1 -n wombat
kubectl logs -n wombat job/wombat-eval-manual-1
```

The log ends with the full JSON report (per-episode rule results,
approvals, tool calls, judge scores, restart result) plus a summary.
The Job exits 1 only if a phase itself fails (health, session creation,
judge unavailable, restart check); an episode that fails its rules or
the judge is reported, not hidden. Two findings from building it are
worth knowing: the wombatd image needed `python3` (the agent spent six
bash calls hunting for it), and the judge needs the harness ledger as
evidence — a transcript alone made it claim no tools were used.

## Upgrade

Rebuild the image and re-run `setup.sh`: it rebuilds if the image is
missing, re-imports it into the node store, and re-applies the
manifests. Then restart the Deployment so it picks up the new image
(same tag, so a restart is required):

```bash
docker build -t wombatd:local .
./deploy/kubernetes/setup.sh
kubectl rollout restart deployment/wombatd -n wombat
```

To change configuration, edit `deploy/kubernetes/wombatd.yaml.template`
and re-run `setup.sh`; it re-renders the config Secret. Restart the
Deployment afterwards for the new config to take effect.

## Teardown

```bash
kubectl delete namespace wombat
```

Deleting the namespace also deletes the Postgres and workspace PVCs and
their data (local-path storage is node-local in the Docker Desktop VM).
The host Ollama models are untouched.

## Limitations, stated plainly

- One node, one wombatd replica, `Recreate` strategy: the workspace PVC
  is ReadWriteOnce, so a second replica could not mount it.
- File-preview (`/files/`) keys are generated per process at startup, so
  a preview URL from before a restart does not work after one.
- Storage is `local-path` on the Docker Desktop VM: data does not follow
  you to another machine, and the node has ~8Gi memory — keep the
  resource requests in the manifests small for that reason.
- The image runs as root and the Service has no TLS: this is a local
  deployment shape, not a production hardening. The server token is
  required on every API call except `/api/health`.
- If Ollama on the Mac stops, every agent turn fails at the model call;
  wombatd and Postgres keep running and retry from the ledger.
