# Embedding API

> **One human life matters**

OpenAI-compatible self-hosted embedding API powered by [BAAI/bge-m3](https://huggingface.co/BAAI/bge-m3). Part of the [Arcanada Ecosystem](https://arcanada.one).

## Features

- **Dense embeddings** (1024d) — `/v1/embeddings` (OpenAI-compatible)
- **Dense + sparse embeddings** (one model pass) — `/v1/embeddings/dense-sparse`
- **Sparse embeddings** (lexical weights) — `/v1/embeddings/sparse`
- **ColBERT multi-vector** — `/v1/embeddings/colbert`
- **Hybrid** (dense + sparse + ColBERT in one call) — `/v1/embeddings/hybrid`
- **FP16** for ~2x RAM savings with minimal quality loss
- **Multi-worker** uvicorn for parallel request handling
- **Health endpoint** with RAM monitoring — `/health`
- **Prometheus metrics** — `/metrics`
- **Warmup probe** — `/v1/warmup`

## Quick Start

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
gunicorn main:app --workers 2 --worker-class uvicorn_worker.UvicornWorker --bind 127.0.0.1:8300
```

## API

### Dense Embeddings (OpenAI-compatible)

```bash
curl -X POST http://localhost:8300/v1/embeddings \
  -H 'Content-Type: application/json' \
  -d '{"input": "Your text here"}'
```

### Dense + Sparse (one model pass)

```bash
curl -X POST http://localhost:8300/v1/embeddings/dense-sparse \
  -H 'Content-Type: application/json' \
  -d '{"input": ["First text", "Second text"]}'
```

### Sparse Embeddings

```bash
curl -X POST http://localhost:8300/v1/embeddings/sparse \
  -H 'Content-Type: application/json' \
  -d '{"input": "Your text here"}'
```

### ColBERT Multi-Vector

```bash
curl -X POST http://localhost:8300/v1/embeddings/colbert \
  -H 'Content-Type: application/json' \
  -d '{"input": "Your text here"}'
```

### Hybrid (all three)

```bash
curl -X POST http://localhost:8300/v1/embeddings/hybrid \
  -H 'Content-Type: application/json' \
  -d '{"input": "Your text here"}'
```

## Configuration

Environment variables (prefix-free):

| Variable | Default | Description |
|----------|---------|-------------|
| `EMBEDDING_MODEL` | `BAAI/bge-m3` | HuggingFace model ID |
| `EMBEDDING_HOST` | `100.90.7.20` | Tailscale bind address on arcana-prd |
| `EMBEDDING_PORT` | `8300` | Bind port |
| `EMBEDDING_FP16` | `true` | Use FP16 (~2x RAM savings) |
| `EMBEDDING_MAX_BATCH` | `64` | Max batch size (dense/sparse) |
| `EMBEDDING_INFERENCE_BATCH` | `8` | Per-worker microbatch cap |
| `EMBEDDING_MAX_COLBERT_BATCH` | `16` | Max batch size (ColBERT/hybrid) |
| `EMBEDDING_MAX_LENGTH` | `24000` | Max input length (chars) |

## Resource Usage

| Workers | RAM | Throughput |
|---------|-----|------------|
| 1 | ~2.4 GB | 1x |
| 2 | ~4.7 GB | ~2x |
| 3 | ~6.9 GB | ~3x |

Each worker holds its own copy of the model.

## Deployment status

The infrastructure migration record identifies arcana-prd and the Tailscale
endpoint at `100.90.7.20:8300`. The release workflow uses that mesh address for
binding and probes. Root host qualification is required before enabling it.
`/health` includes the startup revision of a managed release, or `null` in an
unversioned development checkout. For local development, bind to `127.0.0.1`.

### Root qualification and activation

Leave `EMBEDDING_RELEASE_ENABLED` unset until Root verifies the dedicated
runner, effective sudo grant, installed broker and unit digests, the cache,
and a healthy managed rollback revision. The production runner needs both
`arcana-prod` and `arcana-prd-embedding-deploy` in the restricted
`embedding-api-production` group. Removing `arcana-prod` blocks scheduling
during maintenance. Configure `OPSBOT_API_KEY` in the production environment
and qualify fatal failure delivery before enabling deployment.

From the reviewed checkout on the qualified production host, prepare the service
accounts before running these Root-only cache checks:

```sh
sudo /usr/bin/python3.12 -m deploy.prepare_cache
sudo -u embedding-api test -r /var/cache/embedding-api/hub
sudo -u embedding-api test -x /var/cache/embedding-api/hub
df -h /var/cache/embedding-api
```

The helper creates missing directories with the dedicated service group and
leaves every existing path's ownership and mode intact. If it refuses an
existing path, confirm dedication, mount and ownership separately before any
manual remediation. Check disk capacity and service-account access to the
approved model before copying it. Leave existing model data in place.

The GitHub `deploy-embedding-api` queue serializes activation jobs without
cancelling the one in progress. Stale queued pushes skip at the live-tip gate.
The Root broker takes `/run/embedding-api-release.lock` for the host transaction.
A manual broker invocation uses the same lock. On contention the broker refuses
immediately, so wait for the active transaction and dispatch the current SHA
again. Retire the legacy uncoordinated deployment path before enabling.

This deployment uses a systemd service with an explicit Gunicorn bind. The
quality job checks the unit's bind and the app default directly. Datarim's
reusable exposure lint accepts Compose files and systemd socket units.

## License

MIT
