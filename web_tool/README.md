# Web Tool (`web_tool/`)

Dockerized Clinical Decision Support interface powered by `t-EAV-Transformer`.

## 1. What to Put Where

1. Place the exported `server_bundle/` directory (model weights + embeddings cache) at:
   ```text
   web_tool/server_bundle/
   ├── bundle_manifest.json
   ├── metadata/
   │   ├── vocab.json
   │   └── bin_intervals.json
   └── domains/
       └── infections/
           ├── model/ (config.json, model.safetensors, run_metadata.json)
           ├── platt_params.json
           └── cohort_embeddings.npz
   ```

   To export a fresh bundle from a trained checkpoint:
   ```bash
   .venv/bin/python web_tool/export_server_bundle.py --output web_tool/server_bundle
   ```

2. *(Optional)* Configure environment variables:
   ```bash
   cp web_tool/.env.example web_tool/.env
   ```
   - `AIIDKIT_PORT` — Host port (default: `5000`)
   - `AIIDKIT_BIND_IP` — Bind address (default: `127.0.0.1`)
   - `AIIDKIT_BASIC_AUTH_USER` / `AIIDKIT_BASIC_AUTH_PASS` — Optional HTTP Basic Auth (leave password empty to disable or delegate to a reverse proxy)
   - `AIIDKIT_USE_GPU` — `false` (default, CPU-only out of the box) or `true` (requires building with `--build-arg PYTORCH_INDEX_URL=https://download.pytorch.org/whl/cu124` + NVIDIA Container Toolkit GPU passthrough)

## 2. Build & Run with Docker

From the repository root:

```bash
# Build image and start container
docker compose up -d --build

# Verify status and health
docker compose ps
curl -fsS http://127.0.0.1:5000/api/health
```

Open `http://127.0.0.1:5000` in your browser.

## 3. Common Commands

```bash
# View logs
docker compose logs -f

# Restart after replacing web_tool/server_bundle/ (use `down -v && up -d` if model weights changed to refresh cached UMAP)
docker compose restart

# Stop container
docker compose down
```
