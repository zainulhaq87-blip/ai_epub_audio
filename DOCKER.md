# Docker Setup for epub2audiobook

## Building the Docker Image

Build the image:

```bash
docker build -t epub2audiobook:latest .
```

## Running with Docker

### Option 1: Using docker-compose (Recommended)

The easiest way to run the application:

```bash
docker-compose up
```

This will:
- Build the image if not already built
- Mount your data directories (input_epubs, voice_samples, work)
- Run the full pipeline with `run-auto`

### Option 2: Using docker run

Run the full pipeline:

```bash
docker run --rm \
  -v "$(pwd)/data/input_epubs:/app/data/input_epubs" \
  -v "$(pwd)/data/voice_samples:/app/data/voice_samples" \
  -v "$(pwd)/data/work:/app/data/work" \
  -v "$(pwd)/configs/pipeline.toml:/app/configs/pipeline.toml" \
  epub2audiobook:latest \
  uv run epub2audiobook run-auto --config configs/pipeline.toml --resume
```

Run specific commands:

```bash
# Extract EPUB only
docker run --rm \
  -v "$(pwd)/data:/app/data" \
  epub2audiobook:latest \
  uv run epub2audiobook extract data/input_epubs/MyBook.epub

# Generate audiobook from existing JSON
docker run --rm \
  -v "$(pwd)/data:/app/data" \
  epub2audiobook:latest \
  uv run epub2audiobook audiobook data/work/MyBook/book.json \
    --speaker-wav data/voice_samples/narrator.wav
```

### Windows PowerShell

For Windows PowerShell, use `${PWD}` instead of `$(pwd)`:

```powershell
docker run --rm `
  -v "${PWD}/data/input_epubs:/app/data/input_epubs" `
  -v "${PWD}/data/voice_samples:/app/data/voice_samples" `
  -v "${PWD}/data/work:/app/data/work" `
  -v "${PWD}/configs/pipeline.toml:/app/configs/pipeline.toml" `
  epub2audiobook:latest `
  uv run epub2audiobook run-auto --config configs/pipeline.toml --resume
```

## GPU Support

To use GPU acceleration with NVIDIA GPUs:

1. Install [nvidia-docker](https://github.com/NVIDIA/nvidia-docker)

2. Uncomment the GPU section in `docker-compose.yml`:

```yaml
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: 1
              capabilities: [gpu]
```

3. Or use `--gpus all` with docker run:

```bash
docker run --rm --gpus all \
  -v "$(pwd)/data:/app/data" \
  epub2audiobook:latest \
  uv run epub2audiobook run-auto --device cuda
```

## Required Files Before Running

Make sure you have:

1. **EPUB file** in `data/input_epubs/`
2. **Voice sample** WAV in `data/voice_samples/narrator.wav`
3. **Configuration** updated in `configs/pipeline.toml`:
   ```toml
   [audio]
   speaker_wav = "data/voice_samples/narrator.wav"
   ```

## Publishing Your Image

### To Docker Hub

```bash
# Tag for Docker Hub
docker tag epub2audiobook:latest yourusername/epub2audiobook:latest

# Login
docker login

# Push
docker push yourusername/epub2audiobook:latest
```

### To GitHub Container Registry

```bash
# Tag for GHCR
docker tag epub2audiobook:latest ghcr.io/yourusername/epub2audiobook:latest

# Login
echo $GITHUB_TOKEN | docker login ghcr.io -u yourusername --password-stdin

# Push
docker push ghcr.io/yourusername/epub2audiobook:latest
```

## Running on Another Machine

After publishing, anyone can use your image:

```bash
# Pull from Docker Hub
docker pull yourusername/epub2audiobook:latest

# Run with your data
docker run --rm \
  -v "$(pwd)/data:/app/data" \
  yourusername/epub2audiobook:latest \
  uv run epub2audiobook run-auto
```

## Troubleshooting

### Model Downloads

On first run, the XTTS model (~2GB) will be downloaded and cached. To persist the cache:

```bash
docker run --rm \
  -v "$(pwd)/data:/app/data" \
  -v "$HOME/.local/share/tts:/root/.local/share/tts" \
  epub2audiobook:latest \
  uv run epub2audiobook run-auto
```

### Permissions

If you encounter permission issues with output files, run with your user ID:

```bash
docker run --rm --user $(id -u):$(id -g) \
  -v "$(pwd)/data:/app/data" \
  epub2audiobook:latest \
  uv run epub2audiobook run-auto
```
