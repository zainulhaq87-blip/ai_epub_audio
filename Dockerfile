# Use Python 3.11 slim image
FROM python:3.11-slim

# Set working directory
WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    build-essential \
    curl \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/*

# Install uv
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

# Copy project files
COPY pyproject.toml .
COPY README.md .
COPY Makefile .

# Copy source code
COPY src/ src/
COPY scripts/ scripts/

# Copy configs (as templates)
COPY configs/ configs/

# Create data directories
RUN mkdir -p data/input_epubs data/voice_samples data/work

# Install dependencies using uv
RUN uv sync --frozen

# Set environment variable to avoid torch weights loading issues
ENV TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1

# Set Python path
ENV PYTHONPATH=/app

# Default command showing help
CMD ["uv", "run", "epub2audiobook", "--help"]
