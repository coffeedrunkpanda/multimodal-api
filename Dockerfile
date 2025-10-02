# Use the official uv image
FROM ghcr.io/astral-sh/uv:python3.10-bookworm-slim

# Set working directory
WORKDIR /app

# Install system dependencies (curl for health checks)
RUN apt-get update && apt-get install -y \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Copy dependency files first for better layer caching
COPY pyproject.toml .
COPY uv.lock .

# # Copy application code and readme
COPY app/ ./app/
COPY README.md .

# Install dependencies using uv
# --no-dev excludes development dependencies
# --frozen ensures we use exact versions from uv.lock
RUN uv sync --frozen --no-dev --editable


# Create non-root user for security
RUN useradd -m -u 1000 apiuser && chown -R apiuser:apiuser /app
USER apiuser

# Expose port
EXPOSE 8000

# Health check
# Checks if API is responding every 30 seconds
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

# Run the application using uv
# uv run automatically uses the virtual environment it created
CMD ["uv", "run", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]