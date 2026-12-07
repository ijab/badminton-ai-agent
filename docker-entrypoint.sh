#!/bin/sh
set -e

# The vector index is a build product, not source. It is not in the image
# (see .dockerignore) because building it needs an API key, and a key must
# never be baked into a layer. Build it on first start instead.
#
# If this fails, the app still runs: semantic_search falls back to keyword
# search when the index is missing.
if [ ! -f knowledge/embeddings.json ]; then
    echo "No vector index found, building it..."
    python embed_knowledge.py || echo "Index build failed; falling back to keyword search."
fi

# App Runner and most container hosts inject PORT. Default matches App Runner.
exec uvicorn server:app --host 0.0.0.0 --port "${PORT:-8080}"
