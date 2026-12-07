#!/usr/bin/env bash
# Download (once) and start the Phi-2 llamafile as an OpenAI-compatible server on port 8080.
set -euo pipefail

MODEL_FILE="${MODEL_FILE:-phi-2.Q4_K_M.llamafile}"
MODEL_URL="${MODEL_URL:-https://huggingface.co/jartine/phi-2-llamafile/resolve/main/${MODEL_FILE}}"

if [ ! -f "$MODEL_FILE" ]; then
  echo "Downloading $MODEL_FILE (about 1.7 GB)..."
  curl -fL --retry 3 -o "$MODEL_FILE" "$MODEL_URL"
fi
chmod +x "$MODEL_FILE"

echo "Starting llamafile on http://127.0.0.1:8080 ..."
exec sh -c "./$MODEL_FILE --server --nobrowser --host 127.0.0.1 --port 8080 $*"
