#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."
runner=.benchmark/MemoryAgentBench
runner_revision=538026089d1a8a8eff05121d0db89b388f360eba

if [[ ! -d "$runner/.git" ]]; then
    git clone https://github.com/HUST-AI-HYZ/MemoryAgentBench.git "$runner"
    git -C "$runner" checkout --detach "$runner_revision"
fi

if [[ "$(git -C "$runner" rev-parse HEAD)" != "$runner_revision" ]]; then
    echo "Expected MemoryAgentBench revision $runner_revision in $runner" >&2
    exit 1
fi

for module in agent.py main.py initialization.py mem0_checkpoint.py remem_agent.py remem_ordered.py mem0/__init__.py mem0/embeddings/openai.py mem0/llms/openai.py mem0/memory/graph_memory.py; do
    cp "runner_overrides/$module" "$runner/$module"
done

export UV_CACHE_DIR="$PWD/.cache/uv"
export HF_HOME="$PWD/.cache/huggingface"
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1
export NLTK_DATA="$PWD/.cache/nltk"
export TIKTOKEN_CACHE_DIR="$PWD/.cache/tiktoken"
uv sync --locked

.venv/bin/python - <<'PY'
import os
import shutil
from pathlib import Path

import nltk
import tiktoken
from datasets import load_dataset
from huggingface_hub import hf_hub_download

for resource in ("punkt", "punkt_tab"):
    nltk.download(resource, download_dir=os.environ["NLTK_DATA"], raise_on_error=True)

for model in ("gpt-4o-mini", "gpt-3.5-turbo"):
    tiktoken.encoding_for_model(model)

repo = "ai-hyz/MemoryAgentBench"
for split in (
    "Accurate_Retrieval",
    "Test_Time_Learning",
    "Long_Range_Understanding",
    "Conflict_Resolution",
):
    data = load_dataset(repo, split=split, revision="main")
    print(f"{split}: {len(data)} contexts, {sum(map(len, data['questions']))} questions")

mapping = Path(".benchmark/MemoryAgentBench/processed_data/Recsys_Redial/entity2id.json")
mapping.parent.mkdir(parents=True, exist_ok=True)
shutil.copyfile(hf_hub_download(repo, "entity2id.json", repo_type="dataset"), mapping)
PY
