#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

remem=.benchmark/REMem
revision=d87840be922c9815a3c97ec24d9c25e4af5c295a
if [[ ! -d "$remem/.git" ]]; then
    GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/intuit-ai-research/REMem.git "$remem"
    GIT_LFS_SKIP_SMUDGE=1 git -C "$remem" checkout --detach "$revision"
fi
if [[ "$(git -C "$remem" rev-parse HEAD)" != "$revision" ]]; then
    echo "Expected REMem revision $revision in $remem" >&2
    exit 1
fi

runner=.benchmark/MemoryAgentBench
if [[ ! -d "$runner/.git" ]]; then
    bash scripts/prepare-benchmark.sh
fi
if [[ "$(git -C "$runner" rev-parse HEAD)" != 538026089d1a8a8eff05121d0db89b388f360eba ]]; then
    echo "Unexpected MemoryAgentBench revision in $runner" >&2
    exit 1
fi

export UV_CACHE_DIR="$PWD/.cache/uv"
venv=.benchmark/remem-venv
if [[ ! -x "$venv/bin/python" ]]; then
    uv venv --python 3.12 "$venv"
fi
UV_PROJECT_ENVIRONMENT="$PWD/$venv" uv sync --locked --inexact
uv pip install --python "$venv/bin/python" -r configs/requirements-remem.txt

export HF_HOME="$PWD/.cache/huggingface"
export NLTK_DATA="$PWD/.cache/nltk"
export TIKTOKEN_CACHE_DIR="$PWD/.cache/tiktoken"
export PYTHONPATH="$PWD/runner_overrides:$PWD/$remem/src:$PWD/$runner${PYTHONPATH:+:$PYTHONPATH}"
"$venv/bin/python" - <<'PY'
import os
import nltk
import tiktoken
from remem_agent import RememAgent
from conversation_creator import ConversationCreator

for resource in ('punkt', 'punkt_tab'):
    try:
        nltk.data.find(f'tokenizers/{resource}')
    except LookupError:
        nltk.download(resource, download_dir=os.environ['NLTK_DATA'], raise_on_error=True)
tiktoken.encoding_for_model('gpt-4o-mini')
print('REMem and MemoryAgentBench imports OK')
PY
