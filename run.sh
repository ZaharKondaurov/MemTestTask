#!/usr/bin/env bash
cd "$(dirname "${BASH_SOURCE[0]}")" || exit 1

if [[ $# -gt 1 || ${1:-} == --help || ${1:-} == -h ]]; then
  echo "Usage: bash run.sh [output_directory]"
  if [[ $# -gt 1 ]]; then
    exit 2
  fi
  exit 0
fi

output_args=()
if [[ $# -eq 1 ]]; then
  output_dir="$1"
  if [[ "$output_dir" != /* ]]; then
    output_dir="$PWD/$output_dir"
  fi
  output_args=(--output-dir "$output_dir")
fi

export HF_HOME="$PWD/.cache/huggingface"
export NLTK_DATA="$PWD/.cache/nltk"
export TIKTOKEN_CACHE_DIR="$PWD/.cache/tiktoken"

cd .benchmark/MemoryAgentBench || exit 1

for config in configs/data_conf/Conflict_Resolution/Factconsolidation_{sh,mh}_{6,32,64,262}k.yaml; do
  ../../.venv/bin/python main.py \
    --agent_config ../../configs/mem0g.yaml \
    --dataset_config "$config" \
    "${output_args[@]}" || exit $?
done
