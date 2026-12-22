#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
root="$PWD"
output_dir=""
only=""
max_queries=""
all_configs=false
agent_config="$root/configs/remem.yaml"

usage() {
    echo 'Usage: bash run-remem.sh [output_directory] [--ordered | --no-example] [--all | --only sh_6k|mh_6k|sh_32k|mh_32k|sh_64k|mh_64k|sh_262k|mh_262k] [--max-queries N]'
    echo 'Default: sh_6k and mh_6k.'
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --help|-h) usage; exit 0 ;;
        --all) all_configs=true; shift ;;
        --ordered|--no-example)
            [[ "$agent_config" == "$root/configs/remem.yaml" ]] || { usage; exit 2; }
            agent_config="$root/configs/remem${1#-}.yaml"
            shift ;;
        --only)
            only="${2:-}"
            [[ "$only" =~ ^(sh|mh)_(6|32|64|262)k$ ]] || { usage; exit 2; }
            shift 2 ;;
        --max-queries)
            max_queries="${2:-}"
            [[ "$max_queries" =~ ^[1-9][0-9]*$ ]] || { usage; exit 2; }
            shift 2 ;;
        -*) usage; exit 2 ;;
        *)
            [[ -z "$output_dir" ]] || { usage; exit 2; }
            output_dir="$1"
            shift ;;
    esac
done

if [[ "$all_configs" == true && -n "$only" ]]; then
    usage
    exit 2
fi

runner="$root/.benchmark/MemoryAgentBench"
python="$root/.benchmark/remem-venv/bin/python"
if [[ ! -x "$python" ]]; then
    echo 'Run bash scripts/prepare-remem.sh first.' >&2
    exit 1
fi
if [[ "$(git -C "$root/.benchmark/REMem" rev-parse HEAD)" != d87840be922c9815a3c97ec24d9c25e4af5c295a ]]; then
    echo 'Unexpected REMem revision. Run bash scripts/prepare-remem.sh.' >&2
    exit 1
fi

args=()
if [[ -n "$output_dir" ]]; then
    [[ "$output_dir" = /* ]] || output_dir="$root/$output_dir"
    args+=(--output-dir "$output_dir")
fi
if [[ -n "$max_queries" ]]; then
    args+=(--max_test_queries_ablation "$max_queries")
fi

export HF_HOME="$root/.cache/huggingface"
export NLTK_DATA="$root/.cache/nltk"
export TIKTOKEN_CACHE_DIR="$root/.cache/tiktoken"
export PYTHONPATH="$root/runner_overrides:$root/.benchmark/REMem/src:$runner${PYTHONPATH:+:$PYTHONPATH}"

cd "$runner"
configs=(sh_6k mh_6k)
if [[ "$all_configs" == true ]]; then
    configs=(sh_6k mh_6k sh_32k mh_32k sh_64k mh_64k sh_262k mh_262k)
elif [[ -n "$only" ]]; then
    configs=("$only")
fi
for config in "${configs[@]}"; do
    "$python" "$root/runner_overrides/main.py" \
        --agent_config "$agent_config" \
        --dataset_config "configs/data_conf/Conflict_Resolution/Factconsolidation_${config}.yaml" \
        "${args[@]}"
done
