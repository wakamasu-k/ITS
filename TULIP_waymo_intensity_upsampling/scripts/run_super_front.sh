#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 3 ]]; then
  echo "Usage: $0 {374|507} {prepare|retrieve|dense|summarize} OUT [OPTIONS]" >&2
  exit 2
fi
queries=$1
stage=$2
out=$3
shift 3
project=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
root=$(dirname -- "$project")
validation=/mnt/w/its_outputs/priority_validation374_d5nms6
template="$validation/retrieval/command.json"
references=()
case "$queries" in
  374)
    source=/mnt/w/its_outputs/priority_validation374_abc_gXMLfD/A
    maps="$validation/maps/A_observed16"
    baseline_retrieval="$source/retrieval/A_per_query.csv"
    baseline_top10="$source/top10.csv"
    baseline_dense="$source/dense/all507/all/all507_pnp/integrated_per_query.csv"
    ;;
  507)
    inherited="$project/outputs/shimizu_protocol_507q_754db_abc"
    source="$inherited/retrieval_manifests"
    maps="$inherited/maps/A_observed16"
    baseline_retrieval="$project/outputs/paperlike_retrieval_A_507q/paperlike_A_507q_per_query.csv"
    baseline="$project/outputs/A_retrieval_top10_stage1_fp16_20261020"
    baseline_top10="$baseline/all507.csv"
    baseline_dense="$baseline/all507_pnp/integrated_per_query.csv"
    references=(--reference-507 "$project/outputs/plane_depth_only_fixed_top10507_20261203")
    ;;
  *) echo "Expected 374 or 507" >&2; exit 2 ;;
esac

export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2}
export MKL_NUM_THREADS=${MKL_NUM_THREADS:-2}
export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-2}
exec "$root/.venv_waymo/bin/python" -u "$project/tools/run_super_front.py" "$stage" \
  --out "$out" --queries "$queries" --source "$source" --maps "$maps" \
  --retrieval-template "$template" --baseline-retrieval "$baseline_retrieval" \
  --baseline-top10 "$baseline_top10" --baseline-dense "$baseline_dense" "${references[@]}" "$@"
