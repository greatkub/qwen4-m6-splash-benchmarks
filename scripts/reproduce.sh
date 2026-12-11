#!/usr/bin/env bash
set -euo pipefail

base_url="${BASE_URL:-http://127.0.0.1:8000}"
model="${MODEL:-mlx-community/Qwen4-35B-A3B-4bit}"
run_id="$(uuidgen)"
output_dir="${OUTPUT_DIR:-benchmark-reruns}/$run_id"

for workload in coding rag; do
  for concurrency in 1 2 4; do
    run_dir="$output_dir/$workload/c$concurrency"
    extra=()
    if [[ "$workload/$concurrency" != "coding/1" ]]; then
      extra=(--extra-inputs "cache_salt:$run_id-$workload-c$concurrency")
    fi
    aiperf profile \
      --public-dataset "speed_bench_$workload" \
      --model "$model" \
      --url "$base_url" \
      --endpoint-type chat \
      --streaming \
      --concurrency "$concurrency" \
      ${extra[@]+"${extra[@]}"} \
      --output-artifact-dir "$run_dir"
  done
done
