"""Rebuild the completed-run summary from the bundled AIPerf exports."""

import csv
import json
import sys
from pathlib import Path


RUNS = Path(__file__).resolve().parents[1] / "runs"


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def metric(report, name, statistic="avg"):
    return report[name][statistic]


def row_for(workload, concurrency):
    folder = RUNS / workload / f"c{concurrency}"
    profile = load_json(folder / "profile_export_aiperf.json")
    server = load_json(folder / "server_metrics_export.json")["metrics"]
    assert profile["is_complete"] and not profile.get("was_cancelled")
    prefill_tokens = server["splash_prefill_input_tokens"]["series"][0]["stats"]["total"]
    prefill_ms = server["splash_prefill_wall_milliseconds"]["series"][0]["stats"]["total"]
    return {
        "dataset": f"speed_bench_{workload}",
        "concurrency": concurrency,
        "completed_requests": int(metric(profile, "completed_request_count")),
        "request_error_rate_pct": metric(profile, "request_error_rate"),
        "duration_s": round(metric(profile, "benchmark_duration"), 3),
        "prefill_server_tok_s": round(1000 * prefill_tokens / prefill_ms, 3),
        "decode_per_request_mean_tok_s": round(metric(profile, "output_token_throughput_per_user"), 3),
        "decode_per_request_p5_tok_s": round(metric(profile, "output_token_throughput_per_user", "p5"), 3),
        "decode_per_request_p50_tok_s": round(metric(profile, "output_token_throughput_per_user", "p50"), 3),
        "decode_per_request_p95_tok_s": round(metric(profile, "output_token_throughput_per_user", "p95"), 3),
        "aggregate_output_tok_s": round(metric(profile, "output_token_throughput"), 3),
        "ttft_p50_ms": round(metric(profile, "time_to_first_token", "p50"), 3),
        "ttft_p95_ms": round(metric(profile, "time_to_first_token", "p95"), 3),
        "first_answer_token_p50_ms": round(metric(profile, "time_to_first_output_token", "p50"), 3),
        "prompt_cache_read_pct": round(metric(profile, "overall_usage_prompt_cache_read_pct"), 3),
        "mean_completion_tokens": round(metric(profile, "usage_completion_tokens"), 3),
        "mean_reasoning_tokens": round(metric(profile, "usage_reasoning_tokens"), 3),
    }


def main():
    rows = [row_for(workload, c) for workload in ("coding", "rag") for c in (1, 2, 4)]
    writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    main()
