import numpy as np
from src.simulator import RequestResult


def compute_metrics(
    results:    list,
    duration_s: float,
    mode:       str,
) -> dict:
    if not results:
        return {}

    all_reqs  = results
    completed = [r for r in results if not r.dropped and r.decode_end <= duration_s]
    dropped   = [r for r in results if r.dropped]

    n_arrived   = len(all_reqs)
    n_completed = len(completed)
    n_dropped   = len(dropped)

    # Use completed for latency metrics
    sample = completed if completed else []

    if not sample:
        return {
            "n_arrived": n_arrived,
            "n_completed": 0,
            "n_dropped": n_dropped,
            "completion_rate": 0.0,
            "drop_rate": n_dropped / max(n_arrived, 1),
            "throughput_rps": 0.0,
            "ttft_mean_ms": float("inf"),
            "ttft_p50_ms": float("inf"),
            "ttft_p95_ms": float("inf"),
            "ttft_p99_ms": float("inf"),
            "tbt_mean_ms": 0.0,
            "tbt_p99_ms": 0.0,
            "e2e_mean_ms": float("inf"),
            "e2e_p99_ms": float("inf"),
            "prefill_mean_ms": 0.0,
            "transfer_mean_ms": 0.0,
            "decode_queue_mean_ms": 0.0,
            "queue_wait_mean_ms": 0.0,
            "transfer_pct_of_e2e": 0.0,
        }

    ttfts     = [r.ttft_ms        for r in sample]
    tbts      = [r.tbt_ms         for r in sample]
    e2es      = [r.e2e_ms         for r in sample]
    transfers = [r.transfer_ms    for r in sample]
    queues    = [r.queue_wait_ms  for r in sample]
    dqueues   = [r.decode_queue_ms for r in sample]
    prefills  = [r.prefill_ms     for r in sample]

    throughput     = n_completed / duration_s
    total_e2e      = sum(e2es)
    total_transfer = sum(transfers)
    transfer_pct   = (total_transfer / total_e2e * 100) if total_e2e > 0 else 0.0

    # SLO compliance
    ttft_slo_ok = sum(1 for t in ttfts if t <= 5000) / len(ttfts) * 100
    tbt_slo_ok  = sum(1 for t in tbts if t <= 200)   / len(tbts)  * 100

    # Drop reasons
    drop_reasons = {}
    for r in dropped:
        drop_reasons[r.drop_reason] = drop_reasons.get(r.drop_reason, 0) + 1

    return {
        # volume
        "n_arrived":              n_arrived,
        "n_completed":            n_completed,
        "n_dropped":              n_dropped,
        "completion_rate":        n_completed / max(n_arrived, 1),
        "drop_rate":              n_dropped / max(n_arrived, 1),
        # throughput
        "throughput_rps":         throughput,
        # TTFT
        "ttft_mean_ms":           np.mean(ttfts),
        "ttft_p50_ms":            np.percentile(ttfts, 50),
        "ttft_p95_ms":            np.percentile(ttfts, 95),
        "ttft_p99_ms":            np.percentile(ttfts, 99),
        # TBT
        "tbt_mean_ms":            np.mean(tbts),
        "tbt_p99_ms":             np.percentile(tbts, 99),
        # E2E
        "e2e_mean_ms":            np.mean(e2es),
        "e2e_p99_ms":             np.percentile(e2es, 99),
        # breakdown
        "prefill_mean_ms":        np.mean(prefills),
        "transfer_mean_ms":       np.mean(transfers),
        "decode_queue_mean_ms":   np.mean(dqueues),
        "queue_wait_mean_ms":     np.mean(queues),
        "transfer_pct_of_e2e":    transfer_pct,
        # SLO
        "ttft_slo_pct":           ttft_slo_ok,
        "tbt_slo_pct":            tbt_slo_ok,
    }
