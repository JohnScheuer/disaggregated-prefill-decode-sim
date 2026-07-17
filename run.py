import pandas as pd
from src.config import MODELS, HARDWARE, WorkloadConfig
from src.workload import generate_requests
from src.simulator import simulate_coupled, simulate_disaggregated
from src.metrics import compute_metrics
from src.analysis import run_analysis

ARRIVAL_RATES   = [1, 2, 4, 8, 16]
PROMPT_LENS     = [128, 256, 512]
OUTPUT_LENS     = [64, 128, 256]
DURATION_S      = 120.0
SEEDS           = [42, 123, 7]


def run_sweep():
    rows = []
    total = len(MODELS) * len(HARDWARE) * len(ARRIVAL_RATES) * len(PROMPT_LENS) * len(OUTPUT_LENS)
    done  = 0

    for model_name, model in MODELS.items():
        for hw_name, hw in HARDWARE.items():
            for arrival_rate in ARRIVAL_RATES:
                for prompt_len in PROMPT_LENS:
                    for output_len in OUTPUT_LENS:
                        done += 1
                        tag = (f"  [{done}/{total}] model={model_name} hw={hw_name} "
                               f"arr={arrival_rate} p={prompt_len} o={output_len}")
                        print(tag, end=" ... ", flush=True)

                        coupled_list = []
                        disagg_list  = []

                        for seed in SEEDS:
                            wl = WorkloadConfig(
                                arrival_rate=arrival_rate,
                                prompt_len=prompt_len,
                                output_len=output_len,
                                duration_s=DURATION_S,
                            )
                            reqs = generate_requests(
                                arrival_rate=arrival_rate,
                                prompt_len=prompt_len,
                                output_len=output_len,
                                duration_s=DURATION_S,
                                seed=seed,
                            )
                            if not reqs:
                                continue

                            r_c = simulate_coupled(reqs, model, hw, wl)
                            r_d = simulate_disaggregated(reqs, model, hw, wl)

                            coupled_list.append(compute_metrics(r_c, DURATION_S, "coupled"))
                            disagg_list.append(compute_metrics(r_d, DURATION_S, "disaggregated"))

                        if not coupled_list:
                            print("skip")
                            continue

                        def mean_metrics(mlist):
                            numeric_keys = [
                                k for k in mlist[0]
                                if isinstance(mlist[0][k], (int, float))
                            ]
                            return {
                                k: sum(m[k] for m in mlist) / len(mlist)
                                for k in numeric_keys
                            }

                        cm = mean_metrics(coupled_list)
                        dm = mean_metrics(disagg_list)

                        # Speedups (guard div-by-zero)
                        ttft_speedup = cm.get("ttft_mean_ms", 1) / max(dm.get("ttft_mean_ms", 1), 1e-9)
                        tput_coupled = cm.get("throughput_rps", 0)
                        tput_disagg  = dm.get("throughput_rps", 0)
                        tput_gain    = tput_disagg / max(tput_coupled, 1e-9)

                        drop_c = cm.get("drop_rate", 0) * 100
                        drop_d = dm.get("drop_rate", 0) * 100

                        print(f"TTFT {ttft_speedup:.2f}x  tput {tput_gain:.2f}x  "
                              f"drop_c={drop_c:.1f}% drop_d={drop_d:.1f}%")

                        base = {
                            "model": model_name,
                            "hardware": hw_name,
                            "arrival_rate": arrival_rate,
                            "prompt_len": prompt_len,
                            "output_len": output_len,
                        }

                        for key, val in cm.items():
                            rows.append({**base, "mode": "coupled", "metric": key, "value": val})
                        for key, val in dm.items():
                            rows.append({**base, "mode": "disaggregated", "metric": key, "value": val})

                        rows.append({**base, "mode": "comparison", "metric": "ttft_speedup", "value": ttft_speedup})
                        rows.append({**base, "mode": "comparison", "metric": "throughput_gain", "value": tput_gain})

    df = pd.DataFrame(rows)
    df.to_csv("results/sweep_summary.csv", index=False)
    print(f"\nSaved: results/sweep_summary.csv  ({len(df)} rows)")
    return df


if __name__ == "__main__":
    print("=== Phase 1: Sweep ===")
    df = run_sweep()

    print("\n=== Phase 2: Analysis ===")
    run_analysis(df)

    print("\nDone.")
