"""Run causal recovery benchmarks across all scenarios and save benchmark summary."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import joblib
import numpy as np

from retain_causal.config import ARTIFACTS_DIR, SCENARIO_CONFIGS
from retain_causal.pipeline import analyze_builtin_scenario


def main() -> None:
    t0 = time.perf_counter()
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    all_rows = []
    precomputed = {}
    for scenario_key in SCENARIO_CONFIGS:
        print(f"\n=== Scenario: {SCENARIO_CONFIGS[scenario_key]['display_name']} ===")
        resp, _, love_data = analyze_builtin_scenario(scenario=scenario_key, n_users=4000, run_refutations=True)
        precomputed[(scenario_key, 4000, True)] = (resp, love_data)
        print(f"Users: {resp.n_users} | Outcome Rate: {resp.overall_outcome_rate:.2%}")
        print(
            f"{'Feature':<34} | {'True':>7} | {'Naive':>7} | {'PSM':>7} | {'IPW':>7} | {'AIPW':>7} | {'SMD->':>7} | {'Placebo':>7} | {'Verdict'}"
        )
        print("-" * 118)
        for d in resp.diagnostics:
            true_v = d.true_ate if d.true_ate is not None else 0.0
            print(
                f"{d.label[:34]:<34} | {true_v:>+7.3f} | {d.naive_lift:>+7.3f} | {d.psm_ate:>+7.3f} | "
                f"{d.ipw_ate:>+7.3f} | {d.aipw_ate:>+7.3f} | {d.max_smd_after:>7.3f} | {d.placebo_ate:>+7.3f} | {d.verdict}"
            )
            all_rows.append(
                {
                    "scenario": scenario_key,
                    "treatment": d.treatment,
                    "label": d.label,
                    "true_ate": true_v,
                    "naive_lift": d.naive_lift,
                    "psm_ate": d.psm_ate,
                    "ipw_ate": d.ipw_ate,
                    "aipw_ate": d.aipw_ate,
                    "max_smd_before": d.max_smd_before,
                    "max_smd_after": d.max_smd_after,
                    "placebo_ate": d.placebo_ate,
                    "e_value": d.e_value,
                    "refutation_passed": d.refutation_passed,
                    "verdict": d.verdict,
                }
            )

    naive_mae = float(np.mean([abs(r["naive_lift"] - r["true_ate"]) for r in all_rows]))
    psm_mae = float(np.mean([abs(r["psm_ate"] - r["true_ate"]) for r in all_rows]))
    ipw_mae = float(np.mean([abs(r["ipw_ate"] - r["true_ate"]) for r in all_rows]))
    aipw_mae = float(np.mean([abs(r["aipw_ate"] - r["true_ate"]) for r in all_rows]))

    summary = {
        "mae_vs_true_ate": {
            "naive": round(naive_mae, 4),
            "psm": round(psm_mae, 4),
            "ipw": round(ipw_mae, 4),
            "aipw": round(aipw_mae, 4),
        },
        "results": all_rows,
    }
    (ARTIFACTS_DIR / "benchmarks.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    joblib.dump(precomputed, ARTIFACTS_DIR / "precomputed_scenarios.joblib")

    print("\n" + "=" * 72)
    print(f"ATE Recovery MAE across {len(all_rows)} treatments:")
    print(f"  Naive Correlation : {naive_mae:.4f}")
    print(f"  PSM (1:1 Caliper) : {psm_mae:.4f}")
    print(f"  IPW (Hajek)       : {ipw_mae:.4f}")
    print(f"  Cross-Fitted AIPW : {aipw_mae:.4f}")
    print(f"Done in {time.perf_counter() - t0:.1f}s -> saved to {ARTIFACTS_DIR / 'benchmarks.json'}")


if __name__ == "__main__":
    main()
