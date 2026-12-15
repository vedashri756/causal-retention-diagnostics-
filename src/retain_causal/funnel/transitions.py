"""Ordered funnel conversion metrics and first-order Markov transition matrix."""

from __future__ import annotations

import pandas as pd

from retain_causal.data.schema import FunnelStepSummary


def compute_funnel_and_markov(
    events_df: pd.DataFrame,
    funnel_steps: list[str],
) -> tuple[list[FunnelStepSummary], dict[str, dict[str, float]]]:
    """Compute step-by-step funnel conversion, drop-offs, and Markov transition probabilities.

    Only events belonging to `funnel_steps` are ordered per user to reconstruct
    the progression path and absorbing `drop_off` transitions.
    """
    if len(funnel_steps) < 2:
        raise ValueError("At least 2 funnel_steps are required.")

    step_set = set(funnel_steps)
    filtered = events_df[events_df["event_name"].isin(step_set)].copy()
    filtered = filtered.sort_values(["user_id", "timestamp"])

    # First timestamp each user reached each funnel step
    first_seen = (
        filtered.groupby(["user_id", "event_name"], sort=False)["timestamp"]
        .min()
        .unstack(fill_value=pd.NaT)
    )

    total_start = int(first_seen[funnel_steps[0]].notna().sum()) if funnel_steps[0] in first_seen else 0
    total_start = max(total_start, 1)

    summaries: list[FunnelStepSummary] = []
    prev_count = total_start

    # Enforce sequential funnel reach (reached step i and all prior steps)
    reached_mask = pd.Series(True, index=first_seen.index)
    user_paths: dict[str, list[str]] = {uid: [] for uid in first_seen.index}

    for idx, step in enumerate(funnel_steps):
        if step in first_seen.columns:
            reached_mask = reached_mask & first_seen[step].notna()
        else:
            reached_mask = pd.Series(False, index=first_seen.index)

        count = int(reached_mask.sum())
        conv_from_start = count / total_start
        step_conv = (count / prev_count) if prev_count > 0 else 0.0
        drop_off = 1.0 - step_conv if idx > 0 else 0.0

        summaries.append(
            FunnelStepSummary(
                step_index=idx,
                step_name=step,
                users_reached=count,
                conversion_from_start=round(conv_from_start, 4),
                step_conversion_rate=round(step_conv, 4),
                drop_off_rate=round(drop_off, 4),
            )
        )
        prev_count = count

        for uid in first_seen.index[reached_mask]:
            user_paths[uid].append(step)

    # Build first-order Markov transition counts with absorbing 'drop_off' & 'completed' states
    transitions: dict[str, dict[str, int]] = {
        s: {**{nxt: 0 for nxt in funnel_steps}, "drop_off": 0}
        for s in funnel_steps[:-1]
    }
    for path in user_paths.values():
        if not path:
            continue
        for i in range(len(path) - 1):
            transitions[path[i]][path[i + 1]] += 1
        last_step = path[-1]
        if last_step != funnel_steps[-1] and last_step in transitions:
            transitions[last_step]["drop_off"] += 1

    transition_probs: dict[str, dict[str, float]] = {}
    for src, targets in transitions.items():
        row_total = sum(targets.values())
        if row_total == 0:
            transition_probs[src] = {k: 0.0 for k in targets}
        else:
            transition_probs[src] = {
                k: round(v / row_total, 4) for k, v in targets.items() if v > 0 or k in {funnel_steps[funnel_steps.index(src) + 1], "drop_off"}
            }

    return summaries, transition_probs
