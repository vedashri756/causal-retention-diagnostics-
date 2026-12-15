"""Tests for event-log validation and Markov funnel transition math."""

from __future__ import annotations

import pandas as pd
import pytest

from retain_causal.data.schema import validate_cohort_df, validate_events_df
from retain_causal.funnel.transitions import compute_funnel_and_markov


def test_funnel_and_markov_probabilities() -> None:
    """Verify sequential funnel counts and absorbing drop_off transition probabilities."""
    events = validate_events_df(
        pd.DataFrame(
            [
                # u1 completes all 3 steps
                {"user_id": "u1", "timestamp": "2026-10-01 10:00:00", "event_name": "signup"},
                {"user_id": "u1", "timestamp": "2026-10-01 10:05:00", "event_name": "setup"},
                {"user_id": "u1", "timestamp": "2026-10-02 10:00:00", "event_name": "retained"},
                # u2 drops after setup
                {"user_id": "u2", "timestamp": "2026-10-01 11:00:00", "event_name": "signup"},
                {"user_id": "u2", "timestamp": "2026-10-01 11:10:00", "event_name": "setup"},
                # u3 drops after signup
                {"user_id": "u3", "timestamp": "2026-10-01 12:00:00", "event_name": "signup"},
                # u4 completes all 3 steps
                {"user_id": "u4", "timestamp": "2026-10-01 13:00:00", "event_name": "signup"},
                {"user_id": "u4", "timestamp": "2026-10-01 13:05:00", "event_name": "setup"},
                {"user_id": "u4", "timestamp": "2026-10-02 14:00:00", "event_name": "retained"},
            ]
        )
    )

    steps, tm = compute_funnel_and_markov(events, ["signup", "setup", "retained"])

    assert [s.users_reached for s in steps] == [4, 3, 2]
    assert steps[1].drop_off_rate == pytest.approx(0.25)
    assert steps[2].drop_off_rate == pytest.approx(1.0 / 3.0, abs=1e-3)
    assert tm["signup"]["setup"] == pytest.approx(0.75)
    assert tm["signup"]["drop_off"] == pytest.approx(0.25)
    assert tm["setup"]["retained"] == pytest.approx(2.0 / 3.0, abs=1e-3)


def test_schema_validators_reject_invalid_inputs() -> None:
    """Reject missing columns or non-binary treatment/outcome values."""
    with pytest.raises(ValueError, match="missing required columns"):
        validate_events_df(pd.DataFrame([{"user_id": "u1"}]))

    bad_cohort = pd.DataFrame(
        [{"week1_retained": 2, "t1": 1, "intent_score": 0.5}]
    )
    with pytest.raises(ValueError, match="must be binary"):
        validate_cohort_df(bad_cohort, "week1_retained", ["t1"], ["intent_score"])
