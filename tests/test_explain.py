"""Explainability helpers: every model input has a group, shares add up to 1."""
import numpy as np
import pandas as pd
import pytest

from src.explain import GROUP, group_share, importance_table
from src.models import SCALE_FREE
from src.features import CHANNEL_FEATURES, OWN_FEATURES_NO_TIMING


def test_every_model_input_has_a_group():
    assert set(OWN_FEATURES_NO_TIMING + CHANNEL_FEATURES + SCALE_FREE) <= set(GROUP)


def test_importance_shares_sum_to_one():
    sv = pd.DataFrame(np.random.default_rng(0).normal(size=(50, 3)),
                      columns=["max_jump", "zero_frac", "range_vs_channel"])
    imp = importance_table(sv)
    assert imp.share.sum() == pytest.approx(1.0)
    assert imp.index[0] == sv.abs().mean().idxmax()
    assert group_share(imp).sum() == pytest.approx(1.0)
