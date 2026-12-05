"""Chronological split: per channel, the past trains and the future tests."""
import pandas as pd

from src.chrono import chronological_split


def make_segments():
    rows = []
    for ch, n in [("A", 8), ("B", 4), ("C", 1)]:
        for i in range(n):
            rows.append({"channel": ch, "start": pd.Timestamp("2022-01-01") + pd.Timedelta(days=i)})
    seg = pd.DataFrame(rows).sample(frac=1, random_state=0)   # shuffled on purpose
    seg.index = range(100, 100 + len(seg))
    return seg.assign(segment_id=seg.index)


def test_latest_quarter_of_each_channel_is_test():
    seg = make_segments()
    s = chronological_split(seg)
    assert s.index.equals(seg.index)                      # aligned with the input order
    for ch, g in seg.assign(train=s).groupby("channel"):
        if g.train.min() == 0:
            assert g[g.train == 1].start.max() < g[g.train == 0].start.min()   # no time overlap
    counts = seg.assign(train=s).groupby("channel").train.agg(["size", "sum"])
    assert counts.loc["A", "sum"] == 6 and counts.loc["B", "sum"] == 3   # ceil(75%)
    assert counts.loc["C", "sum"] == 1                    # a 1-segment channel stays in train
