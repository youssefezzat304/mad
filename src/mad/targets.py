"""MAD components extracted from Sleepwalker reference aa4ee5579d."""

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from sleepwalker.datasets.events import EVENT_COLUMNS, SLEEP_STAGE_LABELS


def prepare_mad_events(
    label_df: pd.DataFrame,
    label_extra_df: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    """Bin arousal intervals before the dataset samples individual windows.

    Args:
        label_df: Standardized annotations for an EDF with a whole-second
            start timestamp.
        label_extra_df: Optional annotations from a second scorer.

    Returns:
        Both annotation tables with arousal intervals expanded to whole-second
        bins and the sleep-stage intervals retained.
    """
    retained_labels = {*SLEEP_STAGE_LABELS, "movement", "arousal"}

    def bin_arousals(events: pd.DataFrame) -> pd.DataFrame:
        result = events.loc[events["Label"].isin(retained_labels), EVENT_COLUMNS].copy()
        arousals = result["Label"].eq("arousal")
        result.loc[arousals, "Starttime"] = result.loc[arousals, "Starttime"].dt.ceil("1s") - pd.Timedelta(seconds=1)
        result.loc[arousals, "Endtime"] = result.loc[arousals, "Endtime"].dt.ceil("1s")
        return result

    return bin_arousals(label_df), bin_arousals(label_extra_df) if label_extra_df is not None else None


def prepare_mad_target(
    target: pd.DataFrame | None,
    target_extra: pd.DataFrame | None = None,
    patient: str | None = None,
    time: pd.Timestamp | None = None,
) -> dict[str, torch.Tensor] | None:
    """Prepare one-second arousal and wake targets for a MAD window.

    Args:
        target: Sampled annotation indicators with "arousal", "wake", and
            "n1" columns. Use "prepare_mad_events" as the recording's
            "prepare_events" callback before sampling these indicators.
        target_extra: Optional indicators from a second scorer on the same grid.
        patient: Patient identifier supplied by the dataset callback.
        time: Start timestamp of the requested window, when supplied.

    Returns:
        One-hot "target" values shaped (2, seconds, 2) and a boolean
        "target_mask" shaped (2, seconds) that supervises every second.
        Tasks are ordered as arousal and wake, with the negative class first
        for each. A second scorer produces "target_extra" and
        "target_extra_mask". A missing primary target returns "None".
    """
    if target is None:
        return None
    if not isinstance(target.index, pd.DatetimeIndex) or len(target.index) == 0 or target.index.hasnans:
        raise ValueError("MAD targets require a nonempty datetime sample grid.")

    one_second_ns = pd.Timedelta(seconds=1).value
    timestamps = target.index.as_unit("ns").asi8
    if timestamps[0] % one_second_ns or (time is not None and target.index[0] != time):
        raise ValueError("MAD targets must start at the window's whole-second timestamp.")

    periods_ns = np.diff(timestamps)
    period_ns = periods_ns[0] if periods_ns.size else pd.to_timedelta(target.index.freq or "1s").value
    if period_ns <= 0 or one_second_ns % period_ns or np.any(periods_ns != period_ns):
        raise ValueError("MAD targets require a regular sample grid that divides one second evenly.")
    samples_per_second = one_second_ns // period_ns
    if len(target) % samples_per_second:
        raise ValueError("MAD targets must contain a whole number of seconds.")
    if target_extra is not None and not target_extra.index.equals(target.index):
        raise ValueError("Primary and alternate MAD targets must share the same sample grid.")

    def encode(window: pd.DataFrame) -> torch.Tensor:
        names = ["arousal", "wake", "n1"]
        if not window.columns.is_unique or not set(names).issubset(window.columns):
            raise ValueError("MAD targets require unique arousal, wake, and n1 indicator columns.")
        seconds = window.iloc[::samples_per_second][names]
        if not seconds.isin([0, 1]).to_numpy().all():
            raise ValueError("MAD target indicators must be binary.")
        arousal, wake, n1 = seconds.to_numpy(dtype=bool).T
        classes = np.stack([arousal & ~n1, wake & ~n1]).astype(np.int64)
        return F.one_hot(torch.from_numpy(classes), num_classes=2).to(dtype=torch.float32)

    values = encode(target)
    mask = torch.ones(values.shape[:2], dtype=torch.bool)
    prepared = {"target": values, "target_mask": mask}
    if target_extra is not None:
        prepared["target_extra"] = encode(target_extra)
        prepared["target_extra_mask"] = mask.clone()
    return prepared
