"""MAD components extracted from Sleepwalker reference aa4ee5579d."""

from collections.abc import Callable, Mapping
import numpy as np
from scipy.signal import sosfiltfilt
from sleepwalker.core.signal import unit_conversion_factor
from sleepwalker.datasets.normalizer import RecordingZScore
from mad.model import MAD


def prepare_mad_recording(
    channels: Mapping[str, tuple[np.ndarray, str | None]],
    *,
    design_butterworth_bandpass: Callable,
    remove_reference_artifact_rls: Callable,
    sampling_frequency: float = 128,
) -> dict[str, tuple[np.ndarray, str | None]]:
    """Filter and standardize the MAD inputs over one full recording.

    Args:
        channels: Mapping from logical channel names to sample arrays and
            physical voltage units. "eeg", "eog_right", "eog_left",
            "emg", and "ecg" must already share a sample grid. Each array
            has shape "(samples,)" or "(samples, 1)".
        sampling_frequency: Sampling frequency of the aligned channels in Hz.
            MAD requires 128 Hz.

    Returns:
        The four dimensionless model channels in "MAD.input_channels" order.
        Each output contains a "(samples, 1)" array and its unit.
    """
    if sampling_frequency != 128:
        raise ValueError(f"MAD requires aligned signals at 128 Hz, got {sampling_frequency} Hz.")

    source_channels = (*MAD.input_channels, "ecg")
    missing = [name for name in source_channels if name not in channels]
    if missing:
        raise ValueError(f"MAD recording is missing required channels: {missing}.")

    signals = {}
    for name in source_channels:
        values, unit = channels[name]
        values = np.asarray(values)
        if values.ndim == 1:
            values = values[:, None]
        if values.ndim != 2 or values.shape[1] != 1 or values.size == 0 or np.iscomplexobj(values):
            raise ValueError(f"MAD channel {name!r} must be a nonempty real signal shaped (samples,) or (samples, 1).")

        try:
            factor = unit_conversion_factor(unit, "uV", assume_if_missing=False)
        except ValueError as error:
            raise ValueError(f"MAD channel {name!r} requires a physical voltage unit. {error}") from error
        values = values.astype(float, copy=False)
        if factor != 1.0:
            values = values * factor
        if not np.isfinite(values).all():
            raise ValueError(f"MAD channel {name!r} contains nonfinite samples.")
        signals[name] = values

    if len({values.shape[0] for values in signals.values()}) != 1:
        raise ValueError("MAD requires the same number of samples in each aligned channel.")

    eeg_eog_sos = design_butterworth_bandpass(sampling_frequency, (0.5, 35), (0.1, 50), 1, 20)
    emg_sos = design_butterworth_bandpass(sampling_frequency, (10, 35), (5, 50), 1, 20)
    ecg = signals["ecg"]
    prepared = {}
    for name in MAD.input_channels:
        sos = emg_sos if name == "emg" else eeg_eog_sos
        filtered = sosfiltfilt(sos, signals[name], axis=0)
        cleaned = remove_reference_artifact_rls(filtered, ecg, n_weights=4, forgetting_factor=0.995)

        scaler = RecordingZScore()
        if scaler.fit(cleaned, unit="uV", is_recording=True) is None:
            raise ValueError(f"MAD channel {name!r} cannot be standardized after artifact removal.")
        prepared[name] = scaler(cleaned, unit="uV", is_recording=True)

    return prepared
