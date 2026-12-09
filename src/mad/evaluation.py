"""MAD components extracted from Sleepwalker reference aa4ee5579d."""

from collections import Counter
from collections.abc import Callable, Mapping, Sequence
import numpy as np
import pandas as pd
from sleepwalker.metrics import accuracy_from_confusion_matrix, recall_from_confusion_matrix


def stitch_mad_predictions(
    frame: pd.DataFrame,
    patient: str | None = None,
    signals: Sequence[str] = (),
) -> pd.DataFrame:
    """Keep the central 150 seconds from each 300-second MAD window.

    Args:
        frame: Timestamped prediction rows with ``time`` and ``window_start``.
            If present, ``patient`` and ``task`` identify independent timelines.
        patient: Patient identifier supplied by the evaluation pipeline.
        signals: Signal names supplied by the evaluation pipeline.

    Returns:
        The selected rows in timeline order, including their original
        probabilities and source window starts.
    """
    missing = {"time", "window_start"} - set(frame.columns)
    if missing:
        raise ValueError(f"MAD stitching requires prediction columns {sorted(missing)}.")
    if frame.empty:
        return frame.copy()

    work = frame.assign(time=pd.to_datetime(frame["time"]), window_start=pd.to_datetime(frame["window_start"]))
    elapsed = work["time"] - work["window_start"]
    one_second = pd.Timedelta(seconds=1)
    if elapsed.isna().any() or ((elapsed < pd.Timedelta(0)) | (elapsed >= pd.Timedelta(seconds=300)) | (elapsed % one_second != pd.Timedelta(0))).any():
        raise ValueError("MAD stitching expects whole-second predictions within their 300-second source windows.")

    keys = [column for column in ("patient", "task") if column in work] + ["time"]
    middle = (elapsed >= pd.Timedelta(seconds=75)) & (elapsed < pd.Timedelta(seconds=225))
    selected = work.loc[middle]
    if selected.duplicated(subset=keys).any():
        raise ValueError("MAD center windows overlap on the same timeline.")
    return selected.sort_values(keys).reset_index(drop=True)


def score_mad_recording(
    predictions: pd.DataFrame,
    reference_arousals: pd.DataFrame | None,
    *,
    probabilities_to_events: Callable,
    score_event_overlaps: Callable,
    arousal_thresholds: Sequence[float],
    wake_thresholds: Sequence[float],
) -> tuple[dict[float, dict[str, int]], dict[str, dict[float, np.ndarray]]]:
    """Score one recording at fixed thresholds and return counts for pooling.

    Predictions can be stitched already or include ``window_start`` for stitching.
    Only valid rows are scored when ``valid`` is present. Use original arousal
    intervals for event scoring, restricted to intervals that touch a scored bin.
    An empty reference table denotes a scored recording with no arousals, while
    ``None`` skips event scoring. Per-second confusion matrices count labeled
    bins and use target rows and prediction columns in negative, positive order.

    Returns arousal event counts by threshold and confusion matrices by task and
    threshold. A task with no scored bins or no requested thresholds has no entry
    in its threshold mapping.
    """
    missing = {"task", "time", "target"} - set(predictions.columns)
    if missing:
        raise ValueError(f"MAD recording scoring requires prediction columns {sorted(missing)}.")
    if "patient" in predictions and predictions["patient"].nunique(dropna=False) > 1:
        raise ValueError("Score MAD predictions for one recording at a time.")
    if not all(0 <= threshold <= 1 for threshold in (*arousal_thresholds, *wake_thresholds)):
        raise ValueError("MAD scoring thresholds must be probabilities in [0, 1].")

    rows = predictions.loc[predictions["task"].isin(["arousal", "wake"])]
    rows = stitch_mad_predictions(rows) if "window_start" in rows else rows.assign(time=pd.to_datetime(rows["time"]))
    if "valid" in rows:
        rows = rows.loc[rows["valid"].eq(True)]

    event_counts = {}
    confusion_matrices: dict[str, dict[float, np.ndarray]] = {"arousal": {}, "wake": {}}
    for task, thresholds, max_gap, min_duration in (
        ("arousal", arousal_thresholds, "10s", "3s"),
        ("wake", wake_thresholds, "15s", "15s"),
    ):
        timeline = rows.loc[rows["task"].eq(task)].sort_values("time")
        if timeline.empty or len(thresholds) == 0:
            continue
        times = pd.DatetimeIndex(timeline["time"])
        targets = timeline["target"]
        labeled = targets.notna().to_numpy()
        if (task == "wake" and not labeled.all()) or not targets.loc[labeled].isin([0, 1]).all():
            raise ValueError(f"MAD {task} targets must be binary on scored bins.")
        target = targets.loc[labeled].to_numpy(dtype=np.int64)

        reference = reference_arousals if task == "arousal" else None
        if reference is not None:
            missing = {"Starttime", "Endtime"} - set(reference.columns)
            if missing:
                raise ValueError(f"MAD arousal annotations require columns {sorted(missing)}.")
            if not reference.empty:
                starts = pd.DatetimeIndex(reference["Starttime"])
                ends = pd.DatetimeIndex(reference["Endtime"])
                if starts.hasnans or ends.hasnans or starts.tz != ends.tz or not (starts < ends).all():
                    raise ValueError("MAD arousal annotations require valid intervals with positive durations and matching timezones.")
                if (starts.tz is None) != (times.tz is None):
                    raise ValueError("MAD predictions and arousal annotations must agree on timezone awareness.")
                preceding_bins = times.searchsorted(ends, side="left")
                covered = (preceding_bins > 0) & (times[np.maximum(preceding_bins - 1, 0)] + pd.Timedelta(seconds=1) > starts)
                reference = reference.loc[covered]

        for threshold in thresholds:
            events = probabilities_to_events(timeline, probability_column=f"prob__{task}", threshold=threshold, max_gap=max_gap, min_duration=min_duration)
            if reference is not None:
                score = score_event_overlaps(events, reference)
                event_counts[threshold] = {key: int(score[key]) for key in ("tp", "fp", "fn")}

            if target.size:
                changes = np.zeros(len(times) + 1, dtype=np.int64)
                changes[times.searchsorted(pd.DatetimeIndex(events["Starttime"]))] += 1
                changes[times.searchsorted(pd.DatetimeIndex(events["Endtime"]))] -= 1
                predicted = changes[:-1].cumsum() > 0
                confusion_matrices[task][threshold] = np.bincount(2 * target + predicted[labeled], minlength=4).reshape(2, 2)

    return event_counts, confusion_matrices


def select_mad_thresholds(
    predictions: pd.DataFrame,
    reference_arousals: Mapping[str, pd.DataFrame],
    *,
    probabilities_to_events: Callable,
    score_event_overlaps: Callable,
    thresholds: Sequence[float] | None = None,
) -> dict[str, float]:
    """Choose MAD thresholds by pooled arousal event F1 and wake accuracy.

    Args:
        predictions: Validation rows with ``patient``, ``task``, ``time``,
            ``prob__arousal``, ``prob__wake``, and binary wake ``target`` values.
            Rows with ``window_start`` are stitched first. Only valid rows
            are scored when a ``valid`` column is supplied.
        reference_arousals: Original human arousal intervals keyed by patient.
            Use an empty interval table for a scored recording with no arousals.
            Patients absent from the mapping contribute only to wake accuracy.
        thresholds: Candidates for both tasks. Defaults to 0.025 through 0.975
            in steps of 0.025. Ties favor the lowest candidate.

    Returns:
        The selected ``arousal_threshold`` and ``wake_threshold`` and their
        pooled validation ``arousal_f1`` and ``wake_accuracy``.
    """
    required = {"patient", "task", "time", "target", "prob__arousal", "prob__wake"}
    missing = required - set(predictions.columns)
    if missing:
        raise ValueError(f"MAD threshold selection requires prediction columns {sorted(missing)}.")
    candidates = sorted(set(map(float, thresholds))) if thresholds is not None else [index / 40 for index in range(1, 40)]
    if not candidates or not all(0 <= threshold <= 1 for threshold in candidates):
        raise ValueError("MAD threshold candidates must be a nonempty sequence of probabilities in [0, 1].")

    arousal_totals: dict[float, Counter] = {}
    wake_totals = {threshold: np.zeros((2, 2), dtype=np.int64) for threshold in candidates}
    for patient, recording in predictions.groupby("patient", sort=False, dropna=False):
        reference = reference_arousals.get(patient)
        event_counts, confusion_matrices = score_mad_recording(
            recording, reference, probabilities_to_events=probabilities_to_events, score_event_overlaps=score_event_overlaps, arousal_thresholds=candidates if reference is not None else (), wake_thresholds=candidates,
        )
        for threshold, counts in event_counts.items():
            arousal_totals.setdefault(threshold, Counter()).update(counts)
        for threshold, confusion in confusion_matrices["wake"].items():
            wake_totals[threshold] += confusion

    if not arousal_totals or not wake_totals[candidates[0]].any():
        raise ValueError("MAD threshold selection requires validation predictions for scored arousal recordings and wake targets.")

    arousal_scores = {}
    for threshold, counts in arousal_totals.items():
        tp, fp, fn = counts["tp"], counts["fp"], counts["fn"]
        arousal_scores[threshold] = 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0
    wake_scores = {threshold: accuracy_from_confusion_matrix(confusion) for threshold, confusion in wake_totals.items()}

    arousal_threshold = max(arousal_scores, key=arousal_scores.__getitem__)
    wake_threshold = max(wake_scores, key=wake_scores.__getitem__)
    return {
        "arousal_threshold": arousal_threshold,
        "wake_threshold": wake_threshold,
        "arousal_f1": arousal_scores[arousal_threshold],
        "wake_accuracy": wake_scores[wake_threshold],
    }


def evaluate_mad(validation_recordings, test_recordings, *, probabilities_to_events: Callable, score_event_overlaps: Callable, package_name: str, dataset_label: str, fold=None) -> dict:
    """Select validation thresholds and stream test metrics without dataset I/O.

    Each iterable yields (patient, prediction_frame, original_arousal_table).
    Prediction frames carry patient/task/time/target/prob__* columns and may
    carry valid and window_start. Evaluation labels retain N1 arousals.
    Reference tables contain original Starttime/Endtime intervals.
    """
    frames, references = [], {}
    coverage = {role: Counter(scored_recordings=0, valid_arousal_seconds=0, valid_wake_seconds=0) for role in ('validation', 'test')}
    seen = {'validation': set(), 'test': set()}

    def recordings(source, role):
        for patient, frame, reference in source:
            if patient in seen[role] or patient in seen['validation' if role == 'test' else 'test']:
                raise ValueError('Validation and test recordings must be unique and disjoint.')
            if 'patient' not in frame or not frame['patient'].eq(patient).all():
                raise ValueError('Prediction patient identifiers must match the recording identifier.')
            seen[role].add(patient)
            if reference is None:
                raise ValueError('Evaluation requires original arousal references; use an empty table for no events.')
            rows = stitch_mad_predictions(frame) if 'window_start' in frame else frame.copy()
            if 'valid' in rows:
                rows = rows.loc[rows['valid'].eq(True)]
            if rows.empty:
                continue
            coverage[role]['scored_recordings'] += 1
            for task in ('arousal', 'wake'):
                coverage[role][f'valid_{task}_seconds'] += int(rows['task'].eq(task).sum())
            yield patient, rows, reference

    for patient, frame, reference in recordings(validation_recordings, 'validation'):
        frames.append(frame)
        references[patient] = reference
    if not frames:
        raise ValueError('Validation produced no valid predictions.')
    helpers = dict(probabilities_to_events=probabilities_to_events, score_event_overlaps=score_event_overlaps)
    selection = select_mad_thresholds(pd.concat(frames, ignore_index=True), references, **helpers)
    del frames, references
    thresholds = {task: selection[f'{task}_threshold'] for task in ('arousal', 'wake')}
    totals = Counter(tp=0, fp=0, fn=0)
    matrices = {task: np.zeros((2, 2), dtype=np.int64) for task in thresholds}
    for _, frame, reference in recordings(test_recordings, 'test'):
        events, counts = score_mad_recording(frame, reference, arousal_thresholds=[thresholds['arousal']], wake_thresholds=[thresholds['wake']], **helpers)
        totals.update(events.get(thresholds['arousal'], {}))
        for task, threshold in thresholds.items():
            if threshold in counts[task]:
                matrices[task] += counts[task][threshold]
    if any(not matrix.any() for matrix in matrices.values()):
        raise ValueError('Test requires scored seconds for both tasks.')

    def arousal_metrics(counts):
        tp, fp, fn = (int(counts[key]) for key in ('tp', 'fp', 'fn'))
        return {**counts, 'precision': tp / (tp + fp) if tp + fp else 0.0, 'recall': tp / (tp + fn) if tp + fn else 0.0, 'f1': 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0}

    seconds = {task: dict(zip(('tn', 'fp', 'fn', 'tp'), matrix.ravel().tolist())) for task, matrix in matrices.items()}
    specificity, recall = recall_from_confusion_matrix(matrices['wake'])
    return {
        'record_type': 'aggregate', 'analysis': 'mad', 'package': package_name, 'dataset': dataset_label, 'fold': fold,
        'thresholds': thresholds,
        'validation': {'arousal_event_f1': selection['arousal_f1'], 'wake_accuracy': selection['wake_accuracy'], 'coverage': dict(coverage['validation'])},
        'test': {'arousal_event': arousal_metrics(totals), 'arousal_second': arousal_metrics(seconds['arousal']), 'wake_second': {**seconds['wake'], 'specificity': float(specificity), 'recall': float(recall), 'accuracy': float(accuracy_from_confusion_matrix(matrices['wake']))}, 'coverage': dict(coverage['test'])},
    }
