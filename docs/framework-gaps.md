# Framework capabilities deferred from this migration

The unchanged submodule is pinned to `49ef4eeed6948b90b60fc9f4e58f63706204e471`.
Reference implementations below exist in `sleepwalker-tut` commit
`aa4ee5579dcdbddc5af7743043a784d11805a578`. They are not runtime dependencies.

| Capability | Reference symbol / location | Required contract |
| --- | --- | --- |
| Native derivations | `core.signal.resolve_derivation`, `datasets.MROS.resolve_mros_channels` | Resolve stored or electrode-difference signals with matching units and native grids. |
| Full-recording preparation | `BaseDataset.prepare_recording_signals` callback and cache lifecycle | Derive, align and prepare once; overlapping windows slice identical prepared samples; inference clones retain processing. |
| Butterworth design | `core.signal.design_butterworth_bandpass` | `(sampling_frequency, passband, stopband, passband_loss_db, stopband_attenuation_db)` returns SOS coefficients. |
| Reference artifact removal | `core.signal.remove_reference_artifact_rls` | `(target, reference, *, n_weights, forgetting_factor)` returns same-shape residuals. |
| Event conversion | `prediction_transforms.probabilities_to_events` | Frame plus probability column, threshold, resolution, max_gap and min_duration; strict thresholding, half-open intervals, missing bins break continuity. |
| Event scoring | `deployment.evaluation.score_event_overlaps` | Predicted/reference tables; preserve reference any-overlap TP/FP/FN semantics, including many-to-many cases. |
| Window provenance | `deployment.predictions.format_multitask_prediction_batch` | Include each row's original `window_start`; never infer it after merging predictions. |

MAD supplies filter bands, RLS settings, event durations, central-window policy,
and threshold objectives. Generic operations and EDF/data lifecycle belong in
Sleepwalker. Existing `RecordingZScore`, unit conversion, model interfaces,
metrics and callback interfaces are reused directly.

The local evaluator consumes predictions rather than importing CLI dataset
assembly internals. A custom framework evaluation-CLI hook is optional future
integration, not a prerequisite for the local scoring protocol.

No local substitutes, monkey patches, namespace aliases, submodule changes or
unsupported end-to-end configuration are included. Bind future framework
helpers through explicit keyword arguments or `functools.partial`.
