# Reference observations

Generated from Sleepwalker `aa4ee5579dcdbddc5af7743043a784d11805a578`, branch
`mad`, using its existing saved checkpoint. Inputs here are synthetic: NumPy
seed 42 for recording channels/probabilities, and explicit label/event tables.
No patient recordings, weights, or generic helper implementations are included.

The pickle files contain only locally generated pandas fixtures. NPZ files
contain numeric input/expected arrays. `event_replay.json` records original
helper observations for each task/threshold; tests replay these observations
rather than implementing generic event conversion or matching.

Ordinary tests use these saved observations directly and run independently
of the reference repository and checkpoint artifacts.
