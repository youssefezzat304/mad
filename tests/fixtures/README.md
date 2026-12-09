# Reference observations

Generated from Sleepwalker `aa4ee5579dcdbddc5af7743043a784d11805a578`, branch
`mad`, using its existing saved checkpoint. Inputs here are synthetic: NumPy
seed 42 for recording channels/probabilities, and explicit label/event tables.
No patient recordings, weights, or generic helper implementations are included.

The pickle files contain only locally generated pandas fixtures. NPZ files
contain numeric input/expected arrays. `event_replay.json` records original
helper observations for each task/threshold; tests replay these observations
rather than implementing generic event conversion or matching.

Regenerate with `python tools/reference_fixtures.py`. The command runs the
pinned reference source in a temporary directory, using the reference virtual
environment by default. Override `--reference`, `--python`, or `--checkpoint`
as necessary. It does not change either checkout. Reference runtime dependencies
(including Numba) must be installed in that environment.

Full model observations and extracted checkpoint weights stay under ignored
`artifacts/parity/`. Verify them with `python tools/check_checkpoint.py` in the
local project environment. Ordinary tests require neither these artifacts nor
the reference repository.
