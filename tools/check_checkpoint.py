"""Compare local model outputs with exported reference checkpoint observations."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from mad import MAD


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--artifacts', type=Path, default=Path('artifacts/parity'))
    args = parser.parse_args()
    torch.set_num_threads(1)
    model = MAD().eval()
    model.load_state_dict(torch.load(args.artifacts / 'weights.pt', map_location='cpu', weights_only=True), strict=True)
    fixture = np.load(args.artifacts / 'model.npz')
    with torch.inference_mode():
        actual = model(torch.from_numpy(fixture['x']))
    differences = {}
    for task, values in actual.items():
        np.testing.assert_allclose(values.numpy(), fixture[task], rtol=1e-5, atol=1e-6)
        differences[task] = float(np.abs(values.numpy() - fixture[task]).max())
    print(json.dumps({'strict_load': True, 'maximum_absolute_difference': differences}, indent=2))


if __name__ == '__main__':
    main()
