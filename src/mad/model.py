"""MAD components extracted from Sleepwalker reference aa4ee5579d."""

import torch
from torch import nn
from torch.nn import functional as F
from sleepwalker.models.BaseModel import BaseModel, ClassifierModel


class MADBatchNorm(nn.Module):
    """Normalize features over the seconds of each window, including at inference."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(channels))
        self.bias = nn.Parameter(torch.zeros(channels))

    def forward(self, x: torch.Tensor, batch_size: int) -> torch.Tensor:
        # CNN activations also contribute their positions within each second.
        channels = self.weight.numel()
        positions = x.shape[2] if x.ndim == 3 else 1
        windows = x.reshape(batch_size, -1, channels, positions)
        variance, mean = torch.var_mean(windows, dim=(1, 3), correction=0, keepdim=True)
        normalized = (windows - mean) * torch.rsqrt(variance + 1e-4)
        return (normalized * self.weight.view(1, 1, channels, 1) + self.bias.view(1, 1, channels, 1)).reshape_as(x)


class MADResidualBlock(nn.Module):
    """Apply two convolutions and add an identity or downsampling shortcut."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.channel_padding = out_channels - in_channels
        self.downsample = self.channel_padding > 0
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size=9, stride=2 if self.downsample else 1, padding=0 if self.downsample else 4, bias=False)
        self.norm1 = MADBatchNorm(out_channels)
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size=9, padding=4, bias=False)
        self.norm2 = MADBatchNorm(out_channels)

    def forward(self, x: torch.Tensor, batch_size: int) -> torch.Tensor:
        shortcut = x
        if self.downsample:
            shortcut = F.max_pool1d(shortcut, kernel_size=2, stride=2)
            shortcut = F.pad(shortcut, (0, 0, 0, self.channel_padding))
            x = F.pad(x, (3, 4))

        x = F.relu(self.norm1(self.conv1(x), batch_size))
        x = self.norm2(self.conv2(x), batch_size)
        return F.relu(x + shortcut)


class MADSignalBranch(nn.Module):
    """Extract a 64-element feature vector from each one-second signal segment."""

    def __init__(self, in_channels: int) -> None:
        super().__init__()
        self.stem = nn.Conv1d(in_channels, 16, kernel_size=9, padding=4, bias=False)
        self.stem_norm = MADBatchNorm(16)
        self.blocks = nn.ModuleList([
            MADResidualBlock(16, 16),
            MADResidualBlock(16, 16),
            MADResidualBlock(16, 32),
            MADResidualBlock(32, 32),
            MADResidualBlock(32, 64),
            MADResidualBlock(64, 64),
        ])

    def forward(self, x: torch.Tensor, batch_size: int) -> torch.Tensor:
        x = F.relu(self.stem_norm(self.stem(x), batch_size))
        for block in self.blocks:
            x = block(x, batch_size)
        return x.mean(dim=-1)


class MAD(BaseModel, ClassifierModel):
    """Predict arousal and wake logits at one-second resolution from prepared PSG.

    Inputs have shape [batch, samples, 4] and contain EEG, right EOG,
    left EOG, and chin EMG in that order. Each item is an independent window.
    Output classes are ordered as (non-arousal, arousal) and (sleep, wake).
    """

    input_channels = ("eeg", "eog_right", "eog_left", "emg")

    def __init__(self, *, ts_len: int = 300 * 128, sampling_frequency: float = 128) -> None:
        super().__init__()
        if sampling_frequency != 128:
            raise ValueError(f"MAD requires 128 Hz input, got {sampling_frequency} Hz.")
        if not isinstance(ts_len, int) or ts_len < 128 or ts_len % 128 != 0:
            raise ValueError(f"MAD requires a positive whole number of seconds of input at 128 Hz, got ts_len={ts_len}.")

        self.sampling_frequency = 128
        self.ts_len = ts_len
        self.n_channels = len(self.input_channels)
        self.n_seconds = ts_len // self.sampling_frequency

        self.eeg_branch = MADSignalBranch(1)
        self.eog_branch = MADSignalBranch(2)
        self.emg_branch = MADSignalBranch(1)
        self.lstm = nn.LSTM(input_size=192, hidden_size=128, batch_first=True, bidirectional=True)
        self.hidden1 = nn.Linear(256, 128, bias=False)
        self.hidden1_norm = MADBatchNorm(128)
        self.hidden2 = nn.Linear(128, 64, bias=False)
        self.hidden2_norm = MADBatchNorm(64)
        self.arousal_head = nn.Linear(64, 2)
        self.wake_head = nn.Linear(64, 2)
        self.initialize_weights()

    def initialize_weights(self) -> None:
        """Use Glorot initialization and the reference LSTM forget bias."""
        for layer in self.modules():
            if isinstance(layer, (nn.Conv1d, nn.Linear)):
                nn.init.xavier_uniform_(layer.weight)
                if layer.bias is not None:
                    nn.init.zeros_(layer.bias)

        for name, parameter in self.lstm.named_parameters():
            if name.startswith("weight"):
                nn.init.xavier_uniform_(parameter)
            else:
                nn.init.zeros_(parameter)
        with torch.no_grad():
            hidden_size = self.lstm.hidden_size
            self.lstm.bias_ih_l0[hidden_size:2 * hidden_size].fill_(1.0)
            self.lstm.bias_ih_l0_reverse[hidden_size:2 * hidden_size].fill_(1.0)

    def input_spec(self) -> tuple[tuple[int, ...], dict[str, int | str | list[str]]]:
        """Declare the sampling rate, window length, and required channel order."""
        return (1, self.ts_len, self.n_channels), {
            "layout": "BTC",
            "ts_len": self.ts_len,
            "n_channels": self.n_channels,
            "input_channels": list(self.input_channels),
            "sampling_frequency": self.sampling_frequency,
        }

    def compute(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """Return arousal and wake logits shaped [batch, seconds, 2]."""
        if x.ndim != 3 or x.shape[0] == 0 or x.shape[1:] != (self.ts_len, self.n_channels):
            raise ValueError(f"MAD expects a nonempty batch shaped [batch, {self.ts_len}, {self.n_channels}], got {tuple(x.shape)}.")

        batch_size = x.shape[0]
        seconds = x.reshape(-1, self.sampling_frequency, self.n_channels).transpose(1, 2)
        eeg = seconds[:, :1]
        emg = seconds[:, 3:4]
        eog = seconds[:, 1:3].reshape(-1, self.sampling_frequency, 2).transpose(1, 2)

        features = torch.cat([
            self.eeg_branch(eeg, batch_size),
            self.eog_branch(eog, batch_size),
            self.emg_branch(emg, batch_size),
        ], dim=-1)
        features, _ = self.lstm(features.reshape(batch_size, self.n_seconds, self.lstm.input_size))
        features = features.flatten(0, 1)
        features = F.relu(self.hidden1_norm(self.hidden1(features), batch_size))
        features = F.relu(self.hidden2_norm(self.hidden2(features), batch_size))

        return {
            "arousal": self.arousal_head(features).reshape(batch_size, self.n_seconds, 2),
            "wake": self.wake_head(features).reshape(batch_size, self.n_seconds, 2),
        }
