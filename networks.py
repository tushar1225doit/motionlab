import torch
import torch.nn as nn

class ConfigurableMLP(nn.Module):

    def __init__(self, num_layers, num_neurons):
        super().__init__()

        layers = [nn.Flatten()]
        input_size = 6 * 128

        for i in range(num_layers):

            layers.append(nn.Linear(input_size, num_neurons))
            layers.append(nn.ReLU())

            input_size = num_neurons

        # Classification layer
        layers.append(nn.Linear(input_size, 6))

        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)

class CNN1D(nn.Module):

    def __init__(self, num_layers, num_filters, kernel_size=4):
        super().__init__()

        layers = []
        in_channels = 6

        # Create convolutional blocks dynamically
        for i in range(num_layers):

            layers.append(
                nn.Conv1d(
                    in_channels=in_channels,
                    out_channels=num_filters,
                    kernel_size=kernel_size,
                    padding="same"
                )
            )

            layers.append(nn.ReLU())
            layers.append(nn.MaxPool1d(kernel_size=2))

            # Update input channels for the next layer
            in_channels = num_filters

        # Global average pooling and classification
        layers.append(nn.AdaptiveAvgPool1d(1))
        layers.append(nn.Flatten())
        layers.append(nn.Linear(num_filters, 6))

        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)

class ModalityDropout(nn.Module):

    def __init__(self, p=0.4, seed=123):
        super().__init__()

        self.p = p

        # Separate random generator for sensor masking
        self.generator = torch.Generator().manual_seed(seed)

    def forward(self, x):

        # Apply modality dropout during training only
        if not self.training:
            return x

        # Preserve original measurements
        x = x.clone()

        # Generate one random number per observation
        random_values = torch.rand(
            x.size(0),
            generator=self.generator
        ).to(x.device)

        # Remove accelerometer with 20% probability
        x[random_values < self.p / 2, :3, :] = 0

        # Remove gyroscope with 20% probability
        x[
            (random_values >= self.p / 2) &
            (random_values < self.p), 3:, :
        ] = 0

        return x


def simulate_missing_modality(x, condition="complete"):
    out = x.clone()
    if condition == "missing_acc":
        out[:, :3, :] = 0
    elif condition == "missing_gyro":
        out[:, 3:, :] = 0
    elif condition != "complete":
        raise ValueError(condition)
    return out

def restore_har(folder):
    path = folder / "har_models.pt"
    if not path.is_file():
        raise FileNotFoundError(f"Check the local checkpoint path: {path}")
    ck = torch.load(path, map_location="cpu", weights_only=True)
    required = "best_depth best_filters best_kernel best_mlp_depth best_neurons mlp_weights cnn_weights robust_cnn_weights train_mean train_std".split()
    missing = set(required) - set(ck)
    if missing:
        raise KeyError(f"Missing keys {sorted(missing)}. Found {list(ck)}")
    def cnn():
        return CNN1D(int(ck["best_depth"]), int(ck["best_filters"]), int(ck["best_kernel"]))
    mlp = ConfigurableMLP(int(ck["best_mlp_depth"]), int(ck["best_neurons"]))
    standard = cnn()
    robust = nn.Sequential(ModalityDropout(), cnn())
    mlp.load_state_dict(ck["mlp_weights"], strict=True)
    standard.load_state_dict(ck["cnn_weights"], strict=True)
    weights = ck["robust_cnn_weights"]
    target = robust[1] if "network.0.weight" in weights else robust
    target.load_state_dict(weights, strict=True)
    restored = {"MLP": mlp, "Standard CNN": standard, "Robust CNN": robust}

    for model in restored.values():
        model.eval()
    mean = torch.as_tensor(ck["train_mean"], dtype=torch.float32).reshape(1,6,1)
    std = torch.as_tensor(ck["train_std"], dtype=torch.float32).reshape(1,6,1)
    if not (torch.isfinite(mean).all() and torch.isfinite(std).all() and (std > 0).all()):
        raise ValueError("Invalid training statistics")
    return restored, mean, std
