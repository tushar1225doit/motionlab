import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from networks import ConfigurableMLP, CNN1D, ModalityDropout, simulate_missing_modality
from dataset import load_split


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

from sklearn.metrics import f1_score
import time
import copy

# Training function with early stopping
def train_with_early_stopping(model, train_loader, val_loader,
                              epochs=30, patience=5, lr=0.001):

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    history = {
        "train_loss": [],
        "val_loss": [],
        "train_acc": [],
        "val_acc": [],
        "val_f1": []
    }

    best_val_loss = float("inf")
    counter = 0

    start_time = time.time()

    for epoch in range(epochs):

        # Training phase
        model.train()
        train_loss = 0
        train_correct = 0

        for X, y in train_loader:

            X, y = X.to(device), y.to(device)

            optimizer.zero_grad()
            outputs = model(X)
            loss = criterion(outputs, y)
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * X.size(0)
            train_correct += (outputs.argmax(1) == y).sum().item()

        train_loss /= len(train_loader.dataset)
        train_acc = 100 * train_correct / len(train_loader.dataset)

        # Validation phase
        model.eval()
        val_loss = 0
        val_correct = 0

        predictions = []
        actual_labels = []

        with torch.no_grad():

            for X, y in val_loader:

                X, y = X.to(device), y.to(device)

                outputs = model(X)
                loss = criterion(outputs, y)

                predicted = outputs.argmax(1)

                val_loss += loss.item() * X.size(0)
                val_correct += (predicted == y).sum().item()

                predictions.extend(predicted.cpu().numpy())
                actual_labels.extend(y.cpu().numpy())

        val_loss /= len(val_loader.dataset)
        val_acc = 100 * val_correct / len(val_loader.dataset)

        # Calculate macro F1-score
        val_f1 = f1_score(
            actual_labels, predictions,
            average="macro", zero_division=0
        )

        # Store performance history
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)
        history["val_f1"].append(val_f1)

        # Model checkpointing and early stopping
        if val_loss < best_val_loss:

            best_val_loss = val_loss
            best_weights = copy.deepcopy(model.state_dict())
            best_epoch = epoch + 1
            counter = 0

        else:
            counter += 1

        if counter >= patience:
            print(f"Early stopping at epoch {epoch + 1}")
            break

    # Restore best model weights
    model.load_state_dict(best_weights)

    training_time = time.time() - start_time

    # Store results from the selected checkpoint
    results = {
        "Best Epoch": best_epoch,
        "Epochs Trained": len(history["val_loss"]),
        "Val Loss": best_val_loss,
        "Val Accuracy (%)": history["val_acc"][best_epoch - 1],
        "Val Macro F1": history["val_f1"][best_epoch - 1],
        "Training Time (s)": training_time
    }

    return history, results

def run(archive, save_dir, smoke=False):
    save_dir.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(3)
    X_train, y_train, subject_train = load_split(archive, "train")
    val_participants = np.random.default_rng(42).choice(np.unique(subject_train), 4, replace=False)
    mask = np.isin(subject_train, val_participants)
    train_mean = X_train[~mask].mean(axis=(0,2),keepdims=True)
    train_std = X_train[~mask].std(axis=(0,2),keepdims=True)

    def loader(selected, shuffle):
        ids = np.flatnonzero(selected)
        if smoke:
            ids = np.random.default_rng(42).choice(ids,128,replace=False)
        x = torch.from_numpy((X_train[ids] - train_mean)/train_std)
        y = torch.tensor(y_train[ids]-1,dtype=torch.long)
        return DataLoader(TensorDataset(x,y),batch_size=64,shuffle=shuffle)

    train_loader = loader(~mask, True)
    val_loader = loader(mask, False)
    epochs = 1 if smoke else 30
    # Define candidate network depths
    layer_options = [1, 2, 3]

    # Store experimental results, models and training histories
    depth_results = []
    depth_models = {}
    depth_histories = {}

    # Train each CNN configuration
    for layers in layer_options:

        print(f"\nTraining CNN with {layers} convolutional layer(s)")

        # Set random seed
        torch.manual_seed(42)

        # Initialise CNN
        model = CNN1D(
            num_layers=layers,
            num_filters=32,
            kernel_size=4
        ).to(device)

        # Count trainable parameters
        params = sum(
            p.numel() for p in model.parameters()
            if p.requires_grad
        )

        # Reset seed for consistent training sample order
        torch.manual_seed(42)

        # Train model with early stopping
        history, results = train_with_early_stopping(
            model,
            train_loader,
            val_loader,
            epochs=epochs,
            patience=5,
            lr=0.001
        )

        # Store trained model and history
        depth_models[layers] = model
        depth_histories[layers] = history

        # Store experimental results
        depth_results.append({
            "Layers": layers,
            "Filters": 32,
            "Kernel Size": 4,
            "Parameters": params,
            **results
        })

    # Convert results into DataFrame
    depth_df = pd.DataFrame(depth_results)

    # Display comparison table
    print(depth_df.round(4))

    # Select best network depth using validation macro F1
    best_depth = int(
        depth_df.loc[depth_df["Val Macro F1"].idxmax(), "Layers"]
    )

    print("\nSelected number of convolutional layers:", best_depth)

    # Define candidate filter counts
    filter_options = [16, 32, 64, 128]

    # Store results, models and training histories
    filter_results = []
    filter_models = {}
    filter_histories = {}

    for filters in filter_options:

        print(f"\nEvaluating CNN with {filters} filters per layer")

        # Reuse the previously trained 32-filter model
        if filters == 32:

            print("Reusing model from depth experiment")

            filter_models[filters] = depth_models[best_depth]
            filter_histories[filters] = depth_histories[best_depth]

            previous_result = depth_df.loc[
                depth_df["Layers"] == best_depth
            ].iloc[0].to_dict()

            filter_results.append(previous_result)

            continue

        # Set random seed
        torch.manual_seed(42)

        # Initialise CNN with selected depth
        model = CNN1D(
            num_layers=best_depth,
            num_filters=filters,
            kernel_size=4
        ).to(device)

        # Count trainable parameters
        params = sum(
            p.numel() for p in model.parameters()
            if p.requires_grad
        )

        # Ensure consistent training sample order
        torch.manual_seed(42)

        # Train model with early stopping
        history, results = train_with_early_stopping(
            model,
            train_loader,
            val_loader,
            epochs=epochs,
            patience=5,
            lr=0.001
        )

        # Store trained model and history
        filter_models[filters] = model
        filter_histories[filters] = history

        # Store experimental results
        filter_results.append({
            "Layers": best_depth,
            "Filters": filters,
            "Kernel Size": 4,
            "Parameters": params,
            **results
        })

    # Create results DataFrame
    filter_df = pd.DataFrame(filter_results)

    # Convert count columns to integers
    int_columns = [
        "Layers", "Filters", "Kernel Size",
        "Parameters", "Best Epoch", "Epochs Trained"
    ]

    filter_df[int_columns] = filter_df[int_columns].astype(int)

    # Display results
    print(filter_df.round(4))

    # Select best filter count
    best_filters = int(
        filter_df.loc[
            filter_df["Val Macro F1"].idxmax(), "Filters"
        ]
    )

    print("\nSelected network depth:", best_depth)
    print("Selected filters per layer:", best_filters)

    # Define candidate kernel sizes
    kernel_options = [2, 4, 8, 16, 32, 64]

    kernel_results = []
    kernel_models = {}
    kernel_histories = {}

    for kernel in kernel_options:

        print(f"\nEvaluating CNN with kernel size {kernel}")

        # Reuse previously trained kernel size 4
        if kernel == 4:

            print("Reusing model from filter-count experiment")

            kernel_models[kernel] = filter_models[best_filters]
            kernel_histories[kernel] = filter_histories[best_filters]

            previous_result = filter_df.loc[
                filter_df["Filters"] == best_filters
            ].iloc[0].to_dict()

            kernel_results.append(previous_result)
            continue

        # Initialise CNN with selected depth and filters
        torch.manual_seed(42)

        model = CNN1D(
            num_layers=best_depth,
            num_filters=best_filters,
            kernel_size=kernel
        ).to(device)

        # Count trainable parameters
        params = sum(
            p.numel() for p in model.parameters()
            if p.requires_grad
        )

        # Ensure consistent training sample order
        torch.manual_seed(42)

        # Train model with early stopping
        history, results = train_with_early_stopping(
            model,
            train_loader,
            val_loader,
            epochs=epochs,
            patience=5,
            lr=0.001
        )

        # Store trained model and history
        kernel_models[kernel] = model
        kernel_histories[kernel] = history

        kernel_results.append({
            "Layers": best_depth,
            "Filters": best_filters,
            "Kernel Size": kernel,
            "Parameters": params,
            **results
        })

    # Create results DataFrame
    kernel_df = pd.DataFrame(kernel_results)

    # Convert count columns to integers
    int_columns = [
        "Layers", "Filters", "Kernel Size",
        "Parameters", "Best Epoch", "Epochs Trained"
    ]

    kernel_df[int_columns] = kernel_df[int_columns].astype(int)

    # Display experimental results
    print(kernel_df.round(4))

    # Select best kernel size
    best_kernel = int(
        kernel_df.loc[
            kernel_df["Val Macro F1"].idxmax(), "Kernel Size"
        ]
    )

    # Retrieve final selected CNN
    cnn_model = kernel_models[best_kernel]
    cnn_history = kernel_histories[best_kernel]

    # Display selected architecture
    print("\nFinal selected CNN architecture")
    print("Convolutional layers:", best_depth)
    print("Filters per layer:", best_filters)
    print("Kernel size:", best_kernel)

    # Define candidate MLP depths
    mlp_layer_options = [1, 2, 3]

    # Store results, models and training histories
    mlp_depth_results = []
    mlp_depth_models = {}
    mlp_depth_histories = {}

    for layers in mlp_layer_options:

        print(f"\nTraining MLP with {layers} hidden layer(s)")

        # Initialise model
        torch.manual_seed(42)

        model = ConfigurableMLP(
            num_layers=layers,
            num_neurons=64
        ).to(device)

        # Count trainable parameters
        params = sum(
            p.numel() for p in model.parameters()
            if p.requires_grad
        )

        # Ensure consistent training sample order
        torch.manual_seed(42)

        # Reuse existing training function
        history, results = train_with_early_stopping(
            model,
            train_loader,
            val_loader,
            epochs=epochs,
            patience=5,
            lr=0.001
        )

        # Store model and training history
        mlp_depth_models[layers] = model
        mlp_depth_histories[layers] = history

        # Store experimental results
        mlp_depth_results.append({
            "Layers": layers,
            "Neurons": 64,
            "Parameters": params,
            **results
        })

    # Create results DataFrame
    mlp_depth_df = pd.DataFrame(mlp_depth_results)

    # Display results
    print(mlp_depth_df.round(4))

    # Select best MLP depth
    best_mlp_depth = int(
        mlp_depth_df.loc[
            mlp_depth_df["Val Macro F1"].idxmax(), "Layers"
        ]
    )

    print("\nSelected MLP depth:", best_mlp_depth)

    # Define candidate neuron counts
    neuron_options = [32, 64, 128, 256]

    mlp_width_results = []
    mlp_width_models = {}
    mlp_width_histories = {}

    for neurons in neuron_options:

        print(f"\nEvaluating MLP with {neurons} neurons")

        # Reuse previously trained 64-neuron model
        if neurons == 64:

            print("Reusing model from depth experiment")

            mlp_width_models[neurons] = mlp_depth_models[best_mlp_depth]
            mlp_width_histories[neurons] = mlp_depth_histories[best_mlp_depth]

            previous_result = mlp_depth_df.loc[
                mlp_depth_df["Layers"] == best_mlp_depth
            ].iloc[0].to_dict()

            mlp_width_results.append(previous_result)
            continue

        # Initialise model
        torch.manual_seed(42)

        model = ConfigurableMLP(
            num_layers=best_mlp_depth,
            num_neurons=neurons
        ).to(device)

        # Count trainable parameters
        params = sum(
            p.numel() for p in model.parameters()
            if p.requires_grad
        )

        # Ensure consistent training sample order
        torch.manual_seed(42)

        # Train model
        history, results = train_with_early_stopping(
            model,
            train_loader,
            val_loader,
            epochs=epochs,
            patience=5,
            lr=0.001
        )

        # Store model and history
        mlp_width_models[neurons] = model
        mlp_width_histories[neurons] = history

        mlp_width_results.append({
            "Layers": best_mlp_depth,
            "Neurons": neurons,
            "Parameters": params,
            **results
        })

    # Create results DataFrame
    mlp_width_df = pd.DataFrame(mlp_width_results)

    int_columns = [
        "Layers", "Neurons", "Parameters",
        "Best Epoch", "Epochs Trained"
    ]

    mlp_width_df[int_columns] = mlp_width_df[int_columns].astype(int)

    print(mlp_width_df.round(4))

    # Select best neuron count
    best_neurons = int(
        mlp_width_df.loc[
            mlp_width_df["Val Macro F1"].idxmax(), "Neurons"
        ]
    )

    # Retrieve final selected MLP
    mlp_model = mlp_width_models[best_neurons]
    mlp_history = mlp_width_histories[best_neurons]

    print("\nSelected MLP architecture")
    print("Hidden layers:", best_mlp_depth)
    print("Neurons:", best_neurons)

    # Ensure reproducibility
    torch.manual_seed(42)

    # Create a new CNN with modality dropout
    robust_cnn = nn.Sequential(
        ModalityDropout(p=0.4, seed=123),

        CNN1D(
            num_layers=best_depth,
            num_filters=best_filters,
            kernel_size=best_kernel
        )
    ).to(device)

    # Reset seed for training
    torch.manual_seed(42)

    # Train using the existing training function
    robust_history, robust_results = train_with_early_stopping(
        robust_cnn,
        train_loader,
        val_loader,
        epochs=epochs,
        patience=5,
        lr=0.001
    )

    # Display training results
    print(pd.DataFrame([robust_results]).round(4))


    # Save models and experimental information
    checkpoint = {
        # Trained model weights
        "mlp_weights": mlp_model.state_dict(),
        "cnn_weights": cnn_model.state_dict(),
        "robust_cnn_weights": robust_cnn.state_dict(),

        # Selected hyperparameters
        "best_depth": int(best_depth),
        "best_filters": int(best_filters),
        "best_kernel": int(best_kernel),
        "best_mlp_depth": int(best_mlp_depth),
        "best_neurons": int(best_neurons),
        "modality_dropout": 0.4,

        # Training histories
        "mlp_history": mlp_history,
        "cnn_history": cnn_history,
        "robust_history": robust_history,

        # Preprocessing information
        "train_mean": torch.as_tensor(train_mean),
        "train_std": torch.as_tensor(train_std),
        "val_participants": torch.as_tensor(val_participants),

        # Reproducibility
        "random_seed": 42,
        "dropout_seed": 123,
        "pytorch_version": str(torch.__version__)
    }

    # Save checkpoint
    checkpoint["smoke_test"] = smoke
    torch.save(checkpoint, save_dir / "har_models.pt")

    # Save hyperparameter tuning results
    depth_df.to_csv(save_dir / "cnn_depth.csv", index=False)
    filter_df.to_csv(save_dir / "cnn_filters.csv", index=False)
    kernel_df.to_csv(save_dir / "cnn_kernels.csv", index=False)
    mlp_depth_df.to_csv(save_dir / "mlp_depth.csv", index=False)
    mlp_width_df.to_csv(save_dir / "mlp_width.csv", index=False)

    print("Models and experimental results saved successfully.")
    print("Location:", save_dir)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the five staged searches and modality dropout training.")
    parser.add_argument("archive",type=Path)
    parser.add_argument("output",type=Path,help="New directory for the trained checkpoint and CSVs")
    parser.add_argument("--smoke",action="store_true",help="One epoch per candidate on 128 samples per split for software checks only")
    args = parser.parse_args()
    run(args.archive,args.output,args.smoke)
