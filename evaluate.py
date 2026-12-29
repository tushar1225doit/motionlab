import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from networks import ConfigurableMLP, CNN1D, ModalityDropout, simulate_missing_modality
from dataset import load_split

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix
from networks import restore_har

device = torch.device("cpu")

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

# Define reusable evaluation function
@torch.inference_mode()
def evaluate_model(model, loader, condition="complete"):

    # Set model to evaluation mode
    model.eval()

    # Store actual and predicted labels
    y_true = []
    y_pred = []

    # Iterate through all test batches
    for X, y in loader:

        X = X.to(device)

        # Simulate sensor availability
        X = simulate_missing_modality(X, condition)

        # Forward pass
        outputs = model(X)

        # Select the predicted activity
        predictions = outputs.argmax(dim=1)

        # Store results
        y_true.extend(y.cpu().tolist())
        y_pred.extend(predictions.cpu().tolist())

    # Calculate evaluation metrics
    results = {
        "Accuracy": accuracy_score(y_true, y_pred),

        "Macro Precision": precision_score(
            y_true, y_pred, average="macro", zero_division=0
        ),

        "Macro Recall": recall_score(
            y_true, y_pred, average="macro", zero_division=0
        ),

        "Macro F1": f1_score(
            y_true, y_pred, average="macro", zero_division=0
        )
    }

    return results, y_true, y_pred

def run(archive, folder, save_dir):
    torch.set_num_threads(3)
    save_dir.mkdir(parents=True,exist_ok=True)
    models, mean, std = restore_har(folder)
    X,y,_ = load_split(archive,"test")
    assert X.shape == (2947,6,128)
    test_loader = DataLoader(TensorDataset((torch.from_numpy(X)-mean)/std,torch.tensor(y-1,dtype=torch.long)),batch_size=64)
    # Define experimental conditions
    conditions = {
        "Complete": "complete",
        "Missing Accelerometer": "missing_acc",
        "Missing Gyroscope": "missing_gyro"
    }

    # Store evaluation results
    evaluation_results = []

    # Store predictions for confusion matrices
    predictions_store = {}

    # Evaluate each model under each condition
    for model_name, model in models.items():

        for condition_name, condition in conditions.items():

            print(f"Evaluating {model_name} - {condition_name}")

            metrics, y_true, y_pred = evaluate_model(
                model,
                test_loader,
                condition
            )

            # Store performance metrics
            evaluation_results.append({
                "Model": model_name,
                "Condition": condition_name,
                **metrics
            })

            # Store actual and predicted labels
            predictions_store[(model_name, condition_name)] = {
                "y_true": y_true,
                "y_pred": y_pred
            }

    # Convert results into a DataFrame
    evaluation_df = pd.DataFrame(evaluation_results)

    # Display final results
    print(evaluation_df.round(4))

    # Restructure evaluation results
    robustness_df = evaluation_df.pivot(
        index="Model",
        columns="Condition",
        values="Macro F1"
    )

    # Calculate absolute performance degradation
    robustness_df["Acc Missing Drop"] = (
        robustness_df["Complete"]
        - robustness_df["Missing Accelerometer"]
    )

    robustness_df["Gyro Missing Drop"] = (
        robustness_df["Complete"]
        - robustness_df["Missing Gyroscope"]
    )

    # Calculate average performance degradation
    robustness_df["Average Drop"] = (
        robustness_df["Acc Missing Drop"]
        + robustness_df["Gyro Missing Drop"]
    ) / 2

    # Arrange model order
    robustness_df = robustness_df.reindex(
        ["MLP", "Standard CNN", "Robust CNN"]
    )

    print(robustness_df.round(4))

    # Create comparative visualisations
    fig, axes = plt.subplots(1, 2, figsize=(16, 5))

    colors = ["steelblue", "darkorange", "seagreen"]

    # Performance comparison
    robustness_df[
        ["Complete", "Missing Accelerometer", "Missing Gyroscope"]
    ].T.plot(kind="bar", ax=axes[0], color=colors)

    axes[0].set_title("Model Performance Comparison")
    axes[0].set_ylabel("Macro F1-score")
    axes[0].set_xlabel("Sensor Availability")
    axes[0].set_ylim(0, 1.1)

    # Performance degradation
    robustness_df[
        ["Acc Missing Drop", "Gyro Missing Drop", "Average Drop"]
    ].T.plot(kind="bar", ax=axes[1], color=colors)

    axes[1].set_title("Performance Degradation Comparison")
    axes[1].set_ylabel("Macro F1 Drop")
    axes[1].set_xlabel("Missing Modality")
    axes[1].set_ylim(0, 0.65)

    # Format both plots
    for ax in axes:
        ax.tick_params(axis="x", rotation=0)
        ax.grid(axis="y", alpha=0.3)
        ax.set_axisbelow(True)

        for container in ax.containers:
            ax.bar_label(container, fmt="%.3f", fontsize=9)

    plt.tight_layout()

    # Save figure in Google Drive
    plt.savefig(save_dir / "model_robustness.svg",
                bbox_inches="tight")

    plt.close()

    import seaborn as sns
    from sklearn.metrics import confusion_matrix

    # Define activity labels
    activity_labels = [
        "Walking",
        "Upstairs",
        "Downstairs",
        "Sitting",
        "Standing",
        "Lying"
    ]

    # Create a 3 × 3 subplot
    fig, axes = plt.subplots(3, 3, figsize=(18, 15))

    # Generate confusion matrices
    for i, model_name in enumerate(models.keys()):

        for j, condition_name in enumerate(conditions.keys()):

            # Retrieve stored predictions
            results = predictions_store[(model_name, condition_name)]

            y_true = results["y_true"]
            y_pred = results["y_pred"]

            # Calculate normalised confusion matrix
            cm = confusion_matrix(
                y_true,
                y_pred,
                labels=range(6),
                normalize="true"
            )

            # Create heatmap
            sns.heatmap(
                cm,
                annot=True,
                fmt=".1%",
                cmap="Blues",
                xticklabels=activity_labels,
                yticklabels=activity_labels,
                vmin=0,
                vmax=1,
                cbar=False,
                ax=axes[i, j]
            )

            # Set titles and labels
            axes[i, j].set_title(
                f"{model_name} – {condition_name}",
                fontsize=12
            )

            axes[i, j].set_xlabel("Predicted Activity")
            axes[i, j].set_ylabel("Actual Activity")

            axes[i, j].tick_params(axis="x", rotation=45)
            axes[i, j].tick_params(axis="y", rotation=0)

    plt.tight_layout()

    # Save visualisation
    plt.savefig(
        save_dir / "confusion_matrices.svg",
        bbox_inches="tight"
    )

    plt.close()
    evaluation_df.to_csv(save_dir/"evaluation.csv",index=False)
    robustness_df.to_csv(save_dir/"degradation.csv")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("archive",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--models",type=Path,default=Path(__file__).parent/"models")
    args = parser.parse_args()
    run(args.archive,args.models,args.output)
