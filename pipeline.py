"""One raw UCI HAR window in, three independent model predictions out."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
CHECKPOINT = ROOT / "models" / "har_models.pt"
LABELS = ["Walking", "Upstairs", "Downstairs", "Sitting", "Standing", "Lying"]
CHANNELS = [sensor + axis for sensor in ("total_acc_", "body_gyro_") for axis in "xyz"]
CONDITIONS = ["complete", "missing_acc", "missing_gyro"]


def validate(values):
    raw = np.asarray(values, dtype=np.float32)
    if raw.shape != (128, 6) or not np.isfinite(raw).all():
        raise ValueError("Expected 128 rows of six finite raw sensor values.")
    return raw


def read_window(source):
    frame = pd.read_csv(source, nrows=129)
    if sorted(frame.columns) != sorted(CHANNELS):
        raise ValueError("Use these six headers in your CSV: " + ", ".join(CHANNELS))
    return validate(frame[CHANNELS])


class Predictor:
    def __init__(self, folder=CHECKPOINT.parent):
        from networks import restore_har
        self.models, self.mean, self.std = restore_har(folder)

    def predict(self, values, condition="complete"):
        import torch
        from networks import simulate_missing_modality
        raw = torch.from_numpy(validate(values)).T.unsqueeze(0)
        x = simulate_missing_modality((raw - self.mean) / self.std, condition)
        results = []
        with torch.inference_mode():
            for name, model in self.models.items():
                logits = model(x)
                if logits.shape != (1, 6) or not torch.isfinite(logits).all():
                    raise ValueError("Invalid model output")
                scores = logits.softmax(1)[0]
                results.append(dict(model=name, activity=LABELS[int(scores.argmax())],
                                    score=float(scores.max())))
        return results
