import zipfile
import io
import numpy as np
from pipeline import CHANNELS


def load_split(archive, split):
    with zipfile.ZipFile(archive) as outer:
        inner = io.BytesIO(outer.read("UCI HAR Dataset.zip"))
    with zipfile.ZipFile(inner) as z:
        def read(name, dtype=int):
            with z.open(f"UCI HAR Dataset/{split}/{name}_{split}.txt") as f:
                return np.loadtxt(f, dtype=dtype)
        x = np.stack([read("Inertial Signals/"+s,np.float32) for s in CHANNELS],axis=1)
        return x, read("y"), read("subject")
