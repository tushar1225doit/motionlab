"""Reproduce the original evaluation from the UCI outer archive."""
import io
import sys
import zipfile
import numpy as np
import torch
from networks import simulate_missing_modality
from pipeline import CHANNELS, CONDITIONS, Predictor, ROOT
import pandas as pd

def verify(archive):
    torch.set_num_threads(3)
    with zipfile.ZipFile(archive) as outer:
        inner = io.BytesIO(outer.read("UCI HAR Dataset.zip"))
    with zipfile.ZipFile(inner) as z:
        def read(name):
            with z.open("UCI HAR Dataset/test/" + name + "_test.txt") as f:
                return np.loadtxt(f, dtype=np.float32)
        x = torch.from_numpy(np.stack([read("Inertial Signals/"+s) for s in CHANNELS],axis=1))
        y = read("y").astype(int)-1
    assert x.shape==(2947,6,128)
    p = Predictor()
    x = (x-p.mean)/p.std
    rows = []
    with torch.inference_mode():
        for condition in CONDITIONS:
            masked = simulate_missing_modality(x,condition)
            for name,model in p.models.items():
                preds = torch.cat([model(b).argmax(1) for b in masked.split(64)]).numpy()
                cm = np.bincount(y*6+preds,minlength=36).reshape(6,6)
                f1 = (2*cm.diagonal()/(cm.sum(0)+cm.sum(1))).mean()
                rows.append([condition,name,(y==preds).mean(),f1])
                print(condition,name,round(f1,4),flush=True)
    table = pd.DataFrame(rows,columns=['condition','model','accuracy','macro_f1'])
    table.to_csv(ROOT/'benchmark.csv',index=False)
    return table

if __name__ == '__main__':
    verify(sys.argv[1])
