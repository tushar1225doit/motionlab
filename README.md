# MotionLab

How well can a phone recognise an activity when one motion sensor fails? MotionLab compares an MLP, a 1D CNN and a CNN trained with modality dropout. The dashboard lets you disable a sensor and inspect how predictions change for the same 2.56-second window.

![Animated activity example, signals and model results](docs/dashboard.png)

## Findings

Macro F1 on 2,947 held-out UCI HAR windows, with the same observations under each condition.

| Model | Both sensors | No accelerometer | No gyroscope |
|---|---:|---:|---:|
| MLP | 0.8644 | 0.4006 | 0.3502 |
| Standard CNN | **0.9107** | 0.4320 | 0.5107 |
| Robust CNN | 0.9038 | **0.6293** | **0.8277** |

Modality dropout reduced the average F1 drop from 0.4394 to 0.1753, a 60.1% reduction when both failure scenarios receive equal weight. With both sensors present the robust CNN scored 0.0069 below the standard CNN. These results cover one training run per selected model and simulated outages. Physical sensor faults and other device placements remain untested.

## Try it locally

Use Python 3.12 in a dedicated environment. Run from the folder containing app.py.

```bash
python -m pip install -r requirements.txt
python -m unittest -v
python -m streamlit run app.py --server.address 127.0.0.1
```

Open [the dashboard](http://localhost:8501). The six examples, signal charts, animations and recorded benchmark work without weights. For single-window predictions place your own trusted checkpoint in models/har_models.pt before starting. Git and Docker builds exclude that file. Training instructions appear below.

Choose Walking, enable just the accelerometer and inspect the three predictions. The animation illustrates the known sample label. Macro F1 describes the entire test set. Softmax scores apply only to the selected window and are uncalibrated.

## Input and API

Download a sample CSV from the sidebar for a template. Each raw window contains 128 rows at 50 Hz with total_acc_x, total_acc_y, total_acc_z in g followed by body_gyro_x, body_gyro_y, body_gyro_z in rad/s. Match the UCI sensor placement and preprocessing. Both sensor groups must be supplied for simulated masking. The pipeline standardises using training statistics and then sets missing channels to zero.

To run the optional FastAPI service, use `python -m uvicorn api:app --host 127.0.0.1` in a second terminal and visit [API docs](http://127.0.0.1:8000/docs). POST /predict accepts samples in the order above and condition complete, missing_acc or missing_gyro. Without weights it returns HTTP 503. Both interfaces share pipeline.py.

## Docker and CI

Stop any processes using ports 8501 and 8000, then run `docker compose up --build` with Docker Desktop or Docker Engine and Compose installed. The dashboard and API read models/ through a read-only mount. Use `docker compose down` to stop them. The GitHub Actions workflow builds the services, runs the test suite without private weights and checks both endpoints on pushes and pull requests.

## Reproduce the research

Download the original [UCI HAR archive](https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip) and save it as data/har.zip. Keep the nested ZIP intact.

```bash
python train.py data/har.zip runs/candidate
python evaluate.py data/har.zip runs/candidate/results --models runs/candidate
```

Use a new training directory each time. Copy the resulting har_models.pt to models/ for local inference. To evaluate an existing checkpoint run `python evaluate.py data/har.zip runs/check`. The app shows the original benchmark.csv independently of the checkpoint. To regenerate that file for your current weights run `python verify.py data/har.zip`. The Overview tables in reports/ document the original experiment. Training may vary with hardware and library versions.

The split reserves four training participants for validation. Each candidate restores the lowest validation loss epoch. Validation Macro F1 selects CNN depth, filters and kernel size, then MLP depth and width. The robust CNN masks one sensor group in 40% of training examples. See [evaluation](reports/evaluation.csv), [degradation](reports/degradation.csv) and [confusion matrices](reports/confusion_matrices.svg).

## Attribution

Tushar Galhotra · Applied Data Science · Malmö University

[Human Activity Recognition Using Smartphones](https://doi.org/10.24432/C54S4K), Anguita et al., UCI Machine Learning Repository, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The six example CSVs transpose selected inertial channels from zero-based test indices 79, 133, 109, 31, 0 and 55.
