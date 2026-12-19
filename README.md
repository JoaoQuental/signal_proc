# Spoken Calculator

Follow these steps from the repository root to prepare the data, train a model,
and try it in the dashboard.

## 0. Authors
- up202006605 - João António Malva 
- up202307755 - João Quental
- up202303695 - Rodrigo Soares
- up202600814 - Sina Mirheydari

## 1. Prepare Python and download the data

Create and activate a virtual environment, install dependencies, and run the
dataset script. It downloads and extracts the train, validation, and test WAVs
under `data/dataset`, then generates extra training clips. The repository
includes the required `data/metadata/dataset_info.csv`; an internet connection
is needed for the download.

**Linux / macOS**

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python3 full_dataset_download_script.py
```

**Windows PowerShell**

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python full_dataset_download_script.py
```

If you use Windows Command Prompt, activate the environment with
`.venv\Scripts\activate.bat` instead.

## 2. Select the notebook kernel

Open either notebook in VS Code. Use **Select Kernel** (top right) >
**Python Environments** > `.venv`. In other Jupyter clients, select the Python
interpreter inside `.venv` as the notebook kernel.

## 3. Explore data and train a model

Run the notebooks from the repository root, in this order:

1. Run all cells in `spoken_calc_eda.ipynb` for data exploration.
2. Run all cells in `spoken_calc_training.ipynb` for data preparation and
   training. The notebook exports the selected model near its end.

The training notebook supports `random_forest`, `mlp`, and `cnn` through
`MODEL_TYPE`, with `FEATURE_TYPE` controlling the input features. Its defaults
are `cnn`, `frame_frequency`, and 5,000 clips per word
(`MAX_CLIPS_PER_WORD`) - all of these defaults aren't fixed, the user can set them up in the first code cell of `spoken_calc_training.ipynb`. Random Forest and MLP use fixed-length features; CNN
supports log-Mel or frame-frequency inputs and requires PyTorch. Change the
model or feature settings and rerun the notebook from the top to compare
configurations. The test split is kept separate for final evaluation.

## 4. Try the model in the frontend

After the notebook exports a model, start the Streamlit dashboard from the
repository root with the virtual environment active:

```bash
streamlit run app.py
```

Open the local URL printed by Streamlit. Choose an available model in
**Recognition model**, then upload one or more WAV files or record an utterance
with the microphone and analyze it. The dashboard supports live testing of a
complete recording; it does not perform streaming transcription.

### Pre-trained models in the delivery

The delivered `models/` folder already contains trained models. All of them were
trained with 5,000 clips per word (`MAX_CLIPS_PER_WORD = 5000`), so you can try
the dashboard without training first.

| File | Model | Features | In delivery |
| --- | --- | --- | --- |
| `default_tier1_frame_frequency_cnn.joblib` | CNN | Frame-frequency | Yes (default) |
| `tier1_cnn.joblib` | CNN | Log-Mel | Yes |
| `tier1_frame_frequency_cnn.joblib` | CNN | Frame-frequency | Yes |
| `tier1_mlp.joblib` | MLP | MFCC | Yes |
| `tier1_time_domain_mlp.joblib` | MLP | Time-domain | Yes |
| `tier1_global_frequency_mlp.joblib` | MLP | Global frequency | Yes |
| `tier1_combined_time_frequency_mlp.joblib` | MLP | Combined time-frequency | Yes |
| `tier1_mfcc_random_forest.joblib` | Random Forest | MFCC | No |
| `tier1_time_domain_random_forest.joblib` | Random Forest | Time-domain | No |
| `tier1_global_frequency_random_forest.joblib` | Random Forest | Global frequency | No |
| `tier1_combined_time_frequency_random_forest.joblib` | Random Forest | Combined time-frequency | No |

- **Default model:** `default_tier1_frame_frequency_cnn.joblib`, a frame-frequency
  CNN trained with 5,000 clips per word. It gives the best results of the
  delivered models and is selected by default in the dashboard.
- **Random Forest models are not in the delivery.** They are much heavier and
  would exceed the 100 MB limit of the delivery zip. To test them, train them
  locally with the training notebook by setting `MODEL_TYPE` to `random_forest`.

## Project structure

```text
signal_proc/
├── app.py
├── full_dataset_download_script.py
├── requirements.txt
├── spoken_calc.ipynb
├── spoken_calc_training.ipynb
├── context/                         # project reference documents
├── src/                             # audio, data, feature, and model helpers
├── data/
│   ├── dataset/
│   │   ├── train/<word>/*.wav
│   │   ├── validation/<word>/*.wav
│   │   └── test/<word>/*.wav
│   ├── extra/                       # generated extra training data
│   ├── metadata/dataset_info.csv
│   └── raw/                         # source files and archives
└── models/                          # artifacts exported by the training notebook
```

## Project and data notes

- Each split has one folder per spoken-word label, containing Common Voice WAV
  files. The dataset files are large and are not stored in the repository.
- Reusable data-loading and preprocessing helpers are in `src/`.
- The notebook saves model artifacts in `models/`: Random Forest as
  `tier1_mfcc_random_forest.joblib`, MLP as `tier1_mlp.joblib`, and CNN as
  `tier1_cnn.joblib` (or `tier1_frame_frequency_cnn.joblib` for frame-frequency
  features). The dashboard does not train models when it starts.
- The dashboard lists the protected default model
  `models/default_tier1_frame_frequency_cnn.joblib` first and selects it by
  default. Retraining the frame-frequency CNN writes to
  `models/tier1_frame_frequency_cnn.joblib`, so the default artifact remains
  available alongside newly trained models.
- The dashboard's labeled evaluation view uses the validation split by default
  and reports accuracy, macro-F1, per-word recall, support, and a confusion
  matrix. Use the test split for final evaluation.

