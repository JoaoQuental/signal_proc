# FOLDER STRUCTURE

Your folder structure should look like this (data gathering phase):

(IMPORTANT: download the `/dataset` folders from the zip file in https://drive.google.com/file/d/165dCoOu_y-YQ7UljqWGvP8zSrAoty64l/view?usp=drive_link)
(those files aren't in the repo because they are too big)

```text
spoken_calc/
├── README.md
├── .gitignore
├── src/
│   ├── __init__.py
│   ├── dataset.py
│   └── preprocessing.py
├── context/
│   ├── L1_ Signals[MDSE_Signal_Processing].md
│   ├── L2_ z_transform[MDSE_Signal_Processing].md
│   ├── L3_ frequency_response_and_DFT[MDSE_Signal_Processing].md
│   └── spoken_calculator_project_initial_spec.md
└── data/
    ├── **dataset**/
    │   ├── **train**/
    │   │   ├── and/
    │   │   │   ├── common_voice_en_100020.wav
    │   │   │   ├── common_voice_en_100022.wav
    │   │   │   ├── common_voice_en_100023.wav
    │   │   │   ├── common_voice_en_100026.wav
    │   │   │   └── ...
    │   │   ├── zero/
    │   │   │   ├── common_voice_en_12516789.wav
    │   │   │   ├── common_voice_en_12516867.wav
    │   │   │   ├── common_voice_en_17265371.wav
    │   │   │   ├── common_voice_en_17288345.wav
    │   │   │   └── ...
    │   │   └── ... (one folder per word)
    │   ├── **validation**/
    │   │   ├── and/
    │   │   │   ├── common_voice_en_100248.wav
    │   │   │   ├── common_voice_en_100272.wav
    │   │   │   ├── common_voice_en_100293.wav
    │   │   │   ├── common_voice_en_100302.wav
    │   │   │   └── ...
    │   │   └── ... (one folder per word)
    │   └── **test**/
    │       ├── and/
    │       │   ├── common_voice_en_100035.wav
    │       │   ├── common_voice_en_100039.wav
    │       │   ├── common_voice_en_100171.wav
    │       │   ├── common_voice_en_100263.wav
    │       │   └── ...
    │       └── ... (one folder per word)
    ├── metadata/
    │   ├── dataset_info.csv
    │   └── summary.md
    └── raw/
        ├── audio.tar.gz
        ├── extraction_info.md
        ├── extraction_script.py
        └── splits.tar.gz
```

Each split (**train**, **validation**, **test**) contains one folder per word: `and`, `billion`, `clear`, `divide`, `divided`, `eight`, `eighteen`, `eighty`, `eleven`, `fifteen`, `fifty`, `five`, `forty`, `four`, `fourteen`, `hundred`, `million`, `minus`, `negative`, `nine`, `nineteen`, `ninety`, `one`, `plus`, `point`, `power`, `seven`, `seventeen`, `seventy`, `six`, `sixteen`, `sixty`, `ten`, `the`, `thirteen`, `thirty`, `thousand`, `three`, `times`, `twelve`, `twenty`, `two`, `undo`, and `zero`. Each word folder contains Common Voice `.wav` files.

Reusable helpers live in `src/`: `dataset.py` loads and selects audio clips,
and `preprocessing.py` prepares them for analysis and training.
`spoken_calc.ipynb` is the EDA notebook and uses up to 100 training clips per
Tier 1 word. `spoken_calc_training.ipynb` prepares capped training and
validation data, extracts global and four-bin temporal MFCC features, trains a
class-balanced RandomForest, and maps recognized word sequences to calculator
results. Its
`MAX_CLIPS_PER_WORD` setting defaults to 500. The test split is kept separate
for final evaluation. Run either notebook from the repository root so it can
import `src`.

## Live testing dashboard

Install the project dependencies, run the cells in `spoken_calc_training.ipynb`
through the model-export step, then start the local dashboard from the repository
root:

```powershell
python -m pip install -r requirements.txt
streamlit run app.py
```

The notebook exports the classifier to
`models/tier1_mfcc_random_forest.joblib`; the dashboard does not train a model
at startup. It supports WAV uploads and browser microphone recordings, applies
silence-based word segmentation, and plays back the full recording and each
detected word. It also displays input and processed signals, spectra,
predictions, confidence, the parsed expression/result, and inference latency.
Segmentation thresholds can be adjusted in the interface.

The training notebook exports a model configured for the temporal MFCC features.
Re-run it through the export step to replace a previously trained model; older
26-feature artifacts remain loadable but do not use the temporal features.

The labeled evaluation view uses the validation split by default and reports
accuracy, macro-F1, per-word recall, support, and a confusion matrix. Keep the
test split for final evaluation. The evaluation view expects the extracted data
under `data/dataset` and metadata at `data/metadata/dataset_info.csv`; both paths
can be changed in the interface.

Run the unit tests from the repository root with:

```powershell
python -m unittest discover -s tests -v
```
