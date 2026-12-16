"""Run the supported model/feature evaluations in spoken_calc_training.ipynb.

Run from any directory with ``python evaluate/evaluate.py``. Papermill and the
notebook's other dependencies must be installed, and the notebook's data files
must be available in the project directory.
"""

from __future__ import annotations

import json
import re
import tempfile
from html.parser import HTMLParser
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_PATH = PROJECT_ROOT / "spoken_calc_training.ipynb"
RESULTS_PATH = Path(__file__).resolve().with_name("evaluation_results.md")

EVALUATIONS = {
    "MLP": [
        ("mfcc_summary", "MFCC"),
        ("time_domain", "Time Domain"),
        ("global_frequency", "Global Frequency"),
        ("combined_time_frequency", "Combined Time + Frequency"),
    ],
    "Random Forest": [
        ("mfcc_summary", "MFCC"),
        ("time_domain", "Time Domain"),
        ("global_frequency", "Global Frequency"),
        ("combined_time_frequency", "Combined Time + Frequency"),
    ],
    "CNN": [
        ("log_mel", "Log-Mel"),
        ("frame_frequency", "Frame Frequency"),
    ],
}

OUTPUT_CELLS = (
    ("training-model", "Training metrics and per-class recall"),
    ("training-confusion-matrix", "Confusion matrix"),
    ("training-feature-importance", "Feature importance"),
    ("training-save-model", "Model save"),
)


class _HTMLTextExtractor(HTMLParser):
    """Small standard-library fallback for HTML-only notebook outputs."""

    def __init__(self) -> None:
        super().__init__()
        self.parts: list[str] = []

    def handle_data(self, data: str) -> None:
        text = data.strip()
        if text:
            self.parts.append(text)


def _as_text(value: Any) -> str:
    if isinstance(value, list):
        return "".join(str(part) for part in value)
    return str(value)


def _fenced(text: str) -> str:
    """Return a Markdown code block whose fence cannot occur in the content."""
    longest = max((len(run) for run in re.findall(r"`+", text)), default=0)
    fence = "`" * max(3, longest + 1)
    return f"{fence}\n{text.rstrip()}\n{fence}"


def _output_markdown(output: dict[str, Any]) -> str | None:
    output_type = output.get("output_type")
    if output_type == "stream":
        text = _as_text(output.get("text", ""))
        return _fenced(text) if text.strip() else None
    if output_type == "error":
        traceback = "\n".join(output.get("traceback", []))
        return _fenced(traceback) if traceback.strip() else None

    data = output.get("data", {})
    for mime_type in ("text/markdown", "text/plain", "application/json"):
        if mime_type in data:
            text = _as_text(data[mime_type])
            return _fenced(text) if text.strip() else None

    if "text/html" in data:
        parser = _HTMLTextExtractor()
        parser.feed(_as_text(data["text/html"]))
        text = "\n".join(parser.parts)
        return _fenced(text) if text else None

    for mime_type, extension in (
        ("image/png", "png"),
        ("image/jpeg", "jpeg"),
        ("image/svg+xml", "svg+xml"),
    ):
        if mime_type in data:
            encoded = _as_text(data[mime_type])
            return f"![Notebook output](data:image/{extension};base64,{encoded})"

    return None


def _render_cell_outputs(cell: dict[str, Any], label: str) -> str:
    rendered = [
        result
        for output in cell.get("outputs", [])
        if (result := _output_markdown(output)) is not None
    ]
    body = "\n\n".join(rendered) if rendered else "*No textual output captured.*"
    return f"**{label}**\n\n{body}"


def _parameterized_notebook(
    source: dict[str, Any], model_output_dir: Path
) -> dict[str, Any]:
    """Make a temporary notebook with Papermill parameters after setup."""
    notebook = json.loads(json.dumps(source))
    cells = notebook.get("cells", [])
    cell_ids = {cell.get("id") for cell in cells}
    if "evaluation-parameters" in cell_ids:
        raise ValueError("Notebook already contains the evaluation parameter cell")

    setup_index = next(
        (
            index
            for index, cell in enumerate(cells)
            if cell.get("id") == "training-setup"
        ),
        None,
    )
    if setup_index is None:
        raise ValueError("Notebook is missing the 'training-setup' cell")

    save_cell = next(
        (cell for cell in cells if cell.get("id") == "training-save-model"), None
    )
    if save_cell is None:
        raise ValueError("Notebook is missing the 'training-save-model' cell")

    save_source = _as_text(save_cell.get("source", []))
    expected_path = 'MODEL_PATH = Path("models") / model_filename'
    if expected_path not in save_source:
        raise ValueError(
            "Could not redirect the notebook's model artifact path for evaluation"
        )
    save_cell["source"] = save_source.replace(
        expected_path,
        "MODEL_PATH = Path(MODEL_OUTPUT_DIR) / model_filename",
        1,
    )

    parameter_cell = {
        "cell_type": "code",
        "execution_count": None,
        "id": "evaluation-parameters",
        "metadata": {"tags": ["parameters"]},
        "outputs": [],
        "source": [
            'MODEL_TYPE = "cnn"\n',
            'FEATURE_TYPE = "frame_frequency"\n',
            'MODEL_OUTPUT_DIR = "models"\n',
        ],
    }
    cells.insert(setup_index + 1, parameter_cell)

    # Only cells through section 7 are needed; section 8 is unrelated to the
    # requested evaluation output and loads the just-saved artifact again.
    save_index = next(
        index
        for index, cell in enumerate(cells)
        if cell.get("id") == "training-save-model"
    )
    notebook["cells"] = cells[: save_index + 1]

    for cell_id, _ in OUTPUT_CELLS:
        if not any(cell.get("id") == cell_id for cell in notebook["cells"]):
            raise ValueError(f"Notebook is missing expected output cell {cell_id!r}")

    return notebook


def _execute_evaluation(
    papermill: Any,
    notebook_source: dict[str, Any],
    temp_dir: Path,
    model_label: str,
    model_type: str,
    feature_type: str,
) -> list[str]:
    run_name = f"{model_type}-{feature_type}"
    model_output_dir = temp_dir / "models"
    model_output_dir.mkdir(parents=True, exist_ok=True)
    input_path = temp_dir / f"{run_name}-input.ipynb"
    output_path = temp_dir / f"{run_name}-output.ipynb"
    input_path.write_text(
        json.dumps(
            _parameterized_notebook(
                notebook_source, model_output_dir
            ),
            ensure_ascii=False,
            indent=1,
        ),
        encoding="utf-8",
    )

    print(f"Running {model_label} with {feature_type} features...")
    papermill.execute_notebook(
        str(input_path),
        str(output_path),
        parameters={
            "MODEL_TYPE": model_type,
            "FEATURE_TYPE": feature_type,
            "MODEL_OUTPUT_DIR": str(model_output_dir),
        },
        cwd=str(PROJECT_ROOT),
        progress_bar=False,
        log_output=False,
    )

    executed_notebook = json.loads(output_path.read_text(encoding="utf-8"))
    cells_by_id = {cell.get("id"): cell for cell in executed_notebook["cells"]}
    return [
        _render_cell_outputs(cells_by_id[cell_id], label)
        for cell_id, label in OUTPUT_CELLS
    ]


def main() -> None:
    try:
        import papermill
    except ImportError as exc:
        raise SystemExit(
            "Papermill is required. Install project dependencies with "
            "`pip install -r requirements.txt`."
        ) from exc

    if not NOTEBOOK_PATH.is_file():
        raise FileNotFoundError(f"Training notebook not found: {NOTEBOOK_PATH}")
    notebook_source = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))

    temp_root = Path("/tmp/opencode")
    temp_parent = temp_root if temp_root.is_dir() else None
    report_lines = ["# Evaluation Results", ""]

    with tempfile.TemporaryDirectory(
        prefix="spoken-calc-evaluation-", dir=temp_parent
    ) as temp_path:
        temp_dir = Path(temp_path)
        for model_label, features in EVALUATIONS.items():
            report_lines.extend((f"## Model Type: {model_label}", ""))
            for feature_type, feature_label in features:
                outputs = _execute_evaluation(
                    papermill,
                    notebook_source,
                    temp_dir,
                    model_label,
                    model_label.lower().replace(" ", "_"),
                    feature_type,
                )
                report_lines.extend((f"### Feature Type: {feature_label}", ""))
                report_lines.append("\n\n".join(outputs))
                report_lines.append("")

    RESULTS_PATH.write_text("\n".join(report_lines).rstrip() + "\n", encoding="utf-8")
    print(f"Evaluation results written to {RESULTS_PATH}")


if __name__ == "__main__":
    main()
