"""Minimal placeholder stub for the future Gradio / FastAPI Contract Trap Finder UI.

Planned architecture:
1. Load the INT8 dynamically quantized ONNX model (`microsoft/deberta-v3-small`
   fine-tuned on CUAD with `BCEWithLogitsLoss(pos_weight=...)`).
2. Chunk incoming contract text using `src.prepare_data.sliding_window_chunk`.
3. Aggregate chunk-level clause probabilities and surface risky ("trap") spans.
4. Expose an API endpoint (FastAPI) and/or interactive web interface (Gradio).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ClausePrediction:
    """Placeholder prediction schema for a flagged contract clause."""

    label: str
    score: float
    char_start: int
    char_end: int
    snippet: str


def load_model(model_dir: str = "models/deberta-v3-small-cuad-int8-onnx") -> Any:
    """Placeholder for loading the INT8 ONNX Runtime inference session."""
    raise NotImplementedError(
        f"ONNX inference loader is not implemented yet (expected model at '{model_dir}')."
    )


def analyze_contract(text: str, threshold: float = 0.5) -> list[ClausePrediction]:
    """Placeholder for running sliding-window trap detection on raw contract text."""
    _ = (text, threshold)
    raise NotImplementedError(
        "Contract analysis pipeline is not implemented yet. "
        "Train and export the INT8 ONNX model via notebooks/01_train_trap_finder.ipynb first."
    )


def main() -> None:
    """Stub CLI entry point for the future Gradio/FastAPI server."""
    print(
        "Contract Trap Finder UI stub.\n"
        "Next steps:\n"
        "  1. Run notebooks/01_train_trap_finder.ipynb to prepare CUAD and train the model.\n"
        "  2. Export the best PyTorch checkpoint to INT8 dynamic quantized ONNX.\n"
        "  3. Wire up FastAPI or Gradio in src/app.py using load_model() and analyze_contract()."
    )


if __name__ == "__main__":
    main()

