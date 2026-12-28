# Contract Trap Finder

Standalone Terms & Conditions / Contract Trap Finder built with **PyTorch** and the **CUAD** dataset (`theatticusproject/cuad-qa`). Identifies risky commercial contract clauses across 41 CUAD categories using multi-label classification over sliding-window chunks.

## Repository Structure

```text
contract-trap-finder/
├── AGENTS.md                          # Standing project rules & constraints
├── README.md                          # Project overview and quickstart
├── requirements.txt                   # PyTorch-only dependencies
├── notebooks/
│   └── 01_train_trap_finder.ipynb     # GPU check, CUAD EDA, group split & chunk prep
└── src/
    ├── __init__.py
    ├── prepare_data.py                # Sliding-window chunking & group-aware splits
    └── app.py                         # Placeholder stub for future Gradio/FastAPI UI
```

## Quickstart

```bash
python -m venv .venv
source .venv/bin/activate  # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Open and run [notebooks/01_train_trap_finder.ipynb](notebooks/01_train_trap_finder.ipynb) (targeting **Google Colab T4 GPU with 16 GB VRAM** and **`fp16` mixed precision**) to:

1. Verify GPU availability (`!nvidia-smi`).
2. Load and inspect `theatticusproject/cuad-qa` (using the Parquet conversion branch `refs/convert/parquet` with fallback).
3. Analyze clause category prevalence and class imbalance across the 41 CUAD labels.
4. Build a leak-free **70 / 15 / 15 group-aware split by `contract_id`**.
5. Generate overlapping 512-token chunks (`stride=128`) for `microsoft/deberta-v3-small` and compute `pos_weight` for `torch.nn.BCEWithLogitsLoss`.
6. Persist processed splits, Parquet chunks, label metadata, and checkpoints to **Google Drive** or **Hugging Face Hub** so nothing is lost on runtime reset.

## Key Design Constraints

See [AGENTS.md](AGENTS.md) for the full ruleset:

- PyTorch only (no TensorFlow).
- Group-aware train/val/test split by `contract_id` (verified zero overlap).
- `BCEWithLogitsLoss(pos_weight=...)` computed from training data only.
- Evaluation via **Macro-F1** and **per-class Recall** (never plain accuracy).
- TF-IDF + Logistic Regression baseline before fine-tuning `microsoft/deberta-v3-small`.
- Final deployment model exported as **INT8 dynamically quantized ONNX** for CPU inference.
- Target **Google Colab T4 GPU (16 GB VRAM)** using **`fp16` mixed precision** and persist splits/checkpoints to **Google Drive** or **Hugging Face Hub**.

