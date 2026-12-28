"""Reusable data preparation helpers for the Contract Trap Finder.

Provides:
- Extraction of CUAD clause category names from QA-formatted questions.
- Conversion of `theatticusproject/cuad-qa` records into contract-level records
  with character-level clause spans.
- Sliding-window chunking compatible with DeBERTa's 512-token context limit.
- Group-aware train/val/test splitting strictly grouped by contract ID
  to prevent cross-split leakage.
- Positive-class weight calculation for `torch.nn.BCEWithLogitsLoss`.
"""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

_QUESTION_CATEGORY_RE = re.compile(r'related to\s+"([^"]+)"', re.IGNORECASE)


@dataclass(frozen=True)
class ClauseSpan:
    """Character-level annotation for a single CUAD clause category."""

    start: int
    end: int
    label: str


def parse_clause_category(question: str) -> str:
    """Extract the CUAD clause category name from a `cuad-qa` question string.

    Example:
        'Highlight the parts (if any) of this contract related to "Renewal Term"
         that should be reviewed by a lawyer. Details: ...'
        -> 'Renewal Term'
    """
    match = _QUESTION_CATEGORY_RE.search(question)
    if match:
        return match.group(1).strip()
    return question.strip()


def build_contract_records(
    rows: Iterable[Mapping[str, Any]],
) -> tuple[pd.DataFrame, list[str]]:
    """Aggregate `cuad-qa` rows into one record per contract with clause spans.

    Each row is expected to contain `title`, `context`, `question`, and `answers`
    (with `text` and `answer_start` lists), matching `theatticusproject/cuad-qa`.

    Returns:
        contracts_df: DataFrame with columns:
            - `contract_id` (str): unique identifier (`title`)
            - `text` (str): full contract text (`context`)
            - `spans` (list[ClauseSpan]): all positive character spans
            - `present_labels` (list[str]): sorted unique labels present in contract
        label_names: Sorted list of all discovered clause categories.
    """
    contracts_text: dict[str, str] = {}
    contracts_spans: dict[str, list[ClauseSpan]] = defaultdict(list)
    all_labels: set[str] = set()

    for row in rows:
        contract_id = str(row["title"])
        context = str(row["context"])
        label = parse_clause_category(str(row["question"]))
        all_labels.add(label)

        if contract_id not in contracts_text:
            contracts_text[contract_id] = context

        answers = row.get("answers") or {}
        texts = answers.get("text") or []
        starts = answers.get("answer_start") or []

        for ans_text, start in zip(texts, starts):
            if not ans_text:
                continue
            start_idx = int(start)
            end_idx = start_idx + len(str(ans_text))
            if start_idx >= 0 and end_idx <= len(context) and end_idx > start_idx:
                contracts_spans[contract_id].append(
                    ClauseSpan(start=start_idx, end=end_idx, label=label)
                )

    label_names = sorted(all_labels)
    records = []
    for contract_id, text in contracts_text.items():
        spans = contracts_spans.get(contract_id, [])
        present_labels = sorted({span.label for span in spans})
        records.append(
            {
                "contract_id": contract_id,
                "text": text,
                "spans": spans,
                "present_labels": present_labels,
            }
        )

    contracts_df = pd.DataFrame(records)
    return contracts_df, label_names


def _span_overlaps_window(
    span: ClauseSpan,
    win_start: int,
    win_end: int,
    min_overlap_chars: int = 1,
    min_overlap_ratio: float = 0.0,
) -> bool:
    """Return True if `span` overlaps `[win_start, win_end)` above thresholds."""
    overlap = min(span.end, win_end) - max(span.start, win_start)
    if overlap < min_overlap_chars:
        return False
    span_len = max(span.end - span.start, 1)
    return (overlap / span_len) >= min_overlap_ratio


def _assign_multilabel_vector(
    spans: Sequence[ClauseSpan],
    win_start: int,
    win_end: int,
    label_to_id: Mapping[str, int],
    min_overlap_chars: int = 1,
    min_overlap_ratio: float = 0.0,
) -> list[int]:
    """Build a multi-hot binary label vector for a character window."""
    labels = [0] * len(label_to_id)
    for span in spans:
        idx = label_to_id.get(span.label)
        if idx is None:
            continue
        if _span_overlaps_window(
            span,
            win_start,
            win_end,
            min_overlap_chars=min_overlap_chars,
            min_overlap_ratio=min_overlap_ratio,
        ):
            labels[idx] = 1
    return labels


def sliding_window_chunk(
    text: str,
    tokenizer: Any,
    contract_id: str,
    max_length: int = 512,
    stride: int = 128,
    spans: Sequence[ClauseSpan] | None = None,
    label_names: Sequence[str] | None = None,
    min_overlap_chars: int = 1,
    min_overlap_ratio: float = 0.0,
) -> list[dict[str, Any]]:
    """Split a contract into overlapping token windows respecting `max_length`.

    Uses a fast Hugging Face tokenizer (`is_fast=True`) with
    `return_overflowing_tokens=True` and `return_offsets_mapping=True` so each
    window retains exact character offsets for multi-label span projection.
    """
    if max_length <= 0:
        raise ValueError("max_length must be positive.")
    if stride < 0 or stride >= max_length:
        raise ValueError("stride must satisfy 0 <= stride < max_length.")
    if not getattr(tokenizer, "is_fast", False):
        raise ValueError(
            "sliding_window_chunk requires a fast tokenizer (is_fast=True) "
            "that supports offset_mapping."
        )

    encoded = tokenizer(
        text,
        truncation=True,
        max_length=max_length,
        stride=stride,
        return_overflowing_tokens=True,
        return_offsets_mapping=True,
        padding=False,
    )

    label_to_id: dict[str, int] | None = None
    if spans is not None:
        if label_names is None:
            raise ValueError("label_names must be provided when spans are passed.")
        label_to_id = {name: i for i, name in enumerate(label_names)}

    chunks: list[dict[str, Any]] = []
    num_chunks = len(encoded["input_ids"])

    for chunk_idx in range(num_chunks):
        offsets = encoded["offset_mapping"][chunk_idx]
        valid_offsets = [(s, e) for s, e in offsets if e > s]
        if not valid_offsets:
            continue

        char_start = min(s for s, _ in valid_offsets)
        char_end = max(e for _, e in valid_offsets)
        chunk: dict[str, Any] = {
            "contract_id": contract_id,
            "chunk_index": chunk_idx,
            "char_start": char_start,
            "char_end": char_end,
            "text": text[char_start:char_end],
            "input_ids": encoded["input_ids"][chunk_idx],
            "attention_mask": encoded["attention_mask"][chunk_idx],
        }

        if spans is not None and label_to_id is not None:
            chunk["labels"] = _assign_multilabel_vector(
                spans=spans,
                win_start=char_start,
                win_end=char_end,
                label_to_id=label_to_id,
                min_overlap_chars=min_overlap_chars,
                min_overlap_ratio=min_overlap_ratio,
            )

        chunks.append(chunk)

    return chunks


def chunk_contracts_dataframe(
    contracts_df: pd.DataFrame,
    tokenizer: Any,
    label_names: Sequence[str],
    max_length: int = 512,
    stride: int = 128,
    min_overlap_chars: int = 1,
    min_overlap_ratio: float = 0.0,
) -> pd.DataFrame:
    """Apply `sliding_window_chunk` across a contract-level DataFrame."""
    all_chunks: list[dict[str, Any]] = []
    for row in contracts_df.itertuples(index=False):
        chunks = sliding_window_chunk(
            text=row.text,
            tokenizer=tokenizer,
            contract_id=row.contract_id,
            max_length=max_length,
            stride=stride,
            spans=row.spans,
            label_names=label_names,
            min_overlap_chars=min_overlap_chars,
            min_overlap_ratio=min_overlap_ratio,
        )
        all_chunks.extend(chunks)

    return pd.DataFrame(all_chunks)


def chunk_text_by_chars(
    text: str,
    contract_id: str,
    max_chars: int = 1800,
    stride_chars: int = 400,
    spans: Sequence[ClauseSpan] | None = None,
    label_names: Sequence[str] | None = None,
    min_overlap_chars: int = 1,
    min_overlap_ratio: float = 0.0,
) -> list[dict[str, Any]]:
    """Lightweight character-based sliding-window fallback (no tokenizer download)."""
    if max_chars <= 0:
        raise ValueError("max_chars must be positive.")
    if stride_chars < 0 or stride_chars >= max_chars:
        raise ValueError("stride_chars must satisfy 0 <= stride_chars < max_chars.")

    label_to_id: dict[str, int] | None = None
    if spans is not None:
        if label_names is None:
            raise ValueError("label_names must be provided when spans are passed.")
        label_to_id = {name: i for i, name in enumerate(label_names)}

    step = max_chars - stride_chars
    text_len = len(text)
    chunks: list[dict[str, Any]] = []

    if text_len == 0:
        return chunks

    chunk_idx = 0
    for start in range(0, text_len, step):
        end = min(start + max_chars, text_len)
        chunk: dict[str, Any] = {
            "contract_id": contract_id,
            "chunk_index": chunk_idx,
            "char_start": start,
            "char_end": end,
            "text": text[start:end],
        }
        if spans is not None and label_to_id is not None:
            chunk["labels"] = _assign_multilabel_vector(
                spans=spans,
                win_start=start,
                win_end=end,
                label_to_id=label_to_id,
                min_overlap_chars=min_overlap_chars,
                min_overlap_ratio=min_overlap_ratio,
            )
        chunks.append(chunk)
        chunk_idx += 1
        if end >= text_len:
            break

    return chunks


def verify_no_group_leakage(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    group_col: str = "contract_id",
) -> None:
    """Raise ValueError if any `group_col` value appears in more than one split."""
    train_ids = set(train_df[group_col])
    val_ids = set(val_df[group_col])
    test_ids = set(test_df[group_col])

    overlap_tv = train_ids & val_ids
    overlap_tt = train_ids & test_ids
    overlap_vt = val_ids & test_ids

    if overlap_tv or overlap_tt or overlap_vt:
        raise ValueError(
            "Group leakage detected across splits: "
            f"train∩val={len(overlap_tv)}, "
            f"train∩test={len(overlap_tt)}, "
            f"val∩test={len(overlap_vt)}"
        )


def group_split_by_contract(
    df: pd.DataFrame,
    group_col: str = "contract_id",
    train_size: float = 0.70,
    val_size: float = 0.15,
    test_size: float = 0.15,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split a DataFrame into train/val/test sets grouped strictly by contract ID."""
    if group_col not in df.columns:
        raise ValueError(f"Column '{group_col}' not found in DataFrame.")
    if not np.isclose(train_size + val_size + test_size, 1.0):
        raise ValueError("train_size + val_size + test_size must equal 1.0.")
    if min(train_size, val_size, test_size) <= 0:
        raise ValueError("All split proportions must be strictly positive.")

    groups = df[group_col].values
    unique_groups = np.unique(groups)
    if len(unique_groups) < 3:
        raise ValueError(
            f"Need at least 3 unique '{group_col}' values to create "
            f"train/val/test splits, got {len(unique_groups)}."
        )

    holdout_ratio = val_size + test_size
    gss_outer = GroupShuffleSplit(
        n_splits=1,
        test_size=holdout_ratio,
        random_state=random_state,
    )
    train_idx, holdout_idx = next(gss_outer.split(df, groups=groups))

    train_df = df.iloc[train_idx].reset_index(drop=True)
    holdout_df = df.iloc[holdout_idx].reset_index(drop=True)

    relative_test_ratio = test_size / holdout_ratio
    gss_inner = GroupShuffleSplit(
        n_splits=1,
        test_size=relative_test_ratio,
        random_state=random_state,
    )
    val_idx, test_idx = next(
        gss_inner.split(holdout_df, groups=holdout_df[group_col].values)
    )

    val_df = holdout_df.iloc[val_idx].reset_index(drop=True)
    test_df = holdout_df.iloc[test_idx].reset_index(drop=True)

    verify_no_group_leakage(train_df, val_df, test_df, group_col=group_col)
    return train_df, val_df, test_df


def compute_pos_weight(
    labels: np.ndarray,
    max_weight: float | None = 50.0,
) -> np.ndarray:
    """Compute per-class `pos_weight = num_neg / max(num_pos, 1)` for BCEWithLogitsLoss."""
    labels_arr = np.asarray(labels, dtype=np.float32)
    if labels_arr.ndim != 2:
        raise ValueError(f"Expected 2D label matrix, got shape {labels_arr.shape}.")

    num_pos = labels_arr.sum(axis=0)
    num_neg = labels_arr.shape[0] - num_pos
    weights = num_neg / np.maximum(num_pos, 1.0)

    if max_weight is not None:
        weights = np.minimum(weights, float(max_weight))

    return weights.astype(np.float32)


def compute_label_distribution(
    labels: np.ndarray,
    label_names: Sequence[str],
) -> pd.DataFrame:
    """Summarize positive counts, prevalence, and imbalance ratios per clause."""
    labels_arr = np.asarray(labels, dtype=np.int64)
    total = max(labels_arr.shape[0], 1)
    positives = labels_arr.sum(axis=0)
    negatives = total - positives

    summary = pd.DataFrame(
        {
            "label": list(label_names),
            "positive_count": positives,
            "negative_count": negatives,
            "positive_rate": positives / total,
            "neg_to_pos_ratio": negatives / np.maximum(positives, 1),
        }
    )
    return summary.sort_values("positive_count", ascending=False).reset_index(drop=True)

