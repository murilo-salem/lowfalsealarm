from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from cmad_lfa.datasets.base import BaseDatasetAdapter
from cmad_lfa.datasets.types import TimeSeriesSplit


class IndustrialDatasetAdapter(BaseDatasetAdapter):
    train_candidates: tuple[str, ...] = ()
    test_candidates: tuple[str, ...] = ()

    def load_raw(self) -> dict[str, Any]:
        train_path = _find_existing(self.root_dir, self.train_candidates)
        test_path = _find_existing(self.root_dir, self.test_candidates)
        if train_path is None or test_path is None:
            available = sorted(str(path.name) for path in self.root_dir.glob("*"))
            raise FileNotFoundError(
                f"Could not find expected train/test files under {self.root_dir}. Available: {available}"
            )
        return {
            "train_df": _read_table(train_path),
            "test_df": _read_table(test_path),
            "train_path": str(train_path),
            "test_path": str(test_path),
        }

    def clean(self, raw: dict[str, Any]) -> dict[str, Any]:
        train_df = _clean_frame(raw["train_df"])
        test_df = _clean_frame(raw["test_df"])

        train_timestamp, train_df = _extract_timestamp(train_df)
        test_timestamp, test_df = _extract_timestamp(test_df)
        test_labels, test_df = _extract_labels(test_df)
        _, train_df = _extract_labels(train_df)

        common_columns = [column for column in train_df.columns if column in test_df.columns]
        train_df = train_df[common_columns]
        test_df = test_df[common_columns]

        train_numeric = _to_numeric(train_df)
        test_numeric = _to_numeric(test_df)
        fill_values = train_numeric.median(numeric_only=True)
        train_numeric = train_numeric.fillna(fill_values).ffill().bfill()
        test_numeric = test_numeric.fillna(fill_values).ffill().bfill()

        return {
            "train_X": train_numeric.to_numpy(dtype=np.float32),
            "test_X": test_numeric.to_numpy(dtype=np.float32),
            "test_y": test_labels,
            "feature_names": common_columns,
            "train_timestamps": train_timestamp,
            "test_timestamps": test_timestamp,
            "source_paths": {"train": raw["train_path"], "test": raw["test_path"]},
        }

    def split(
        self, cleaned: dict[str, Any]
    ) -> tuple[dict[str, TimeSeriesSplit], list[str], dict[str, Any]]:
        train, val, calibration = self._split_train_only_series(
            cleaned["train_X"],
            cleaned["train_timestamps"],
        )
        test = TimeSeriesSplit(
            name="test",
            X=cleaned["test_X"],
            y=cleaned["test_y"],
            timestamps=cleaned["test_timestamps"],
        )
        metadata = {
            "source": str(self.cfg["name"]).lower(),
            "raw_files": cleaned["source_paths"],
        }
        return (
            {
                "train": train,
                "val": val,
                "calibration": calibration,
                "test": test,
            },
            cleaned["feature_names"],
            metadata,
        )


class SWaTDatasetAdapter(IndustrialDatasetAdapter):
    train_candidates = (
        "SWaT_Dataset_Normal_v1.xlsx",
        "Normal.csv",
        "normal.csv",
        "swat_normal.csv",
    )
    test_candidates = (
        "SWaT_Dataset_Attack_v0.xlsx",
        "merged.csv",
        "Attack.csv",
        "attack.csv",
        "swat_attack.csv",
    )


class WADIDatasetAdapter(IndustrialDatasetAdapter):
    train_candidates = (
        "WADI_14days_new.csv",
        "Normal.csv",
        "wadi_normal.csv",
    )
    test_candidates = (
        "WADI_attackdataLABLE.csv",
        "Attack.csv",
        "wadi_attack.csv",
    )


def _find_existing(root_dir: Path, candidates: tuple[str, ...]) -> Path | None:
    for candidate in candidates:
        candidate_path = root_dir / candidate
        if candidate_path.exists():
            return candidate_path
    return None


def _read_table(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix in {".xls", ".xlsx"}:
        return pd.read_excel(path)
    if suffix == ".csv":
        for sep in [",", ";"]:
            try:
                frame = pd.read_csv(path, sep=sep, low_memory=False)
                if frame.shape[1] > 1:
                    return frame
            except Exception:
                continue
    raise ValueError(f"Unsupported or unreadable file: {path}")


def _clean_frame(frame: pd.DataFrame) -> pd.DataFrame:
    cleaned = frame.copy()
    cleaned.columns = [str(column).strip() for column in cleaned.columns]
    cleaned = _promote_first_row_to_header_if_needed(cleaned)
    cleaned = cleaned.loc[:, ~cleaned.columns.str.contains(r"^Unnamed", case=False)]
    cleaned = cleaned.dropna(how="all")
    cleaned = cleaned.drop_duplicates()
    return cleaned


def _promote_first_row_to_header_if_needed(frame: pd.DataFrame) -> pd.DataFrame:
    if not frame.columns.tolist():
        return frame
    if not all(str(column).strip().isdigit() for column in frame.columns):
        return frame
    first_row = frame.iloc[0].astype(str).tolist()
    alpha_cells = sum(any(character.isalpha() for character in value) for value in first_row)
    if alpha_cells < max(3, len(first_row) // 4):
        return frame
    promoted = frame.iloc[1:].copy()
    promoted.columns = [str(value).strip() for value in first_row]
    return promoted


def _extract_timestamp(frame: pd.DataFrame) -> tuple[np.ndarray | None, pd.DataFrame]:
    columns = {column.lower(): column for column in frame.columns}
    timestamp_column = None
    for candidate in ["timestamp", "time"]:
        if candidate in columns:
            timestamp_column = columns[candidate]
            break
    if timestamp_column is not None:
        timestamps = frame[timestamp_column].astype(str).str.strip().to_numpy()
        return timestamps, frame.drop(columns=[timestamp_column])
    date_col = next((column for column in frame.columns if column.lower() == "date"), None)
    time_col = next((column for column in frame.columns if column.lower() == "time"), None)
    if date_col is not None and time_col is not None:
        combined = (
            frame[date_col].astype(str).str.strip() + " " + frame[time_col].astype(str).str.strip()
        )
        timestamps = combined.to_numpy()
        return timestamps, frame.drop(columns=[date_col, time_col])
    return None, frame


def _extract_labels(frame: pd.DataFrame) -> tuple[np.ndarray, pd.DataFrame]:
    label_candidates = [
        "normal/attack",
        "label",
        "attack",
        "attack label",
        "attack lable (1:no attack, -1:attack)",
        "attack lable",
    ]
    label_column = None
    for column in frame.columns:
        if column.lower().strip() in label_candidates:
            label_column = column
            break
    if label_column is None:
        return np.zeros(len(frame), dtype=np.int64), frame

    raw = frame[label_column]
    if raw.dtype == object or pd.api.types.is_string_dtype(raw):
        normalized = raw.astype(str).str.strip().str.lower()
        labels = normalized.isin({"attack", "anomaly", "1"}).astype(np.int64).to_numpy()
        if labels.sum() == 0 and normalized.isin({"normal"}).sum() != len(normalized):
            labels = (~normalized.isin({"normal", "0"})).astype(np.int64).to_numpy()
    else:
        values = pd.to_numeric(raw, errors="coerce").fillna(0)
        if values.min() < 0 and values.max() > 0:
            labels = (values < 0).astype(np.int64).to_numpy()
        else:
            labels = (values > 0).astype(np.int64).to_numpy()
    return labels.astype(np.int64), frame.drop(columns=[label_column])


def _to_numeric(frame: pd.DataFrame) -> pd.DataFrame:
    converted = frame.copy()
    for column in converted.columns:
        series = converted[column].astype(str).str.replace(",", ".", regex=False)
        series = series.str.replace(r"\s+", "", regex=True)
        converted[column] = pd.to_numeric(series, errors="coerce")
    return converted
