from __future__ import annotations

import re
from collections import defaultdict

import numpy as np
from sklearn.cluster import AgglomerativeClustering


def infer_feature_groups(
    X: np.ndarray,
    feature_names: list[str],
    strategy: str,
    group_count: int,
    metadata: dict[str, object] | None = None,
) -> list[list[int]]:
    normalized = strategy.lower()
    if normalized in {"manual_subsystem", "subsystem"}:
        manual = _manual_subsystem_groups(feature_names)
        if manual:
            return manual
    if normalized == "manual":
        manual = _manual_groups(feature_names)
        if manual:
            return manual
    if normalized == "correlation_robust":
        return _cluster_from_correlation(X, group_count, robust=True)
    if normalized == "hierarchical":
        return _hierarchical_feature_clustering(X, group_count)
    if normalized in {"correlation", "clustering"}:
        return _cluster_from_correlation(X, group_count, robust=False)
    return _round_robin_groups(len(feature_names), group_count)


def _cluster_from_correlation(
    X: np.ndarray, group_count: int, robust: bool = False
) -> list[list[int]]:
    sampled = _sample_rows(X)
    matrix = _winsorize_columns(sampled) if robust else sampled
    corr = np.corrcoef(matrix, rowvar=False)
    corr = np.nan_to_num(corr, nan=0.0)
    distance = 1.0 - np.abs(corr)
    clustering = AgglomerativeClustering(
        n_clusters=min(group_count, X.shape[1]),
        metric="precomputed",
        linkage="average",
    )
    labels = clustering.fit_predict(distance)
    return _labels_to_groups(labels)


def _hierarchical_feature_clustering(X: np.ndarray, group_count: int) -> list[list[int]]:
    sampled = _sample_rows(X).astype(np.float64, copy=False)
    standardized = sampled - sampled.mean(axis=0, keepdims=True)
    std = sampled.std(axis=0, keepdims=True)
    standardized = standardized / np.where(std > 1e-6, std, 1.0)
    clustering = AgglomerativeClustering(
        n_clusters=min(group_count, X.shape[1]),
        metric="euclidean",
        linkage="ward",
    )
    labels = clustering.fit_predict(standardized.T)
    return _labels_to_groups(labels)


def _labels_to_groups(labels: np.ndarray) -> list[list[int]]:
    groups: dict[int, list[int]] = defaultdict(list)
    for index, label in enumerate(labels.tolist()):
        groups[label].append(index)
    return [indices for _, indices in sorted(groups.items(), key=lambda item: item[0])]


def _manual_groups(feature_names: list[str]) -> list[list[int]]:
    groups: dict[str, list[int]] = defaultdict(list)
    for index, name in enumerate(feature_names):
        token = _manual_group_key(name)
        groups[token].append(index)
    if len(groups) <= 1:
        return []
    return [indices for _, indices in sorted(groups.items(), key=lambda item: item[0])]


def _manual_subsystem_groups(feature_names: list[str]) -> list[list[int]]:
    groups: dict[str, list[int]] = defaultdict(list)
    for index, name in enumerate(feature_names):
        key = _manual_subsystem_key(name)
        groups[key].append(index)
    if len(groups) <= 1:
        return []
    return [indices for _, indices in sorted(groups.items(), key=lambda item: item[0])]


def _manual_group_key(name: str) -> str:
    clean = name.strip()
    digits = re.findall(r"\d+", clean)
    if digits:
        return digits[0][:1]
    prefix = re.match(r"[A-Za-z]+", clean)
    if prefix:
        return prefix.group(0)
    if "_" in clean:
        return clean.split("_", maxsplit=1)[0]
    return clean[:1]


def _manual_subsystem_key(name: str) -> str:
    clean = name.strip()
    if "_" in clean:
        return clean.split("_", maxsplit=1)[0]
    prefix = re.match(r"[A-Za-z0-9]+", clean)
    if prefix:
        return prefix.group(0)
    return clean[:1]


def _round_robin_groups(feature_count: int, group_count: int) -> list[list[int]]:
    groups = [[] for _ in range(max(1, min(feature_count, group_count)))]
    for index in range(feature_count):
        groups[index % len(groups)].append(index)
    return groups


def _sample_rows(X: np.ndarray, max_rows: int = 20_000) -> np.ndarray:
    if len(X) <= max_rows:
        return X.astype(np.float64, copy=False)
    indices = np.linspace(0, len(X) - 1, num=max_rows, dtype=np.int64)
    return X[indices].astype(np.float64, copy=False)


def _winsorize_columns(X: np.ndarray, lower: float = 0.05, upper: float = 0.95) -> np.ndarray:
    clipped = X.copy()
    lower_q = np.quantile(clipped, lower, axis=0)
    upper_q = np.quantile(clipped, upper, axis=0)
    np.clip(clipped, lower_q, upper_q, out=clipped)
    return clipped
