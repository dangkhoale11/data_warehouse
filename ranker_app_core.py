from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypedDict

from google import genai
from google.genai import types
import joblib
import numpy as np
import pandas as pd


DEFAULT_GEMINI_MODEL = "gemini-2.5-flash"
GEMINI_API_VERSION = "v1"
GEMINI_FALLBACK_MODEL = "gemini-2.5-flash-lite"
GEMINI_MAX_RETRIES_PER_MODEL = 3
GEMINI_RETRY_BASE_DELAY_SECONDS = 1.5
ARTIFACT_SUBDIR = Path("results") / "model_comparison_artifacts"
MODEL_SUBDIR = ARTIFACT_SUBDIR / "models"
PAIR_DATASET_GLOB = "llama3_scored_pairs_training*.csv"

NOTEBOOK_TABLE_FILES = {
    "leaderboard": "leaderboard_val.csv",
    "metrics_summary": "model_metrics_summary.csv",
    "per_class_metrics": "model_per_class_metrics.csv",
    "feature_signal": "model_feature_signal.csv",
    "threshold_summary": "model_threshold_summary.csv",
    "high_correlation_pairs": "high_correlation_pairs.csv",
    "recommended_feature_drops": "recommended_feature_drops.csv",
    "feature_label_correlation": "feature_label_correlation.csv",
    "feature_distribution_summary": "feature_distribution_summary.csv",
}

NOTEBOOK_IMAGE_FILES = {
    "comparison_plot": "model_comparison_macro_f1.png",
    "best_confusion_matrix": "best_model_test_confusion_matrix.png",
    "best_feature_signal": "best_model_feature_signal.png",
    "feature_heatmap": "feature_correlation_heatmap.png",
    "feature_label_plot": "feature_label_correlation.png",
    "feature_distribution_overall": "feature_distribution_overall.png",
    "feature_distribution_by_label": "feature_distribution_by_label.png",
}

MOVIE_COLUMN_MAPPING = {
    "movie_id": "movie_id",
    "title": "title",
    "year": "year",
    "runtime_minutes": "runtime_minutes",
    "genres": "genres",
    "rating": "rating",
    "votes": "votes",
    "gross": "gross",
    "director": "director",
    "cast": "cast",
    "post_url": "post_url",
    "overview": "overview",
}


@dataclass
class ModelArtifact:
    model_family: str
    model: Any
    input_columns: list[str]
    selected_threshold: float
    final_features: list[str]
    linear_model_feature_columns: list[str]
    linear_model_normalized_features: list[str]
    linear_model_raw_features: list[str]
    preprocessor_state: dict[str, Any]
    class_id_to_name: dict[int, str]
    path: Path


@dataclass
class AppArtifacts:
    project_root: Path
    artifact_dir: Path
    model_dir: Path
    pair_dataset_path: Path | None
    config: dict[str, Any]
    best_model_info: dict[str, Any]
    notebook_tables: dict[str, pd.DataFrame]
    notebook_images: dict[str, Path]
    models: dict[str, ModelArtifact]
    model_load_errors: dict[str, str]
    raw_pairs: pd.DataFrame
    scored_pairs: pd.DataFrame
    movie_catalog: pd.DataFrame
    anchor_catalog: pd.DataFrame


class GeminiExplanationPayload(TypedDict):
    pair_assessment: str
    dominant_features: str
    disagreement_note: str


def prettify_model_name(model_family: str) -> str:
    return model_family.replace("_", " ").title()


def normalize_class_id_map(raw_mapping: dict[Any, Any] | None) -> dict[int, str]:
    if not raw_mapping:
        return {0: "negative", 1: "positive"}
    return {int(key): str(value) for key, value in raw_mapping.items()}


def load_json_file(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def load_csv_file(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


def resolve_artifact_paths(project_root: Path) -> tuple[Path, Path]:
    artifact_dir = project_root / ARTIFACT_SUBDIR
    model_dir = project_root / MODEL_SUBDIR
    if not artifact_dir.exists():
        raise FileNotFoundError(f"Artifact directory not found: {artifact_dir}")
    return artifact_dir, model_dir


def find_pair_dataset_path(project_root: Path, config: dict[str, Any]) -> Path | None:
    candidate_paths: list[Path] = []

    configured_path = config.get("dataset_path")
    if configured_path:
        configured_candidate = Path(str(configured_path))
        if configured_candidate.exists():
            candidate_paths.append(configured_candidate)

    candidate_paths.extend(sorted(project_root.glob(PAIR_DATASET_GLOB)))
    candidate_paths.extend(sorted((project_root / "data").glob(PAIR_DATASET_GLOB)))

    unique_candidates: list[Path] = []
    seen: set[str] = set()
    for candidate in candidate_paths:
        resolved = str(candidate.resolve())
        if resolved not in seen and candidate.exists():
            seen.add(resolved)
            unique_candidates.append(candidate)

    return unique_candidates[0] if unique_candidates else None


def load_notebook_tables(artifact_dir: Path) -> dict[str, pd.DataFrame]:
    return {
        table_name: load_csv_file(artifact_dir / file_name)
        for table_name, file_name in NOTEBOOK_TABLE_FILES.items()
    }


def load_notebook_images(artifact_dir: Path) -> dict[str, Path]:
    output: dict[str, Path] = {}
    for image_name, file_name in NOTEBOOK_IMAGE_FILES.items():
        image_path = artifact_dir / file_name
        if image_path.exists():
            output[image_name] = image_path
    return output


def load_model_artifacts(model_dir: Path) -> tuple[dict[str, ModelArtifact], dict[str, str]]:
    models: dict[str, ModelArtifact] = {}
    load_errors: dict[str, str] = {}

    for model_path in sorted(model_dir.glob("*.joblib")):
        model_family = model_path.stem
        try:
            bundle = joblib.load(model_path)
        except Exception as exc:  # noqa: BLE001
            load_errors[model_family] = str(exc)
            continue

        model_object = bundle["model"]
        if hasattr(model_object, "set_params"):
            for param_name in ("n_jobs", "nthread"):
                try:
                    model_object.set_params(**{param_name: 1})
                except Exception:  # noqa: BLE001
                    continue

        preprocessor_state = bundle.get("preprocessor_state", {})
        model_artifact = ModelArtifact(
            model_family=model_family,
            model=model_object,
            input_columns=list(bundle.get("input_columns", [])),
            selected_threshold=float(bundle.get("selected_threshold", 0.5)),
            final_features=list(
                bundle.get("final_features")
                or preprocessor_state.get("feature_columns")
                or []
            ),
            linear_model_feature_columns=list(bundle.get("linear_model_feature_columns", [])),
            linear_model_normalized_features=list(
                bundle.get("linear_model_normalized_features")
                or preprocessor_state.get("linear_model_normalized_features")
                or []
            ),
            linear_model_raw_features=list(
                bundle.get("linear_model_raw_features")
                or preprocessor_state.get("linear_model_raw_features")
                or []
            ),
            preprocessor_state=preprocessor_state,
            class_id_to_name=normalize_class_id_map(bundle.get("class_id_to_name")),
            path=model_path,
        )
        models[model_family] = model_artifact

    return models, load_errors


def get_numeric_series(frame: pd.DataFrame, column: str) -> pd.Series:
    if column not in frame.columns:
        return pd.Series(np.nan, index=frame.index, dtype=np.float64)
    return pd.to_numeric(frame[column], errors="coerce")


def log1p_non_negative(series: pd.Series) -> pd.Series:
    numeric_series = pd.to_numeric(series, errors="coerce")
    return np.log1p(numeric_series.clip(lower=0))


def token_set(value: Any) -> set[str]:
    if pd.isna(value):
        return set()
    text = str(value).strip()
    if not text:
        return set()
    return {item.strip().lower() for item in text.split(",") if item.strip()}


def jaccard_similarity(left: set[str], right: set[str]) -> float:
    union = left | right
    if not union:
        return float("nan")
    return float(len(left & right) / len(union))


def overlap_count(left: set[str], right: set[str]) -> int:
    return int(len(left & right))


def build_feature_frame(raw_frame: pd.DataFrame) -> pd.DataFrame:
    frame = raw_frame.copy()

    anchor_year = get_numeric_series(frame, "anchor_year")
    candidate_year = get_numeric_series(frame, "candidate_year")
    anchor_runtime = get_numeric_series(frame, "anchor_runtime_minutes")
    candidate_runtime = get_numeric_series(frame, "candidate_runtime_minutes")
    anchor_rating = get_numeric_series(frame, "anchor_rating")
    candidate_rating = get_numeric_series(frame, "candidate_rating")
    anchor_votes = get_numeric_series(frame, "anchor_votes")
    candidate_votes = get_numeric_series(frame, "candidate_votes")
    anchor_gross = get_numeric_series(frame, "anchor_gross")
    candidate_gross = get_numeric_series(frame, "candidate_gross")
    cosine_similarity = get_numeric_series(frame, "cosine_similarity")
    rank = get_numeric_series(frame, "rank")

    anchor_votes_log = log1p_non_negative(anchor_votes)
    candidate_votes_log = log1p_non_negative(candidate_votes)
    anchor_gross_log = log1p_non_negative(anchor_gross)
    candidate_gross_log = log1p_non_negative(candidate_gross)

    empty_sets = pd.Series([set()] * len(frame), index=frame.index)
    empty_text = pd.Series([""] * len(frame), index=frame.index, dtype="string")
    anchor_genres = frame["anchor_genres"].apply(token_set) if "anchor_genres" in frame.columns else empty_sets
    candidate_genres = frame["candidate_genres"].apply(token_set) if "candidate_genres" in frame.columns else empty_sets
    anchor_cast = frame["anchor_cast"].apply(token_set) if "anchor_cast" in frame.columns else empty_sets
    candidate_cast = frame["candidate_cast"].apply(token_set) if "candidate_cast" in frame.columns else empty_sets
    anchor_director = (
        frame["anchor_director"].fillna("").astype(str).str.strip().str.lower()
        if "anchor_director" in frame.columns
        else empty_text
    )
    candidate_director = (
        frame["candidate_director"].fillna("").astype(str).str.strip().str.lower()
        if "candidate_director" in frame.columns
        else empty_text
    )

    feature_frame = pd.DataFrame(index=frame.index)
    feature_frame["rank"] = rank
    feature_frame["cosine_similarity"] = cosine_similarity
    feature_frame["diff_year"] = anchor_year.sub(candidate_year).abs()
    feature_frame["diff_runtime"] = anchor_runtime.sub(candidate_runtime).abs()
    feature_frame["diff_rating"] = anchor_rating.sub(candidate_rating).abs()
    feature_frame["gap_vote"] = anchor_votes_log.sub(candidate_votes_log).abs()
    feature_frame["gap_gross"] = anchor_gross_log.sub(candidate_gross_log).abs()
    feature_frame["same_director"] = (anchor_director.eq(candidate_director) & anchor_director.ne("")).astype(np.float32)
    feature_frame["genre_overlap_count"] = [overlap_count(left, right) for left, right in zip(anchor_genres, candidate_genres)]
    feature_frame["genre_jaccard"] = [jaccard_similarity(left, right) for left, right in zip(anchor_genres, candidate_genres)]
    feature_frame["cast_overlap_count"] = [overlap_count(left, right) for left, right in zip(anchor_cast, candidate_cast)]
    feature_frame["cast_jaccard"] = [jaccard_similarity(left, right) for left, right in zip(anchor_cast, candidate_cast)]
    return feature_frame


def apply_preprocessor(
    feature_frame: pd.DataFrame,
    feature_columns: list[str],
    preprocessor_state: dict[str, Any],
) -> pd.DataFrame:
    output = feature_frame.copy()

    for column in feature_columns:
        if column not in output.columns:
            output[column] = np.nan

    fill_values = pd.Series(preprocessor_state.get("fill_values", {}), dtype=np.float64)
    fill_values = fill_values.reindex(feature_columns).fillna(0.0)
    output[feature_columns] = output[feature_columns].apply(pd.to_numeric, errors="coerce")
    output[feature_columns] = output[feature_columns].fillna(fill_values).astype(np.float32)

    linear_normalized_features = list(preprocessor_state.get("linear_model_normalized_features", []))
    if linear_normalized_features:
        for column in linear_normalized_features:
            if column not in output.columns:
                output[column] = np.nan

        linear_mean = pd.Series(preprocessor_state.get("linear_mean", {}), dtype=np.float64)
        linear_std = pd.Series(preprocessor_state.get("linear_std", {}), dtype=np.float64).replace(0.0, 1.0).fillna(1.0)
        normalized_values = ((output[linear_normalized_features] - linear_mean) / linear_std).astype(np.float32)
        normalized_values.columns = [f"norm_{column}" for column in linear_normalized_features]
        output[normalized_values.columns] = normalized_values

    return output


def prepare_inference_frame(raw_frame: pd.DataFrame, preprocessor_state: dict[str, Any]) -> pd.DataFrame:
    feature_columns = list(preprocessor_state.get("feature_columns", []))
    feature_frame = build_feature_frame(raw_frame)
    return apply_preprocessor(feature_frame, feature_columns, preprocessor_state)


def get_positive_probability(model: Any, prepared_frame: pd.DataFrame, input_columns: list[str]) -> np.ndarray:
    probabilities = np.asarray(model.predict_proba(prepared_frame[input_columns]), dtype=np.float64)
    classes = list(getattr(model, "classes_", []))

    if probabilities.ndim == 1:
        return probabilities
    if not classes and probabilities.shape[1] >= 2:
        return probabilities[:, 1]
    if 1 in classes:
        positive_index = classes.index(1)
        return probabilities[:, positive_index]
    return probabilities[:, -1]


def score_pairs(raw_pairs: pd.DataFrame, models: dict[str, ModelArtifact]) -> pd.DataFrame:
    if raw_pairs.empty or not models:
        return raw_pairs.copy()

    first_model = next(iter(models.values()))
    prepared_frame = prepare_inference_frame(raw_pairs, first_model.preprocessor_state)
    scored_pairs = raw_pairs.copy()

    for column in prepared_frame.columns:
        if column not in scored_pairs.columns:
            scored_pairs[column] = prepared_frame[column]

    for model_family, model_artifact in models.items():
        positive_probabilities = get_positive_probability(
            model_artifact.model,
            prepared_frame,
            model_artifact.input_columns,
        )
        predicted_labels = (positive_probabilities >= model_artifact.selected_threshold).astype(int)
        label_lookup = model_artifact.class_id_to_name
        scored_pairs[f"{model_family}__probability"] = positive_probabilities
        scored_pairs[f"{model_family}__prediction"] = predicted_labels
        scored_pairs[f"{model_family}__label"] = pd.Series(predicted_labels, index=scored_pairs.index).map(label_lookup)

    return scored_pairs


def collect_movie_records(raw_pairs: pd.DataFrame, prefix: str) -> pd.DataFrame:
    prefixed_columns = {
        f"{prefix}_{source_column}": target_column
        for source_column, target_column in MOVIE_COLUMN_MAPPING.items()
    }
    available_columns = [column for column in prefixed_columns if column in raw_pairs.columns]
    if not available_columns:
        return pd.DataFrame(columns=MOVIE_COLUMN_MAPPING.values())

    records = raw_pairs[available_columns].rename(columns=prefixed_columns).copy()
    if "movie_id" in records.columns:
        records["movie_id"] = pd.to_numeric(records["movie_id"], errors="coerce").astype("Int64")
    if "year" in records.columns:
        records["year"] = pd.to_numeric(records["year"], errors="coerce")
    if "runtime_minutes" in records.columns:
        records["runtime_minutes"] = pd.to_numeric(records["runtime_minutes"], errors="coerce")
    if "rating" in records.columns:
        records["rating"] = pd.to_numeric(records["rating"], errors="coerce")
    if "votes" in records.columns:
        records["votes"] = pd.to_numeric(records["votes"], errors="coerce")
    if "gross" in records.columns:
        records["gross"] = pd.to_numeric(records["gross"], errors="coerce")
    return records.drop_duplicates(subset=["movie_id"], keep="first")


def build_movie_catalog(raw_pairs: pd.DataFrame) -> pd.DataFrame:
    anchor_movies = collect_movie_records(raw_pairs, "anchor")
    candidate_movies = collect_movie_records(raw_pairs, "candidate")
    catalog = (
        pd.concat([anchor_movies, candidate_movies], ignore_index=True)
        .dropna(subset=["movie_id", "title"])
        .drop_duplicates(subset=["movie_id"], keep="first")
        .sort_values(["title", "year"], kind="stable")
        .reset_index(drop=True)
    )
    catalog["display_name"] = catalog.apply(
        lambda row: f"{row['title']} ({int(row['year'])})" if pd.notna(row.get("year")) else str(row["title"]),
        axis=1,
    )
    return catalog


def build_anchor_catalog(raw_pairs: pd.DataFrame, movie_catalog: pd.DataFrame) -> pd.DataFrame:
    if raw_pairs.empty or movie_catalog.empty:
        return pd.DataFrame(columns=movie_catalog.columns)
    anchor_ids = pd.to_numeric(raw_pairs["anchor_movie_id"], errors="coerce").astype("Int64").dropna().unique()
    anchor_catalog = movie_catalog[movie_catalog["movie_id"].isin(anchor_ids)].copy()
    return anchor_catalog.sort_values(["title", "year"], kind="stable").reset_index(drop=True)


def get_default_model_family(app_artifacts: AppArtifacts) -> str | None:
    best_model_family = app_artifacts.best_model_info.get("best_model_family")
    if best_model_family in app_artifacts.models:
        return str(best_model_family)
    return next(iter(app_artifacts.models), None)


def load_app_artifacts(project_root: Path) -> AppArtifacts:
    artifact_dir, model_dir = resolve_artifact_paths(project_root)
    config = load_json_file(artifact_dir / "model_comparison_config.json")
    best_model_info = load_json_file(artifact_dir / "best_model_info.json")
    notebook_tables = load_notebook_tables(artifact_dir)
    notebook_images = load_notebook_images(artifact_dir)
    models, model_load_errors = load_model_artifacts(model_dir)
    pair_dataset_path = find_pair_dataset_path(project_root, config)
    raw_pairs = pd.read_csv(pair_dataset_path) if pair_dataset_path is not None else pd.DataFrame()
    scored_pairs = score_pairs(raw_pairs, models)
    movie_catalog = build_movie_catalog(raw_pairs)
    anchor_catalog = build_anchor_catalog(raw_pairs, movie_catalog)

    return AppArtifacts(
        project_root=project_root,
        artifact_dir=artifact_dir,
        model_dir=model_dir,
        pair_dataset_path=pair_dataset_path,
        config=config,
        best_model_info=best_model_info,
        notebook_tables=notebook_tables,
        notebook_images=notebook_images,
        models=models,
        model_load_errors=model_load_errors,
        raw_pairs=raw_pairs,
        scored_pairs=scored_pairs,
        movie_catalog=movie_catalog,
        anchor_catalog=anchor_catalog,
    )


def build_anchor_candidate_frame(
    scored_pairs: pd.DataFrame,
    anchor_movie_id: int,
    ranking_model_family: str,
) -> pd.DataFrame:
    anchor_pairs = scored_pairs[pd.to_numeric(scored_pairs["anchor_movie_id"], errors="coerce") == anchor_movie_id].copy()
    probability_column = f"{ranking_model_family}__probability"
    sort_columns = [probability_column, "cosine_similarity", "rank"]
    ascending_flags = [False, False, True]
    existing_sort_columns = [column for column in sort_columns if column in anchor_pairs.columns]
    existing_ascending = [ascending_flags[sort_columns.index(column)] for column in existing_sort_columns]
    if existing_sort_columns:
        anchor_pairs = anchor_pairs.sort_values(existing_sort_columns, ascending=existing_ascending, kind="stable")
    return anchor_pairs.reset_index(drop=True)


def build_model_summary_rows(row: pd.Series, models: dict[str, ModelArtifact]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for model_family, model_artifact in models.items():
        probability = row.get(f"{model_family}__probability")
        prediction = row.get(f"{model_family}__prediction")
        rows.append(
            {
                "model_family": model_family,
                "model_name": prettify_model_name(model_family),
                "positive_probability": float(probability) if pd.notna(probability) else np.nan,
                "selected_threshold": model_artifact.selected_threshold,
                "predicted_label": model_artifact.class_id_to_name.get(int(prediction), "unknown")
                if pd.notna(prediction)
                else "unknown",
            }
        )
    return pd.DataFrame(rows).sort_values("positive_probability", ascending=False, kind="stable").reset_index(drop=True)


def infer_label_name(value: Any) -> str:
    if pd.isna(value):
        return "unknown"
    try:
        numeric_value = int(value)
    except (TypeError, ValueError):
        return str(value)
    return {0: "negative", 1: "positive", 2: "borderline"}.get(numeric_value, str(numeric_value))


def normalize_gemini_model_name(raw_model_name: str | None) -> str:
    candidate = (raw_model_name or "").strip()
    if not candidate:
        return DEFAULT_GEMINI_MODEL

    normalized = re.sub(r"[\s_]+", "-", candidate.lower())
    normalized = re.sub(r"-+", "-", normalized).strip("-")
    alias_map = {
        "gemini-flash-1.5": DEFAULT_GEMINI_MODEL,
        "gemini-1.5": DEFAULT_GEMINI_MODEL,
        "gemini-1.5-flash": DEFAULT_GEMINI_MODEL,
        "gemini-1.5-flash-latest": DEFAULT_GEMINI_MODEL,
        "gemini-1.5-flash-001": DEFAULT_GEMINI_MODEL,
        "gemini-1.5-flash-002": DEFAULT_GEMINI_MODEL,
        "gemini15flash": DEFAULT_GEMINI_MODEL,
        "gemini15": DEFAULT_GEMINI_MODEL,
    }
    compact = normalized.replace("-", "")
    return alias_map.get(normalized) or alias_map.get(compact) or normalized


def read_gemini_defaults() -> tuple[str, str]:
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    model_name = normalize_gemini_model_name(os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL))
    return api_key, model_name


def build_gemini_client(api_key: str) -> genai.Client:
    return genai.Client(
        api_key=api_key,
        http_options={"api_version": GEMINI_API_VERSION},
    )


def build_gemini_model_candidates(model_name: str) -> list[str]:
    candidates = [model_name]
    if model_name != DEFAULT_GEMINI_MODEL:
        candidates.append(DEFAULT_GEMINI_MODEL)
    if model_name != GEMINI_FALLBACK_MODEL:
        candidates.append(GEMINI_FALLBACK_MODEL)

    unique_candidates: list[str] = []
    seen: set[str] = set()
    for candidate in candidates:
        normalized_candidate = normalize_gemini_model_name(candidate)
        if normalized_candidate not in seen:
            seen.add(normalized_candidate)
            unique_candidates.append(normalized_candidate)
    return unique_candidates


def is_retryable_gemini_error(error_message: str) -> bool:
    normalized_message = error_message.lower()
    retryable_markers = (
        "429",
        "500",
        "503",
        "504",
        "resource_exhausted",
        "internal",
        "unavailable",
        "deadline_exceeded",
        "high demand",
        "overloaded",
        "try again later",
    )
    return any(marker in normalized_message for marker in retryable_markers)


def extract_gemini_text(response_payload: Any) -> str:
    try:
        output_text = getattr(response_payload, "text", "")
    except Exception:  # noqa: BLE001
        output_text = ""
    if isinstance(output_text, str) and output_text.strip():
        return output_text.strip()

    if hasattr(response_payload, "to_dict"):
        response_payload = response_payload.to_dict()

    if not isinstance(response_payload, dict):
        raise RuntimeError("Gemini response did not contain text output.")

    candidates = response_payload.get("candidates", [])
    if not candidates:
        raise RuntimeError("Gemini response did not include any candidates.")

    parts = candidates[0].get("content", {}).get("parts", [])
    text_parts = [part.get("text", "") for part in parts if isinstance(part, dict)]
    output_text = "\n".join(part for part in text_parts if part).strip()
    if not output_text:
        raise RuntimeError("Gemini response did not contain text output.")
    return output_text


def normalize_explanation_section(value: Any, fallback: str) -> str:
    if value is None:
        return fallback
    text = "\n".join(line.strip() for line in str(value).splitlines() if line.strip())
    text = re.sub(r"^\s*(?:[-*]|\d+\.)\s*", "", text)
    text = text.strip().strip("*").strip()
    return text or fallback


def parse_gemini_explanation_payload(response_payload: Any) -> GeminiExplanationPayload | None:
    parsed_payload = getattr(response_payload, "parsed", None)
    if isinstance(parsed_payload, dict):
        return GeminiExplanationPayload(
            pair_assessment=normalize_explanation_section(
                parsed_payload.get("pair_assessment"),
                "Chua co danh gia tong quan cho cap phim nay.",
            ),
            dominant_features=normalize_explanation_section(
                parsed_payload.get("dominant_features"),
                "Chua xac dinh duoc feature noi bat nhat.",
            ),
            disagreement_note=normalize_explanation_section(
                parsed_payload.get("disagreement_note"),
                "Khong co canh bao bo sung.",
            ),
        )

    try:
        raw_payload = json.loads(extract_gemini_text(response_payload))
    except (TypeError, ValueError, RuntimeError):
        return None
    if not isinstance(raw_payload, dict):
        return None

    return GeminiExplanationPayload(
        pair_assessment=normalize_explanation_section(
            raw_payload.get("pair_assessment"),
            "Chua co danh gia tong quan cho cap phim nay.",
        ),
        dominant_features=normalize_explanation_section(
            raw_payload.get("dominant_features"),
            "Chua xac dinh duoc feature noi bat nhat.",
        ),
        disagreement_note=normalize_explanation_section(
            raw_payload.get("disagreement_note"),
            "Khong co canh bao bo sung.",
        ),
    )


def format_gemini_explanation_markdown(
    payload: GeminiExplanationPayload | None,
    fallback_text: str,
    effective_model_name: str | None = None,
    requested_model_name: str | None = None,
) -> str:
    note_lines: list[str] = []
    if effective_model_name and requested_model_name and effective_model_name != requested_model_name:
        note_lines.append(
            f"> Luu y: app da tu dong chuyen tu `{requested_model_name}` sang `{effective_model_name}` do model chinh khong phan hoi on dinh."
        )

    if payload is None:
        body = fallback_text.strip()
        return "\n\n".join(note_lines + [body]) if note_lines else body

    sections = [
        "**Vi sao cap phim nay hop hoac khong hop**",
        payload["pair_assessment"],
        "**Feature anh huong manh nhat**",
        payload["dominant_features"],
        "**Muc do khop voi notebook labels**",
        payload["disagreement_note"],
    ]
    return "\n\n".join(note_lines + sections)


def format_movie_summary(prefix: str, row: pd.Series) -> str:
    details = [
        f"{prefix} title: {row.get(f'{prefix.lower()}_title', '')}",
        f"{prefix} year: {row.get(f'{prefix.lower()}_year', '')}",
        f"{prefix} runtime_minutes: {row.get(f'{prefix.lower()}_runtime_minutes', '')}",
        f"{prefix} genres: {row.get(f'{prefix.lower()}_genres', '')}",
        f"{prefix} rating: {row.get(f'{prefix.lower()}_rating', '')}",
        f"{prefix} votes: {row.get(f'{prefix.lower()}_votes', '')}",
        f"{prefix} gross: {row.get(f'{prefix.lower()}_gross', '')}",
        f"{prefix} director: {row.get(f'{prefix.lower()}_director', '')}",
        f"{prefix} cast: {row.get(f'{prefix.lower()}_cast', '')}",
        f"{prefix} overview: {row.get(f'{prefix.lower()}_overview', '')}",
    ]
    return "\n".join(details)


def generate_gemini_explanation(
    api_key: str,
    model_name: str,
    selected_row: pd.Series,
    model_summary: pd.DataFrame,
    ranking_model_family: str,
) -> str:
    if not api_key.strip():
        raise ValueError("Gemini API key is missing.")
    resolved_model_name = normalize_gemini_model_name(model_name)
    model_candidates = build_gemini_model_candidates(resolved_model_name)

    feature_columns = [
        "cosine_similarity",
        "diff_year",
        "diff_runtime",
        "diff_rating",
        "gap_vote",
        "gap_gross",
        "same_director",
        "genre_overlap_count",
        "genre_jaccard",
        "cast_overlap_count",
        "cast_jaccard",
    ]
    feature_lines = [
        f"{feature}: {selected_row.get(feature)}"
        for feature in feature_columns
        if feature in selected_row.index
    ]

    model_lines = [
        (
            f"{summary_row.model_name}: probability={summary_row.positive_probability:.4f}, "
            f"threshold={summary_row.selected_threshold:.3f}, label={summary_row.predicted_label}"
        )
        for summary_row in model_summary.itertuples(index=False)
    ]

    notebook_label = infer_label_name(selected_row.get("binary_label"))
    llama_label = selected_row.get("llama3_label", "unknown")
    llama_reason = selected_row.get("llama3_reason", "")

    prompt = "\n\n".join(
        [
            "Ban la tro ly giai thich he goi y phim.",
            "Hay tra loi bang tieng Viet, ngan gon, ro rang, khong the hien thong tin ma du lieu khong co.",
            "Tra ve JSON hop le voi dung 3 truong string: pair_assessment, dominant_features, disagreement_note.",
            "Khong them markdown, danh sach, code fence hay bat ky van ban nao nam ngoai JSON.",
            f"Model dang duoc user chon de xep hang: {prettify_model_name(ranking_model_family)}.",
            "Thong tin phim anchor:\n" + format_movie_summary("Anchor", selected_row),
            "Thong tin phim candidate:\n" + format_movie_summary("Candidate", selected_row),
            "Feature cua cap phim:\n" + "\n".join(feature_lines),
            "Du doan cua cac model:\n" + "\n".join(model_lines),
            (
                "Nhan trong notebook:\n"
                f"- binary_label: {notebook_label}\n"
                f"- llama3_label: {llama_label}\n"
                f"- llama3_reason: {llama_reason}"
            ),
            (
                "Noi dung cua 3 truong JSON can lan luot la:\n"
                "- pair_assessment: vi sao cap phim nay hop hoac khong hop.\n"
                "- dominant_features: feature nao dang anh huong manh nhat.\n"
                "- disagreement_note: neu co bat dong giua model va nhan notebook, neu canh bao ngan gon."
            ),
        ]
    )

    client = build_gemini_client(api_key)
    attempt_errors: list[str] = []

    for model_index, candidate_model in enumerate(model_candidates):
        for attempt_number in range(1, GEMINI_MAX_RETRIES_PER_MODEL + 1):
            try:
                response = client.models.generate_content(
                    model=candidate_model,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        temperature=0.35,
                        top_p=0.9,
                        max_output_tokens=500,
                        response_mime_type="application/json",
                        response_schema=GeminiExplanationPayload,
                    ),
                )
                explanation_payload = parse_gemini_explanation_payload(response)
                explanation_text = format_gemini_explanation_markdown(
                    payload=explanation_payload,
                    fallback_text=extract_gemini_text(response),
                    effective_model_name=candidate_model,
                    requested_model_name=resolved_model_name,
                )
                return explanation_text
            except Exception as exc:  # noqa: BLE001
                error_message = str(exc)
                attempt_errors.append(f"{candidate_model} (lan {attempt_number}): {error_message}")

                if "not found" in error_message.lower():
                    break

                if not is_retryable_gemini_error(error_message):
                    raise RuntimeError(error_message) from exc

                if attempt_number < GEMINI_MAX_RETRIES_PER_MODEL:
                    time.sleep(GEMINI_RETRY_BASE_DELAY_SECONDS * (2 ** (attempt_number - 1)))
                    continue
                break

    joined_models = ", ".join(model_candidates)
    joined_errors = " | ".join(attempt_errors[-3:]) if attempt_errors else "Khong co thong tin chi tiet."
    raise RuntimeError(
        "Gemini dang qua tai tam thoi sau nhieu lan thu. "
        f"Da thu cac model: {joined_models}. Chi tiet gan nhat: {joined_errors}"
    )
