from __future__ import annotations

import html
from pathlib import Path
import re

import altair as alt
import pandas as pd
import streamlit as st

from ranker_app_core import (
    DEFAULT_GEMINI_MODEL,
    AppArtifacts,
    build_anchor_candidate_frame,
    build_model_summary_rows,
    generate_gemini_explanation,
    get_default_model_family,
    infer_label_name,
    load_app_artifacts,
    normalize_gemini_model_name,
    prettify_model_name,
    read_gemini_defaults,
)


PROJECT_ROOT = Path(__file__).resolve().parent


st.set_page_config(
    page_title="Movie Ranker Streamlit",
    layout="wide",
)


def inject_styles() -> None:
    st.markdown(
        """
        <style>
        :root {
            --paper: #f6f0e4;
            --card: rgba(255, 250, 242, 0.82);
            --card-strong: rgba(255, 248, 237, 0.96);
            --ink: #2e241c;
            --muted: #6f5b4b;
            --accent: #9a5f2d;
            --accent-soft: #d9b78c;
            --line: rgba(99, 74, 53, 0.18);
        }

        .stApp {
            background:
                radial-gradient(circle at top left, rgba(217, 183, 140, 0.28), transparent 30%),
                radial-gradient(circle at bottom right, rgba(126, 87, 58, 0.18), transparent 26%),
                linear-gradient(180deg, #f8f3ea 0%, #efe3d2 100%);
            color: var(--ink);
        }

        .block-container {
            padding-top: 2rem;
            padding-bottom: 2rem;
            max-width: 1380px;
        }

        h1, h2, h3, h4 {
            font-family: Georgia, "Times New Roman", serif;
            letter-spacing: 0.02em;
            color: var(--ink);
        }

        .hero-card {
            padding: 1.5rem 1.6rem;
            border-radius: 24px;
            background: linear-gradient(135deg, rgba(255, 250, 242, 0.96), rgba(237, 220, 196, 0.88));
            border: 1px solid var(--line);
            box-shadow: 0 18px 48px rgba(87, 60, 38, 0.08);
            margin-bottom: 1.2rem;
        }

        .hero-eyebrow {
            text-transform: uppercase;
            letter-spacing: 0.18em;
            font-size: 0.78rem;
            color: var(--accent);
            margin-bottom: 0.5rem;
            font-weight: 700;
        }

        .hero-title {
            font-size: 2.1rem;
            line-height: 1.1;
            margin-bottom: 0.55rem;
        }

        .hero-copy {
            color: var(--muted);
            font-size: 1rem;
            max-width: 880px;
        }

        .mini-card {
            padding: 1rem 1.1rem;
            border-radius: 18px;
            background: var(--card);
            border: 1px solid var(--line);
            box-shadow: 0 10px 24px rgba(87, 60, 38, 0.05);
        }

        .movie-card {
            padding: 1rem 1.1rem;
            border-radius: 18px;
            background: var(--card-strong);
            border: 1px solid var(--line);
            min-height: 100%;
        }

        .movie-meta {
            color: var(--muted);
            font-size: 0.92rem;
            line-height: 1.55;
        }

        .poster-link {
            margin-top: 0.45rem;
            font-size: 0.78rem;
            line-height: 1.45;
            word-break: break-all;
        }

        .poster-link a {
            color: var(--accent);
            text-decoration: none;
        }

        .poster-link a:hover {
            text-decoration: underline;
        }

        .candidate-card {
            padding: 0.95rem 1rem;
            border-radius: 18px;
            background: var(--card-strong);
            border: 1px solid var(--line);
            min-height: 100%;
            margin-bottom: 1rem;
        }

        .candidate-title {
            font-family: Georgia, "Times New Roman", serif;
            font-size: 1.02rem;
            margin-bottom: 0.45rem;
            color: var(--ink);
        }

        [data-testid="stMetric"] {
            background: var(--card);
            border: 1px solid var(--line);
            padding: 0.95rem 1rem;
            border-radius: 18px;
        }

        [data-testid="stMetricLabel"] {
            color: var(--muted);
            font-weight: 700;
        }

        [data-testid="stMetricValue"] {
            font-family: Georgia, "Times New Roman", serif;
            color: var(--ink);
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource(show_spinner="Dang nap artifact va score lai cac pair...")
def get_app_data() -> AppArtifacts:
    return load_app_artifacts(PROJECT_ROOT)


def get_secret_value(name: str, fallback: str = "") -> str:
    try:
        value = st.secrets.get(name, fallback)
    except Exception:  # noqa: BLE001
        value = fallback
    return str(value).strip()


def format_probability(value: float | int | None) -> str:
    if value is None or pd.isna(value):
        return "-"
    return f"{float(value):.4f}"


def format_metric(value: float | int | None) -> str:
    if value is None or pd.isna(value):
        return "-"
    return f"{float(value):.3f}"


def format_intish(value: object) -> str:
    if value is None or pd.isna(value):
        return "-"
    try:
        return f"{int(float(value)):,}"
    except (TypeError, ValueError):
        return str(value)


def format_year(value: object) -> str:
    if value is None or pd.isna(value):
        return "-"
    try:
        return str(int(float(value)))
    except (TypeError, ValueError):
        return str(value)


def escape_text(value: object, fallback: str = "-") -> str:
    if value is None or pd.isna(value):
        return fallback
    text = str(value).strip()
    if not text:
        return fallback
    return html.escape(text)


def upgrade_poster_url(raw_url: object) -> str | None:
    if raw_url is None or pd.isna(raw_url):
        return None
    cleaned_url = str(raw_url).strip()
    if not cleaned_url:
        return None
    if "m.media-amazon.com/images/" not in cleaned_url:
        return cleaned_url
    return re.sub(
        r"\._V1_.*\.(jpg|jpeg|png)$",
        r"._V1_FMjpg_UX1200_.\1",
        cleaned_url,
        flags=re.IGNORECASE,
    )


def resolve_poster_urls(raw_url: object) -> tuple[str | None, str | None]:
    if raw_url is None or pd.isna(raw_url):
        return None, None
    cleaned_url = str(raw_url).strip()
    if not cleaned_url:
        return None, None
    return upgrade_poster_url(cleaned_url), cleaned_url


def render_poster_link(url: str | None, label: str) -> None:
    if not url:
        return
    escaped_url = html.escape(url, quote=True)
    escaped_label = html.escape(label)
    st.markdown(
        f"""
        <div class="poster-link">
            <strong>{escaped_label}:</strong>
            <a href="{escaped_url}" target="_blank" rel="noopener noreferrer">{escaped_url}</a>
        </div>
        """,
        unsafe_allow_html=True,
    )


def feature_signal_chart(feature_signal_frame: pd.DataFrame) -> alt.Chart:
    ordered = feature_signal_frame.sort_values("signal_value", ascending=False).copy()
    return (
        alt.Chart(ordered)
        .mark_bar(cornerRadiusEnd=6, color="#9a5f2d")
        .encode(
            x=alt.X("signal_value:Q", title="Signal value"),
            y=alt.Y("feature:N", sort="-x", title=None),
            tooltip=["feature", "signal_name", alt.Tooltip("signal_value:Q", format=".4f")],
        )
        .properties(height=max(250, len(ordered) * 30))
    )


def split_metric_chart(model_metrics: pd.DataFrame) -> alt.Chart:
    chart_frame = model_metrics[model_metrics["split"].isin(["train", "val", "test"])].copy()
    chart_frame["model_split"] = chart_frame["split"].str.upper()
    melted = chart_frame.melt(
        id_vars=["model_split"],
        value_vars=["macro_f1", "accuracy", "roc_auc"],
        var_name="metric_name",
        value_name="metric_value",
    )
    return (
        alt.Chart(melted)
        .mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6)
        .encode(
            x=alt.X("metric_name:N", title=None),
            y=alt.Y("metric_value:Q", title="Value", scale=alt.Scale(domain=[0, 1])),
            color=alt.Color("model_split:N", title="Split", scale=alt.Scale(range=["#9a5f2d", "#4c7f6d", "#b85c5c"])),
            xOffset="model_split:N",
            tooltip=["model_split", "metric_name", alt.Tooltip("metric_value:Q", format=".4f")],
        )
        .properties(height=320)
    )


def candidate_landscape_chart(candidate_frame: pd.DataFrame, ranking_model_family: str) -> alt.Chart:
    probability_column = f"{ranking_model_family}__probability"
    label_column = f"{ranking_model_family}__label"
    chart_frame = candidate_frame.copy().reset_index(drop=True)
    chart_frame["model_rank"] = chart_frame.index + 1
    chart_frame["rank_weight"] = len(chart_frame) - chart_frame.index
    chart_frame["positive_probability"] = pd.to_numeric(chart_frame[probability_column], errors="coerce")
    chart_frame["predicted_label"] = chart_frame[label_column].fillna("unknown").astype(str)
    chart_frame["candidate_name"] = chart_frame.apply(
        lambda row: f"{row.get('candidate_title', '-')} ({format_year(row.get('candidate_year'))})",
        axis=1,
    )
    for column_name in ("candidate_genres", "candidate_director", "llama3_label"):
        if column_name not in chart_frame.columns:
            chart_frame[column_name] = "-"

    return (
        alt.Chart(chart_frame)
        .mark_circle(opacity=0.88, stroke="#f8f3ea", strokeWidth=1.1)
        .encode(
            x=alt.X("cosine_similarity:Q", title="Cosine similarity"),
            y=alt.Y(
                "positive_probability:Q",
                title="Positive probability",
                scale=alt.Scale(domain=[0, 1]),
            ),
            color=alt.Color(
                "predicted_label:N",
                title="Predicted label",
                scale=alt.Scale(
                    domain=["positive", "borderline", "negative", "unknown"],
                    range=["#4c7f6d", "#c58b39", "#b85c5c", "#8d8175"],
                ),
            ),
            size=alt.Size(
                "rank_weight:Q",
                title="Model rank weight",
                scale=alt.Scale(range=[90, 430]),
                legend=None,
            ),
            tooltip=[
                alt.Tooltip("model_rank:Q", title="Model rank"),
                alt.Tooltip("rank:Q", title="Retrieval rank", format=".0f"),
                "candidate_name:N",
                alt.Tooltip("positive_probability:Q", format=".4f"),
                alt.Tooltip("cosine_similarity:Q", format=".4f"),
                "predicted_label:N",
                "llama3_label:N",
                "candidate_genres:N",
                "candidate_director:N",
            ],
        )
        .properties(height=340)
    )


def render_hero(app_data: AppArtifacts) -> None:
    best_model_family = app_data.best_model_info.get("best_model_family", "unknown")
    best_macro_f1 = app_data.best_model_info.get("best_model_val_macro_f1")
    best_threshold = app_data.best_model_info.get("best_model_selected_threshold")
    st.markdown(
        f"""
        <div class="hero-card">
            <div class="hero-eyebrow">Notebook Results + Live Ranking</div>
            <div class="hero-title">Movie Ranker Dashboard tren Streamlit</div>
            <div class="hero-copy">
                App nay doc truc tiep artifact trong <code>results/model_comparison_artifacts</code>,
                hien thi lai bang ket qua/plot tu notebook, va cho phep ban re-rank cac candidate pair
                bang 4 model da train. Gemini Flash duoc noi vao de giai thich tung cap phim bang tieng Viet.
                Model dung dau hien tai la <strong>{prettify_model_name(str(best_model_family))}</strong>
                voi validation macro F1 <strong>{format_metric(best_macro_f1)}</strong>
                o threshold <strong>{format_metric(best_threshold)}</strong>.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar(app_data: AppArtifacts) -> tuple[str, str]:
    env_api_key, env_model_name = read_gemini_defaults()
    secret_api_key = get_secret_value("GEMINI_API_KEY", env_api_key)
    secret_model_name = get_secret_value("GEMINI_MODEL", env_model_name or DEFAULT_GEMINI_MODEL)

    st.sidebar.markdown("### Runtime")
    st.sidebar.write(f"Artifact dir: `{app_data.artifact_dir}`")
    if app_data.pair_dataset_path is not None:
        st.sidebar.write(f"Pair dataset: `{app_data.pair_dataset_path.name}`")
    st.sidebar.write(f"Loaded models: `{len(app_data.models)}`")
    st.sidebar.write(f"Scored pairs: `{len(app_data.scored_pairs):,}`")

    if app_data.model_load_errors:
        st.sidebar.warning("Co model load loi.")
        for model_family, error_message in app_data.model_load_errors.items():
            st.sidebar.caption(f"{model_family}: {error_message}")

    st.sidebar.markdown("### Gemini Flash")
    st.sidebar.caption("Uu tien st.secrets/env, co the override tam thoi ngay trong UI.")
    manual_api_key = st.sidebar.text_input(
        "Gemini API Key override",
        value="",
        type="password",
        help="Neu de trong, app se dung GEMINI_API_KEY tu st.secrets hoac bien moi truong.",
    )
    manual_model_name = st.sidebar.text_input(
        "Gemini model",
        value=secret_model_name or DEFAULT_GEMINI_MODEL,
        help="Mac dinh la gemini-2.5-flash. App se tu doi alias cu va tu fallback sang Flash-Lite neu model chinh bi qua tai tam thoi.",
    )

    resolved_api_key = manual_api_key.strip() or secret_api_key
    resolved_model_name = normalize_gemini_model_name(manual_model_name or secret_model_name or DEFAULT_GEMINI_MODEL)

    if resolved_api_key:
        st.sidebar.success("Gemini API key da san sang.")
    else:
        st.sidebar.info("Chua co Gemini API key.")

    return resolved_api_key, resolved_model_name


def render_dashboard_tab(app_data: AppArtifacts) -> None:
    leaderboard = app_data.notebook_tables["leaderboard"].copy()
    threshold_summary = app_data.notebook_tables["threshold_summary"].copy()
    metrics_summary = app_data.notebook_tables["metrics_summary"].copy()
    recommended_feature_drops = app_data.notebook_tables["recommended_feature_drops"].copy()
    high_correlation_pairs = app_data.notebook_tables["high_correlation_pairs"].copy()
    feature_label_correlation = app_data.notebook_tables["feature_label_correlation"].copy()

    best_model_family = get_default_model_family(app_data)
    best_test_row = pd.Series(dtype="object")
    if best_model_family and not metrics_summary.empty:
        matches = metrics_summary[
            (metrics_summary["model_family"] == best_model_family) & (metrics_summary["split"] == "test")
        ]
        if not matches.empty:
            best_test_row = matches.iloc[0]

    top_metrics = st.columns(4)
    top_metrics[0].metric("Best Model", prettify_model_name(best_model_family or "unknown"))
    top_metrics[1].metric("Val Macro F1", format_metric(app_data.best_model_info.get("best_model_val_macro_f1")))
    top_metrics[2].metric("Best Threshold", format_metric(app_data.best_model_info.get("best_model_selected_threshold")))
    top_metrics[3].metric("Test Accuracy", format_metric(best_test_row.get("accuracy")))

    left_col, right_col = st.columns([1.15, 0.85])
    with left_col:
        st.subheader("Validation Leaderboard")
        leaderboard_display = leaderboard.copy()
        if not leaderboard_display.empty:
            leaderboard_display["model_family"] = leaderboard_display["model_family"].map(prettify_model_name)
        st.dataframe(leaderboard_display, hide_index=True, width="stretch")

    with right_col:
        st.subheader("Threshold Tuning Summary")
        threshold_display = threshold_summary.copy()
        if not threshold_display.empty:
            threshold_display["model_family"] = threshold_display["model_family"].map(prettify_model_name)
        st.dataframe(threshold_display, hide_index=True, width="stretch")

    plot_columns = st.columns(3)
    plot_keys = [
        ("comparison_plot", "Val/Test Macro F1"),
        ("best_confusion_matrix", "Best Model Confusion Matrix"),
        ("best_feature_signal", "Best Model Feature Signal"),
    ]
    for column, (image_key, title) in zip(plot_columns, plot_keys):
        with column:
            st.markdown(f"#### {title}")
            image_path = app_data.notebook_images.get(image_key)
            if image_path:
                st.image(str(image_path), width="stretch")
            else:
                st.info("Chua tim thay plot nay trong artifact.")

    with st.expander("Notebook diagnostics", expanded=False):
        diag_columns = st.columns(2)
        with diag_columns[0]:
            st.markdown("#### Feature Correlation Heatmap")
            image_path = app_data.notebook_images.get("feature_heatmap")
            if image_path:
                st.image(str(image_path), width="stretch")

            st.markdown("#### High Correlation Pairs")
            st.dataframe(high_correlation_pairs, hide_index=True, width="stretch")

            st.markdown("#### Suggested Feature Drops")
            st.dataframe(recommended_feature_drops, hide_index=True, width="stretch")

        with diag_columns[1]:
            st.markdown("#### Feature vs Label Correlation")
            image_path = app_data.notebook_images.get("feature_label_plot")
            if image_path:
                st.image(str(image_path), width="stretch")

            correlation_display = feature_label_correlation.copy()
            if "Unnamed: 0" in correlation_display.columns:
                correlation_display = correlation_display.rename(columns={"Unnamed: 0": "feature"})
            st.dataframe(correlation_display, hide_index=True, width="stretch")

        distribution_columns = st.columns(2)
        with distribution_columns[0]:
            st.markdown("#### Overall Feature Distribution")
            image_path = app_data.notebook_images.get("feature_distribution_overall")
            if image_path:
                st.image(str(image_path), width="stretch")
        with distribution_columns[1]:
            st.markdown("#### Distribution By Label")
            image_path = app_data.notebook_images.get("feature_distribution_by_label")
            if image_path:
                st.image(str(image_path), width="stretch")


def render_model_explorer_tab(app_data: AppArtifacts) -> None:
    metrics_summary = app_data.notebook_tables["metrics_summary"]
    per_class_metrics = app_data.notebook_tables["per_class_metrics"]
    feature_signal = app_data.notebook_tables["feature_signal"]
    threshold_summary = app_data.notebook_tables["threshold_summary"]

    model_options = list(app_data.models)
    default_model = get_default_model_family(app_data)
    default_index = model_options.index(default_model) if default_model in model_options else 0
    selected_model_family = st.selectbox(
        "Chon model de mo xeo ket qua",
        options=model_options,
        index=default_index,
        format_func=prettify_model_name,
    )

    selected_metrics = metrics_summary[metrics_summary["model_family"] == selected_model_family].copy()
    selected_threshold = threshold_summary[threshold_summary["model_family"] == selected_model_family].copy()
    selected_per_class = per_class_metrics[per_class_metrics["model_family"] == selected_model_family].copy()
    selected_feature_signal = feature_signal[feature_signal["model_family"] == selected_model_family].copy()

    summary_cols = st.columns(4)
    val_row = selected_metrics[selected_metrics["split"] == "val"].head(1)
    test_row = selected_metrics[selected_metrics["split"] == "test"].head(1)
    threshold_row = selected_threshold.head(1)
    summary_cols[0].metric("Validation Macro F1", format_metric(val_row["macro_f1"].iloc[0] if not val_row.empty else None))
    summary_cols[1].metric("Validation Accuracy", format_metric(val_row["accuracy"].iloc[0] if not val_row.empty else None))
    summary_cols[2].metric("Test Macro F1", format_metric(test_row["macro_f1"].iloc[0] if not test_row.empty else None))
    summary_cols[3].metric(
        "Selected Threshold",
        format_metric(threshold_row["selected_threshold"].iloc[0] if not threshold_row.empty else None),
    )

    chart_columns = st.columns([0.92, 1.08])
    with chart_columns[0]:
        st.markdown("#### Split Metrics")
        if not selected_metrics.empty:
            st.altair_chart(split_metric_chart(selected_metrics), width="stretch")
        else:
            st.info("Khong co metrics cho model nay.")

    with chart_columns[1]:
        st.markdown("#### Feature Signal")
        if not selected_feature_signal.empty:
            st.altair_chart(feature_signal_chart(selected_feature_signal), width="stretch")
        else:
            st.info("Khong co feature signal cho model nay.")

    tables_columns = st.columns(2)
    with tables_columns[0]:
        st.markdown("#### Threshold Detail")
        threshold_display = selected_threshold.copy()
        if not threshold_display.empty:
            threshold_display["model_family"] = threshold_display["model_family"].map(prettify_model_name)
        st.dataframe(threshold_display, hide_index=True, width="stretch")

    with tables_columns[1]:
        st.markdown("#### Per-Class Metrics")
        st.dataframe(selected_per_class, hide_index=True, width="stretch")


def render_movie_card(movie_row: pd.Series, title: str) -> None:
    st.markdown(f"#### {title}")
    display_poster_url, raw_poster_url = resolve_poster_urls(movie_row.get("post_url"))
    if display_poster_url:
        st.image(display_poster_url, width="stretch")
        render_poster_link(display_poster_url, "Poster URL")
        if raw_poster_url and raw_poster_url != display_poster_url:
            render_poster_link(raw_poster_url, "Thumbnail URL")

    st.markdown(
        f"""
        <div class="movie-card">
            <div class="movie-meta">
                <strong>{escape_text(movie_row.get('title'))}</strong><br>
                Nam: {format_year(movie_row.get('year'))}<br>
                Runtime: {format_intish(movie_row.get('runtime_minutes'))} phut<br>
                Rating: {escape_text(movie_row.get('rating'))}<br>
                Votes: {format_intish(movie_row.get('votes'))}<br>
                Director: {escape_text(movie_row.get('director'))}<br>
                Genres: {escape_text(movie_row.get('genres'))}<br>
                Cast: {escape_text(movie_row.get('cast'))}<br><br>
                {escape_text(movie_row.get('overview'))}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def build_movie_lookup(movie_catalog: pd.DataFrame) -> dict[int, str]:
    return {
        int(row.movie_id): str(row.display_name)
        for row in movie_catalog.itertuples(index=False)
        if pd.notna(row.movie_id)
    }


def build_pair_option_label(row: pd.Series, ranking_model_family: str) -> str:
    return (
        f"{row.get('candidate_title', '-')}"
        f" ({format_year(row.get('candidate_year'))})"
        f" | prob={format_probability(row.get(f'{ranking_model_family}__probability'))}"
        f" | cos={format_metric(row.get('cosine_similarity'))}"
        f" | rank={format_intish(row.get('rank'))}"
    )


def render_candidate_gallery(candidate_frame: pd.DataFrame, ranking_model_family: str) -> None:
    gallery_frame = candidate_frame.head(min(len(candidate_frame), 6)).copy().reset_index(drop=True)
    if gallery_frame.empty:
        return

    gallery_columns = st.columns(3)
    for index, row in gallery_frame.iterrows():
        with gallery_columns[index % 3]:
            display_poster_url, _ = resolve_poster_urls(row.get("candidate_post_url"))
            if display_poster_url:
                st.image(display_poster_url, width="stretch")

            st.markdown(
                f"""
                <div class="candidate-card">
                    <div class="candidate-title">#{index + 1}. {escape_text(row.get('candidate_title'))}</div>
                    <div class="movie-meta">
                        Nam: {format_year(row.get('candidate_year'))}<br>
                        Predicted label: {escape_text(str(row.get(f'{ranking_model_family}__label', '-')).title())}<br>
                        Positive probability: {format_probability(row.get(f'{ranking_model_family}__probability'))}<br>
                        Cosine similarity: {format_metric(row.get('cosine_similarity'))}<br>
                        Retrieval rank: {format_intish(row.get('rank'))}<br>
                        Genres: {escape_text(row.get('candidate_genres'))}<br>
                        Director: {escape_text(row.get('candidate_director'))}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            if display_poster_url:
                st.markdown(f"[Poster link]({display_poster_url})")


def render_pair_lab_tab(app_data: AppArtifacts, gemini_api_key: str, gemini_model: str) -> None:
    if app_data.scored_pairs.empty or app_data.anchor_catalog.empty:
        st.warning("Khong tim thay pair dataset de rank.")
        return

    movie_lookup = build_movie_lookup(app_data.anchor_catalog)
    model_options = list(app_data.models)
    default_model = get_default_model_family(app_data)
    model_index = model_options.index(default_model) if default_model in model_options else 0

    control_columns = st.columns([1.25, 0.8, 0.6, 0.7])
    selected_anchor_id = control_columns[0].selectbox(
        "Anchor movie",
        options=list(movie_lookup),
        index=0,
        format_func=lambda movie_id: movie_lookup[movie_id],
    )
    ranking_model_family = control_columns[1].selectbox(
        "Model xep hang",
        options=model_options,
        index=model_index,
        format_func=prettify_model_name,
    )
    top_k = control_columns[2].slider("Top K", min_value=5, max_value=20, value=10)
    positive_only = control_columns[3].checkbox("Chi hien predicted positive", value=False)

    anchor_pairs = build_anchor_candidate_frame(app_data.scored_pairs, selected_anchor_id, ranking_model_family)
    if positive_only:
        anchor_pairs = anchor_pairs[anchor_pairs[f"{ranking_model_family}__prediction"] == 1].copy()

    if anchor_pairs.empty:
        st.warning("Khong co candidate nao phu hop voi bo loc hien tai.")
        return

    anchor_movie = app_data.anchor_catalog[app_data.anchor_catalog["movie_id"] == selected_anchor_id].iloc[0]
    candidate_frame = anchor_pairs.head(top_k).copy()
    candidate_frame["poster_url"] = candidate_frame["candidate_post_url"].apply(upgrade_poster_url)
    display_frame = candidate_frame[
        [
            "candidate_title",
            "candidate_year",
            "poster_url",
            "rank",
            "cosine_similarity",
            f"{ranking_model_family}__probability",
            f"{ranking_model_family}__label",
            "binary_label",
            "llama3_label",
            "llama3_score",
        ]
    ].rename(
        columns={
            "candidate_title": "candidate_title",
            "candidate_year": "year",
            "poster_url": "poster_url",
            "rank": "retrieval_rank",
            "cosine_similarity": "cosine_similarity",
            f"{ranking_model_family}__probability": "positive_probability",
            f"{ranking_model_family}__label": "predicted_label",
            "binary_label": "binary_label",
            "llama3_label": "llama3_label",
            "llama3_score": "llama3_score",
        }
    )
    display_frame["binary_label"] = display_frame["binary_label"].apply(infer_label_name)

    st.markdown("#### Top candidates theo model da chon")
    st.dataframe(
        display_frame,
        hide_index=True,
        width="stretch",
        column_config={
            "poster_url": st.column_config.LinkColumn("poster_url"),
        },
    )

    st.markdown("#### Candidate landscape")
    st.caption("Moi cham la mot candidate. Cham to hon nghia la model dang xep no cao hon.")
    st.altair_chart(candidate_landscape_chart(candidate_frame, ranking_model_family), width="stretch")

    st.markdown("#### Candidate gallery")
    st.caption("Gallery hien top 6 candidate dau bang poster lon hon va link poster mo truc tiep.")
    render_candidate_gallery(candidate_frame, ranking_model_family)

    pair_labels = {row["pair_id"]: build_pair_option_label(row, ranking_model_family) for _, row in anchor_pairs.iterrows()}
    selected_pair_id = st.selectbox(
        "Chon mot candidate de xem chi tiet",
        options=list(pair_labels),
        format_func=lambda pair_id: pair_labels[pair_id],
    )
    selected_row = anchor_pairs[anchor_pairs["pair_id"] == selected_pair_id].iloc[0]
    candidate_movie = app_data.movie_catalog[app_data.movie_catalog["movie_id"] == int(selected_row["candidate_movie_id"])].iloc[0]
    model_summary = build_model_summary_rows(selected_row, app_data.models)

    hero_metrics = st.columns(4)
    hero_metrics[0].metric("Predicted Label", str(selected_row.get(f"{ranking_model_family}__label", "-")).title())
    hero_metrics[1].metric("Positive Probability", format_probability(selected_row.get(f"{ranking_model_family}__probability")))
    hero_metrics[2].metric("Notebook Binary Label", infer_label_name(selected_row.get("binary_label")).title())
    hero_metrics[3].metric("Llama3 Label", str(selected_row.get("llama3_label", "unknown")).title())

    movie_columns = st.columns(2)
    with movie_columns[0]:
        render_movie_card(anchor_movie, "Anchor Movie")
    with movie_columns[1]:
        render_movie_card(candidate_movie, "Candidate Movie")

    detail_columns = st.columns([0.9, 1.1])
    with detail_columns[0]:
        st.markdown("#### Feature cua cap phim")
        feature_frame = pd.DataFrame(
            {
                "feature": [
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
                ],
                "value": [
                    selected_row.get("cosine_similarity"),
                    selected_row.get("diff_year"),
                    selected_row.get("diff_runtime"),
                    selected_row.get("diff_rating"),
                    selected_row.get("gap_vote"),
                    selected_row.get("gap_gross"),
                    selected_row.get("same_director"),
                    selected_row.get("genre_overlap_count"),
                    selected_row.get("genre_jaccard"),
                    selected_row.get("cast_overlap_count"),
                    selected_row.get("cast_jaccard"),
                ],
            }
        )
        st.dataframe(feature_frame, hide_index=True, width="stretch")

        st.markdown("#### Notebook labels")
        st.write(f"Binary label: `{infer_label_name(selected_row.get('binary_label'))}`")
        st.write(f"Llama3 score: `{selected_row.get('llama3_score', '-')}`")
        st.write(f"Llama3 reason: {selected_row.get('llama3_reason', '-')}")

    with detail_columns[1]:
        st.markdown("#### Summary cua 4 model")
        st.dataframe(model_summary, hide_index=True, width="stretch")

    st.markdown("#### Gemini Flash explanation")
    st.caption(f"Model cau hinh hien tai: `{gemini_model}`")
    explanation_key = f"gemini::{selected_pair_id}::{ranking_model_family}"
    if st.button("Giai thich cap phim nay bang Gemini", width="content"):
        if not gemini_api_key:
            st.warning("Ban can cung cap GEMINI_API_KEY qua sidebar, st.secrets hoac bien moi truong.")
        else:
            with st.spinner("Gemini dang phan tich cap phim..."):
                try:
                    st.session_state[explanation_key] = generate_gemini_explanation(
                        api_key=gemini_api_key,
                        model_name=gemini_model,
                        selected_row=selected_row,
                        model_summary=model_summary,
                        ranking_model_family=ranking_model_family,
                    )
                except Exception as exc:  # noqa: BLE001
                    st.error(f"Khong goi duoc Gemini: {exc}")

    if explanation_key in st.session_state:
        st.markdown(st.session_state[explanation_key])


def main() -> None:
    inject_styles()
    app_data = get_app_data()
    gemini_api_key, gemini_model = render_sidebar(app_data)
    render_hero(app_data)

    tabs = st.tabs(["Notebook Dashboard", "Model Explorer", "Pair Ranker + Gemini"])
    with tabs[0]:
        render_dashboard_tab(app_data)
    with tabs[1]:
        render_model_explorer_tab(app_data)
    with tabs[2]:
        render_pair_lab_tab(app_data, gemini_api_key=gemini_api_key, gemini_model=gemini_model)


if __name__ == "__main__":
    main()
