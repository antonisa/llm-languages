#!/usr/bin/env python3
"""Skeleton plots for PolyWrite long-tail language evaluation."""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
from pathlib import Path
import re
from typing import Any
import unicodedata

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch
from matplotlib.offsetbox import AnnotationBbox, OffsetImage
from PIL import Image

try:
    from scripts import s04_analyze_runs as analyze_runs
    from scripts.s15_plot_style import apply_repo_plot_style
except ImportError:  # pragma: no cover
    import s04_analyze_runs as analyze_runs  # type: ignore
    from s15_plot_style import apply_repo_plot_style  # type: ignore


ROOT = Path(__file__).resolve().parents[1]
RESULTS_ROOT = ROOT / "results"
DEFAULT_RESULTS_ROOT = RESULTS_ROOT / "generations" / "figure3_4_polywrite_translated_effective"
DEFAULT_OUT_DIR = RESULTS_ROOT / "figures"
DEFAULT_SUMMARY_CSV = ROOT / "results" / "analysis" / "polywrite_overlap_sample_500" / "polywrite_long_tail_summary.csv"
DEFAULT_COVERAGE_CSV = ROOT / "data" / "final_language_coverage.csv"
DEFAULT_TAXONOMY_TXT = ROOT / "data" / "linguisticdiversity" / "lang2tax.txt"
DEFAULT_EFFECTIVE_RUNS_DIR = ROOT / "results" / "analysis" / "polywrite_overlap_sample_500" / "_tmp_effective_runs"
DEFAULT_TAXONOMY_MAP_CSV = ROOT / "results" / "analysis" / "polywrite_overlap_sample_500" / "polywrite_language_taxonomy_classes.csv"
DEFAULT_MAIN_FIGURE = RESULTS_ROOT / "figures" / "figure3_polywrite_long_tail_main.pdf"
DEFAULT_BUMP_FIGURE = RESULTS_ROOT / "figures" / "polywrite_bump_chart.pdf"
DEFAULT_HEATMAP_FIGURE = RESULTS_ROOT / "figures" / "polywrite_model_language_heatmap.pdf"
DEFAULT_SCATTER_FIGURE = RESULTS_ROOT / "figures" / "polywrite_scatter_log_rank.pdf"
DEFAULT_SLOPEGRAPH_FIGURE = RESULTS_ROOT / "figures" / "figure4_polywrite_taxonomy_slopegraph.pdf"
LOGOS_DIR = RESULTS_ROOT / "logos"
BIN_COUNT = 30

MODEL_ORDER = ["openai", "anthropic", "gemini", "llama", "qwen"]
MODEL_LABELS = {
    "openai": "GPT-5.4",
    "anthropic": "Claude Opus 4.6",
    "gemini": "Gemini 2.5 Flash",
    "llama": "Llama 3.2 1B",
    "qwen": "Qwen 2.5 3B",
}
MODEL_COLORS = {
    "openai": "#2C7FB8",
    "anthropic": "#1B9E77",
    "gemini": "#D95F02",
    "llama": "#7570B3",
    "qwen": "#E7298A",
}
DEFAULT_PREFIXES = {
    "openai": "polywrite500_temp07_openai_20260326",
    "gemini": "polywrite500_temp07_gemini_20260326",
    "anthropic": "polywrite500_temp07_anthropic_20260326",
    "llama": "polywrite500_temp07_llama_20260326",
    "qwen": "polywrite500_temp07_qwen_20260326",
}
REPLICATE_RE = re.compile(r"(?P<rep>r[1-5])(?:_|$)")
POLYWRITE_TAXONOMY_ALIASES = {
    "aka": "akan",
    "amh": "amharic",
    "bos": "bosnian",
    "ckb": "kurdish (sorani)",
    "dyu": "dyula",
    "ell": "greek",
    "epo": "esperanto",
    "est": "estonian",
    "fon": "fongbe",
    "grn": "guarani",
    "hin": "hindi",
    "kac": "jingpho",
    "kir": "kirghiz",
    "kon": "kongo",
    "lim": "limburgish",
    "luo": "luwo",
    "mni": "meithei",
    "nya": "chichewa",
    "pan": "eastern punjabi",
    "pap": "papiamentu",
    "srp": "serbian",
    "ssw": "swati",
    "urd": "urdu",
    "yue": "cantonese",
    "zho": "mandarin",
}

apply_repo_plot_style(plt)
SAVEFIG_DPI = 600


def pdf_out(path: Path) -> Path:
    return path.with_suffix(".pdf")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", type=Path, default=DEFAULT_RESULTS_ROOT)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--summary-csv", type=Path, default=DEFAULT_SUMMARY_CSV)
    parser.add_argument("--coverage-csv", type=Path, default=DEFAULT_COVERAGE_CSV)
    parser.add_argument("--taxonomy-txt", type=Path, default=DEFAULT_TAXONOMY_TXT)
    parser.add_argument("--effective-runs-dir", type=Path, default=DEFAULT_EFFECTIVE_RUNS_DIR)
    parser.add_argument("--taxonomy-map-csv", type=Path, default=DEFAULT_TAXONOMY_MAP_CSV)
    parser.add_argument("--main-figure", type=Path, default=DEFAULT_MAIN_FIGURE)
    parser.add_argument("--bump-figure", type=Path, default=DEFAULT_BUMP_FIGURE)
    parser.add_argument("--heatmap-figure", type=Path, default=DEFAULT_HEATMAP_FIGURE)
    parser.add_argument("--scatter-figure", type=Path, default=DEFAULT_SCATTER_FIGURE)
    parser.add_argument("--slopegraph-figure", type=Path, default=DEFAULT_SLOPEGRAPH_FIGURE)
    parser.add_argument("--glotlid-model-path", type=Path, default=analyze_runs.DEFAULT_GLOTLID_MODEL)
    parser.add_argument("--glotlid-repo", default=analyze_runs.DEFAULT_GLOTLID_REPO)
    parser.add_argument("--glotlid-filename", default=analyze_runs.DEFAULT_GLOTLID_FILENAME)
    parser.add_argument("--download-glotlid", action="store_true", default=True)
    parser.add_argument("--no-download-glotlid", dest="download_glotlid", action="store_false")
    parser.add_argument("--min-text-chars", type=int, default=20)
    parser.add_argument("--rolling-window", type=int, default=12)
    parser.add_argument("--task-ids", default="polywrite,polywrite_translated")
    parser.add_argument(
        "--language-order",
        choices=["observed_difficulty", "external_rank"],
        default="observed_difficulty",
        help="How to order languages on the x-axis.",
    )
    parser.add_argument(
        "--run-prefixes",
        default=",".join(f"{key}:{prefix}" for key, prefix in DEFAULT_PREFIXES.items()),
        help="Comma-separated key:run_id_prefix pairs.",
    )
    return parser.parse_args()


def provider_key(provider: str, model_slug: str) -> str:
    label = model_slug.lower()
    provider = provider.lower()
    if "gpt" in label or provider == "openai":
        return "openai"
    if "claude" in label or provider == "anthropic":
        return "anthropic"
    if "gemini" in label or provider == "gemini":
        return "gemini"
    if "llama" in label:
        return "llama"
    if "qwen" in label:
        return "qwen"
    return provider


def logo_path(key: str) -> Path | None:
    lookup = {
        "openai": LOGOS_DIR / "openai.png",
        "anthropic": LOGOS_DIR / "claude.png",
        "gemini": LOGOS_DIR / "gemini.png",
        "llama": LOGOS_DIR / "llama.png",
        "qwen": LOGOS_DIR / "qwen.png",
    }
    path = lookup.get(key)
    return path if path and path.exists() else None


def model_display_label(df: pd.DataFrame, model_key: str) -> str:
    if "model_label" in df.columns:
        labels = (
            df[df["model_key"] == model_key]["model_label"]
            .dropna()
            .astype(str)
            .str.strip()
        )
        labels = labels[labels != ""]
        if not labels.empty:
            return str(labels.iloc[0])
    return MODEL_LABELS[model_key]


def parse_prefix_map(raw: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for item in raw.split(","):
        piece = item.strip()
        if not piece:
            continue
        if ":" not in piece:
            raise ValueError(f"Invalid --run-prefixes item: {piece}")
        key, prefix = piece.split(":", 1)
        out[key.strip()] = prefix.strip()
    return out


def discover_matching_files(results_root: Path, prefix: str) -> list[analyze_runs.RunSelection]:
    rows: list[analyze_runs.RunSelection] = []
    prefix_lower = prefix.lower()
    for provider_dir in sorted(p for p in results_root.iterdir() if p.is_dir()):
        for model_dir in sorted(p for p in provider_dir.iterdir() if p.is_dir()):
            for path in sorted(model_dir.rglob("*.jsonl")):
                if not analyze_runs.is_valid_jsonl(path):
                    continue
                run_id = analyze_runs.parse_run_id(path.name)
                run_id_base = run_id.split("__", 1)[0]
                if not run_id_base.lower().startswith(prefix_lower):
                    continue
                rows.append(
                    analyze_runs.RunSelection(
                        provider=provider_dir.name,
                        model_slug=model_dir.name,
                        run_id=run_id_base,
                        run_timestamp=analyze_runs.parse_ts_from_name_or_mtime(path),
                        path=path,
                    )
                )
    return sorted(rows, key=lambda row: (row.provider, row.model_slug, row.run_id))


def replicate_id_from_run_id(run_id: str) -> str | None:
    match = REPLICATE_RE.search(run_id)
    if not match:
        return None
    return match.group("rep")


def merge_effective_rows(selections: list[analyze_runs.RunSelection]) -> tuple[list[dict[str, Any]], dt.datetime]:
    effective_rows: dict[tuple[str, str], tuple[bool, dt.datetime, dict[str, Any]]] = {}
    latest_ts = max(selection.run_timestamp for selection in selections)
    ordered = sorted(selections, key=lambda row: (row.run_timestamp, row.path.as_posix()))
    for selection in ordered:
        with selection.path.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                item_id = str(row.get("item_id") or "")
                task_id = str(row.get("task_id") or "")
                if not item_id or not task_id:
                    continue
                key = (item_id, task_id)
                has_err = row.get("error") not in (None, {}, "")
                prev = effective_rows.get(key)
                if prev is None or (prev[0] and not has_err) or (prev[0] == has_err and selection.run_timestamp >= prev[1]):
                    effective_rows[key] = (has_err, selection.run_timestamp, row)
    merged = [payload for _has_err, _ts, payload in effective_rows.values()]
    merged.sort(key=lambda row: (str(row.get("task_id") or ""), str(row.get("item_id") or "")))
    return merged, latest_ts


def build_effective_selections(
    results_root: Path,
    prefix: str,
    effective_runs_dir: Path,
) -> list[analyze_runs.RunSelection]:
    discovered = discover_matching_files(results_root, prefix)
    grouped: dict[tuple[str, str, str], list[analyze_runs.RunSelection]] = {}
    for selection in discovered:
        rep = replicate_id_from_run_id(selection.run_id)
        if rep is None:
            continue
        grouped.setdefault((selection.provider, selection.model_slug, rep), []).append(selection)

    selections: list[analyze_runs.RunSelection] = []
    for (provider, model_slug, rep), rows in sorted(grouped.items()):
        merged_rows, latest_ts = merge_effective_rows(rows)
        out_dir = effective_runs_dir / provider / model_slug
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"{prefix}_{rep}__{model_slug}.jsonl"
        with out_path.open("w", encoding="utf-8") as handle:
            for row in merged_rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        selections.append(
            analyze_runs.RunSelection(
                provider=provider,
                model_slug=model_slug,
                run_id=f"{prefix}_{rep}",
                run_timestamp=latest_ts,
                path=out_path,
            )
        )
    return selections


def load_rank_map(path: Path) -> dict[str, dict[str, Any]]:
    rank_map: dict[str, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            language_id = str(row.get("language_id") or "").strip().lower()
            if not language_id:
                continue
            raw_rank = str(row.get("rank") or "").strip()
            rank = int(raw_rank) if raw_rank.isdigit() else 10**9
            rank_map[language_id] = {
                "rank": rank,
                "language_name": str(row.get("name") or "").strip(),
            }
    return rank_map


def normalize_taxonomy_name(value: str) -> str:
    text = unicodedata.normalize("NFKD", str(value or "").strip().lower())
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    text = text.replace("&", " and ")
    text = text.replace("(", " ").replace(")", " ")
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return " ".join(text.split())


def load_taxonomy_class_map(path: Path) -> dict[str, tuple[str, int]]:
    class_map: dict[str, tuple[str, int]] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            raw_name, raw_class = line.rsplit(",", 1)
            class_map[normalize_taxonomy_name(raw_name)] = (raw_name, int(raw_class))
    return class_map


def build_taxonomy_assignments(summary_df: pd.DataFrame, taxonomy_txt: Path) -> pd.DataFrame:
    taxonomy_map = load_taxonomy_class_map(taxonomy_txt)
    rows: list[dict[str, Any]] = []
    seen = (
        translated_task_df(summary_df)[["target_language", "language_name"]]
        .drop_duplicates()
        .sort_values(["target_language", "language_name"])
    )
    for record in seen.to_dict("records"):
        code = str(record["target_language"] or "").strip().lower()
        language_name = str(record["language_name"] or "").strip()
        candidates: list[tuple[str, str]] = []
        if language_name:
            candidates.append(("language_name", language_name))
        alias = POLYWRITE_TAXONOMY_ALIASES.get(code)
        if alias:
            candidates.append(("alias", alias))
        if code:
            candidates.append(("code", code))

        matched = None
        for source, candidate in candidates:
            norm_candidate = normalize_taxonomy_name(candidate)
            if norm_candidate in taxonomy_map:
                raw_name, class_id = taxonomy_map[norm_candidate]
                matched = {
                    "target_language": code,
                    "language_name": language_name,
                    "taxonomy_name": raw_name,
                    "taxonomy_class": class_id,
                    "mapping_source": source,
                }
                break
        if matched is None:
            matched = {
                "target_language": code,
                "language_name": language_name,
                "taxonomy_name": "",
                "taxonomy_class": np.nan,
                "mapping_source": "unmapped",
            }
        rows.append(matched)

    assignments = pd.DataFrame.from_records(rows)
    return assignments.sort_values(["taxonomy_class", "target_language"], na_position="last").reset_index(drop=True)


def build_long_tail_records(args: argparse.Namespace) -> pd.DataFrame:
    task_ids = [task.strip() for task in args.task_ids.split(",") if task.strip()]
    prefix_map = parse_prefix_map(args.run_prefixes)

    model_path = analyze_runs.ensure_glotlid_model(
        args.glotlid_model_path,
        args.download_glotlid,
        repo_id=args.glotlid_repo,
        filename=args.glotlid_filename,
    )
    predictor = analyze_runs.GlotLidPredictor.load(model_path)
    coverage_rows = analyze_runs.load_coverage_rows(args.coverage_csv)
    coverage_alias_map, _ = analyze_runs.build_coverage_maps(coverage_rows)
    translation_refs = analyze_runs.load_translation_references(coverage_rows)
    verified_support_sets = analyze_runs.load_langid_confirmed_support_sets()
    code_benchmark_tasks = analyze_runs.load_code_benchmark_tasks()
    rank_map = load_rank_map(args.coverage_csv)

    records: list[dict[str, Any]] = []
    for model_key in MODEL_ORDER:
        prefix = prefix_map.get(model_key)
        if not prefix:
            continue
        selections = build_effective_selections(args.results_root, prefix, args.effective_runs_dir)
        for selection in selections:
            _summary, _language_rows, _unsupported, _task_rows, _performed_rows, language_task_rows = analyze_runs.analyze_run(
                selection=selection,
                coverage_alias_map=coverage_alias_map,
                translation_refs=translation_refs,
                predictor=predictor,
                min_text_chars=args.min_text_chars,
                verified_support_sets=verified_support_sets,
                code_benchmark_tasks=code_benchmark_tasks,
            )
            for row in language_task_rows:
                task_id = str(row.get("task_id") or "")
                if task_id not in task_ids:
                    continue
                non_refusal = float(row.get("non_refusal") or 0)
                positive = float(row.get("positive") or 0)
                records.append(
                    {
                        "model_key": provider_key(selection.provider, selection.model_slug),
                        "provider": selection.provider,
                        "model_slug": selection.model_slug,
                        "run_id": selection.run_id,
                        "run_timestamp_utc": selection.run_timestamp.isoformat().replace("+00:00", "Z"),
                        "task_id": task_id,
                        "prompt_variant": "translated" if task_id.endswith("_translated") else "english",
                        "target_language": str(row.get("target_language") or "").strip().lower(),
                        "language_name": str(row.get("language_name") or "").strip(),
                        "language_rank": rank_map.get(str(row.get("target_language") or "").strip().lower(), {}).get("rank", 10**9),
                        "records": int(row.get("records") or 0),
                        "refused": int(row.get("refused") or 0),
                        "non_refusal": int(non_refusal),
                        "positive": int(positive),
                        "lid_match_rate": (positive / non_refusal) if non_refusal > 0 else np.nan,
                        "refusal_rate": (float(row.get("refused") or 0) / float(row.get("records") or 1))
                        if float(row.get("records") or 0) > 0
                        else np.nan,
                    }
                )
    if not records:
        raise ValueError("No PolyWrite long-tail records found. Check run prefixes and results paths.")
    return pd.DataFrame.from_records(records)


def summarize_records(df: pd.DataFrame) -> pd.DataFrame:
    grouped = (
        df.groupby(["model_key", "provider", "model_slug", "task_id", "prompt_variant", "target_language", "language_name", "language_rank"], dropna=False)
        .agg(
            replicate_count=("run_id", "nunique"),
            lid_match_rate_mean=("lid_match_rate", "mean"),
            lid_match_rate_std=("lid_match_rate", "std"),
            refusal_rate_mean=("refusal_rate", "mean"),
            refusal_rate_std=("refusal_rate", "std"),
            non_refusal_mean=("non_refusal", "mean"),
        )
        .reset_index()
    )
    grouped["lid_match_rate_std"] = grouped["lid_match_rate_std"].fillna(0.0)
    grouped["refusal_rate_std"] = grouped["refusal_rate_std"].fillna(0.0)
    grouped["model_key"] = pd.Categorical(grouped["model_key"], categories=MODEL_ORDER, ordered=True)
    return grouped.sort_values(["task_id", "language_rank", "target_language", "model_key"]).reset_index(drop=True)


def language_order(df: pd.DataFrame, task_id: str, order_mode: str) -> list[str]:
    subset = df[df["task_id"] == task_id].copy()
    if order_mode == "observed_difficulty":
        order_df = (
            subset.groupby(["target_language", "language_name"], dropna=False)
            .agg(
                avg_lid_match=("lid_match_rate_mean", "mean"),
                avg_refusal=("refusal_rate_mean", "mean"),
                language_rank=("language_rank", "min"),
            )
            .reset_index()
            .sort_values(
                ["avg_lid_match", "avg_refusal", "language_rank", "language_name", "target_language"],
                ascending=[False, True, True, True, True],
            )
        )
    else:
        order_df = (
            subset.groupby(["target_language", "language_name", "language_rank"], dropna=False)
            .size()
            .reset_index(name="n")
            .sort_values(["language_rank", "language_name", "target_language"])
        )
    return order_df["target_language"].tolist()


def rolling_mean(values: np.ndarray, window: int) -> np.ndarray:
    if values.size == 0:
        return values
    out = np.full(values.shape, np.nan, dtype=float)
    for idx in range(values.size):
        lo = max(0, idx - window + 1)
        segment = values[lo : idx + 1]
        valid = segment[~np.isnan(segment)]
        out[idx] = valid.mean() if valid.size else np.nan
    return out


def difficulty_bins(ordered_langs: list[str], label_map: dict[str, str], bin_count: int) -> list[dict[str, Any]]:
    if not ordered_langs:
        return []
    chunks = np.array_split(np.array(ordered_langs, dtype=object), min(bin_count, len(ordered_langs)))
    bins: list[dict[str, Any]] = []
    for idx, chunk in enumerate(chunks):
        langs = [str(item) for item in chunk.tolist()]
        rep_idx = len(langs) // 2
        representative = langs[rep_idx]
        bins.append(
            {
                "index": idx,
                "langs": langs,
                "label": label_map.get(representative, representative),
                "code": representative,
            }
        )
    return bins


def translated_task_df(summary_df: pd.DataFrame) -> pd.DataFrame:
    task_df = summary_df[summary_df["task_id"] == "polywrite_translated"].copy()
    if task_df.empty:
        raise ValueError("No polywrite_translated rows found in summary data.")
    return task_df


def translated_bins(summary_df: pd.DataFrame, order_mode: str) -> tuple[pd.DataFrame, list[str], list[dict[str, Any]], dict[str, str]]:
    task_df = translated_task_df(summary_df)
    ordered_langs = language_order(task_df, "polywrite_translated", order_mode)
    label_map = task_df.groupby("target_language", dropna=False)["language_name"].first().to_dict()
    bins = difficulty_bins(ordered_langs, label_map, BIN_COUNT)
    return task_df, ordered_langs, bins, label_map


def add_logo_at_point(ax: Any, model_key: str, x: float, y: float, *, xybox: tuple[float, float] = (12, 0), zoom: float = 0.028) -> None:
    path = logo_path(model_key)
    if path is None or np.isnan(y):
        return
    image = Image.open(path).convert("RGBA")
    image_box = OffsetImage(image, zoom=zoom)
    annotation = AnnotationBbox(
        image_box,
        (x, y),
        xybox=xybox,
        boxcoords="offset points",
        frameon=False,
        annotation_clip=False,
    )
    ax.add_artist(annotation)


def plot_main_figure(summary_df: pd.DataFrame, out_path: Path, rolling_window: int, order_mode: str) -> None:
    out_path = pdf_out(out_path)
    task_df, _ordered_langs, bins, _label_map = translated_bins(summary_df, order_mode)
    x_positions = np.arange(len(bins), dtype=float)

    bars_df = (
        task_df.groupby("target_language", dropna=False)
        .agg(avg_lid_match=("lid_match_rate_mean", "mean"))
        .reset_index()
    )
    bar_map = dict(zip(bars_df["target_language"], bars_df["avg_lid_match"]))
    bar_values = np.array(
        [np.nanmean([bar_map.get(lang, np.nan) for lang in bucket["langs"]]) for bucket in bins],
        dtype=float,
    )

    fig, ax = plt.subplots(figsize=(18, 6.5))
    bar_width = 1.0
    ax.bar(
        x_positions,
        bar_values,
        width=bar_width,
        color="#F6C8A8",
        edgecolor="black",
        linewidth=1.35,
        alpha=0.55,
        zorder=1,
    )

    logo_y_offsets = {
        "openai": 16,
        "anthropic": 8,
        "gemini": 0,
        "llama": -8,
        "qwen": -16,
    }
    for model_key in MODEL_ORDER:
        model_df = task_df[task_df["model_key"] == model_key].copy()
        if model_df.empty:
            continue
        model_mean_map = dict(zip(model_df["target_language"], model_df["lid_match_rate_mean"]))
        model_std_map = dict(zip(model_df["target_language"], model_df["lid_match_rate_std"]))
        y = np.array(
            [np.nanmean([model_mean_map.get(lang, np.nan) for lang in bucket["langs"]]) for bucket in bins],
            dtype=float,
        )
        y_std = np.array(
            [np.nanmean([model_std_map.get(lang, np.nan) for lang in bucket["langs"]]) for bucket in bins],
            dtype=float,
        )
        y_roll = rolling_mean(y, max(1, min(rolling_window, len(bins))))
        y_std_roll = rolling_mean(y_std, max(1, min(rolling_window, len(bins))))
        lower = np.clip(y_roll - y_std_roll, 0.0, 1.05)
        upper = np.clip(y_roll + y_std_roll, 0.0, 1.05)
        ax.fill_between(
            x_positions,
            lower,
            upper,
            color=MODEL_COLORS[model_key],
            alpha=0.12,
            linewidth=0,
            zorder=2,
        )
        ax.plot(
            x_positions,
            y_roll,
            color=MODEL_COLORS[model_key],
            linewidth=2.8,
            label=model_display_label(task_df, model_key),
            zorder=3,
        )
        valid_idx = np.where(~np.isnan(y_roll))[0]
        if valid_idx.size:
            last_idx = int(valid_idx[-1])
            add_logo_at_point(ax, model_key, x_positions[last_idx], float(y_roll[last_idx]), xybox=(12, logo_y_offsets.get(model_key, 0)))

    ax.set_ylim(0.0, 1.05)
    ax.set_ylabel("LangID Match")
    ax.set_xlabel("")
    if bins:
        ax.set_xticks(x_positions)
        ax.set_xticklabels([bucket["code"] for bucket in bins], rotation=40, ha="right", fontsize=9)
    else:
        ax.set_xticks([])
    ax.grid(axis="y", linestyle="--", linewidth=0.55, alpha=0.5, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_xlim(-0.5, len(bins) - 0.5)

    line_handles, line_labels = ax.get_legend_handles_labels()
    if line_handles:
        ax.legend(
            line_handles,
            line_labels,
            frameon=True,
            fancybox=True,
            framealpha=0.92,
            edgecolor="black",
            fontsize=8.1,
            loc="upper center",
            ncol=len(line_handles),
            bbox_to_anchor=(0.5, 1.16),
        )

    fig.tight_layout(rect=[0, 0, 1, 0.95])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=SAVEFIG_DPI, bbox_inches="tight")
    plt.close(fig)


def plot_bump_chart(summary_df: pd.DataFrame, out_path: Path, order_mode: str) -> None:
    out_path = pdf_out(out_path)
    task_df, _ordered_langs, bins, _label_map = translated_bins(summary_df, order_mode)
    x_positions = np.arange(len(bins), dtype=float)
    fig, ax = plt.subplots(figsize=(17, 6))

    rank_table: dict[str, list[float]] = {key: [] for key in MODEL_ORDER}
    for bucket in bins:
        bucket_rows = task_df[task_df["target_language"].isin(bucket["langs"])].copy()
        model_means = (
            bucket_rows.groupby("model_key", dropna=False)["lid_match_rate_mean"]
            .mean()
            .reindex(MODEL_ORDER)
        )
        ranks = model_means.rank(ascending=False, method="average")
        for model_key in MODEL_ORDER:
            rank_table[model_key].append(float(ranks.get(model_key, np.nan)))

    for model_key in MODEL_ORDER:
        y = np.asarray(rank_table[model_key], dtype=float)
        ax.plot(x_positions, y, color=MODEL_COLORS[model_key], linewidth=3.0, zorder=3)
        valid = np.where(~np.isnan(y))[0]
        if valid.size:
            idx = int(valid[-1])
            add_logo_at_point(ax, model_key, x_positions[idx], float(y[idx]), xybox=(12, 0), zoom=0.03)

    ax.set_ylim(5.25, 0.75)
    ax.set_yticks([1, 2, 3, 4, 5])
    ax.set_ylabel("Rank (1 = best)")
    ax.set_xticks(x_positions)
    ax.set_xticklabels([bucket["code"] for bucket in bins], rotation=40, ha="right", fontsize=9)
    ax.set_xlabel("Language Difficulty Bins")
    ax.grid(axis="y", linestyle="--", linewidth=0.55, alpha=0.45)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=SAVEFIG_DPI, bbox_inches="tight")
    plt.close(fig)


def plot_model_language_heatmap(summary_df: pd.DataFrame, out_path: Path, order_mode: str) -> None:
    out_path = pdf_out(out_path)
    task_df, _ordered_langs, bins, _label_map = translated_bins(summary_df, order_mode)
    model_scores: dict[str, list[float]] = {key: [] for key in MODEL_ORDER}
    overall: dict[str, float] = {}
    for model_key in MODEL_ORDER:
        model_rows = task_df[task_df["model_key"] == model_key]
        overall[model_key] = float(model_rows["lid_match_rate_mean"].mean())
        score_map = dict(zip(model_rows["target_language"], model_rows["lid_match_rate_mean"]))
        model_scores[model_key] = [
            float(np.nanmean([score_map.get(lang, np.nan) for lang in bucket["langs"]])) for bucket in bins
        ]
    sorted_models = sorted(MODEL_ORDER, key=lambda key: overall.get(key, np.nan), reverse=True)
    matrix = np.array([model_scores[key] for key in sorted_models], dtype=float)

    fig, ax = plt.subplots(figsize=(16, 4.5))
    im = ax.imshow(matrix, aspect="auto", cmap="viridis", vmin=0.0, vmax=1.0)
    ax.set_yticks(np.arange(len(sorted_models)))
    ax.set_yticklabels([model_display_label(task_df, key) for key in sorted_models], fontsize=10)
    ax.set_xticks(np.arange(len(bins)))
    ax.set_xticklabels([bucket["code"] for bucket in bins], rotation=40, ha="right", fontsize=8.5)
    ax.set_xlabel("Language Difficulty Bins")
    ax.set_ylabel("Model")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    cbar = fig.colorbar(im, ax=ax, fraction=0.026, pad=0.02)
    cbar.set_label("LangID Match")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=SAVEFIG_DPI, bbox_inches="tight")
    plt.close(fig)


def plot_scatter_log_rank(summary_df: pd.DataFrame, out_path: Path) -> None:
    out_path = pdf_out(out_path)
    task_df = translated_task_df(summary_df).copy()
    fig, ax = plt.subplots(figsize=(17, 6))
    for model_key in MODEL_ORDER:
        model_df = task_df[task_df["model_key"] == model_key].copy()
        if model_df.empty:
            continue
        model_df = model_df.sort_values(["language_rank", "target_language"]).copy()
        x = pd.to_numeric(model_df["language_rank"], errors="coerce").to_numpy(dtype=float)
        y = pd.to_numeric(model_df["lid_match_rate_mean"], errors="coerce").to_numpy(dtype=float)
        valid = ~(np.isnan(x) | np.isnan(y) | (x <= 0))
        x = x[valid]
        y = y[valid]
        order = np.argsort(x)
        x = x[order]
        y = y[order]
        ax.scatter(x, y, s=18, alpha=0.18, color=MODEL_COLORS[model_key], linewidths=0, zorder=1)
        y_roll = rolling_mean(y, 12)
        ax.plot(
            x,
            y_roll,
            color=MODEL_COLORS[model_key],
            linewidth=2.5,
            label=model_display_label(task_df, model_key),
            zorder=3,
        )
    ax.set_xscale("log")
    ax.set_ylim(0.0, 1.05)
    ax.set_xlabel("Language Rank (log scale)")
    ax.set_ylabel("LangID Match")
    ax.grid(axis="y", linestyle="--", linewidth=0.55, alpha=0.45)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=True, fancybox=True, framealpha=0.92, edgecolor="black", fontsize=8.1, loc="upper right", ncol=2)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=SAVEFIG_DPI, bbox_inches="tight")
    plt.close(fig)


def plot_slopegraph(raw_df: pd.DataFrame, summary_df: pd.DataFrame, taxonomy_df: pd.DataFrame, out_path: Path) -> None:
    out_path = pdf_out(out_path)
    class_df = translated_task_df(summary_df).merge(
        taxonomy_df, on=["target_language", "language_name"], how="left"
    )
    class_df = class_df.dropna(subset=["taxonomy_class"]).copy()
    class_df["taxonomy_class"] = class_df["taxonomy_class"].astype(int)
    raw_class_df = raw_df[raw_df["task_id"] == "polywrite_translated"].merge(
        taxonomy_df, on=["target_language", "language_name"], how="left"
    )
    raw_class_df = raw_class_df.dropna(subset=["taxonomy_class"]).copy()
    raw_class_df["taxonomy_class"] = raw_class_df["taxonomy_class"].astype(int)
    class_order = [5, 4, 3, 2, 1, 0]
    x_positions = np.arange(len(class_order), dtype=float)

    fig, ax = plt.subplots(figsize=(10.2, 5.8))
    for x in x_positions:
        ax.axvline(x, color="#D1D1D1", linewidth=1.0, zorder=0)

    legend_handles: list[Any] = []
    legend_labels: list[str] = []
    y_mean_min = 1.05
    y_mean_max = 0.0
    for model_key in MODEL_ORDER:
        model_df = class_df[class_df["model_key"] == model_key].copy()
        means = (
            model_df.groupby("taxonomy_class", dropna=False)["lid_match_rate_mean"]
            .mean()
            .reindex(class_order)
            .to_numpy(dtype=float)
        )
        replicate_class_means = (
            raw_class_df[raw_class_df["model_key"] == model_key]
            .groupby(["run_id", "taxonomy_class"], dropna=False)["lid_match_rate"]
            .mean()
            .reset_index()
        )
        band = (
            replicate_class_means.groupby("taxonomy_class", dropna=False)["lid_match_rate"]
            .std()
            .reindex(class_order)
            .fillna(0.0)
            .to_numpy(dtype=float)
        )
        lower = np.clip(means - band, 0.0, 1.05)
        upper = np.clip(means + band, 0.0, 1.05)
        if np.isfinite(means).any():
            y_mean_min = min(y_mean_min, float(np.nanmin(means)))
            y_mean_max = max(y_mean_max, float(np.nanmax(means)))
        ax.fill_between(
            x_positions,
            lower,
            upper,
            color=MODEL_COLORS[model_key],
            alpha=0.12,
            linewidth=0,
            zorder=2,
        )
        (line,) = ax.plot(
            x_positions,
            means,
            color=MODEL_COLORS[model_key],
            linewidth=2.8,
            marker="o",
            markersize=5.4,
            markerfacecolor="white",
            markeredgewidth=1.4,
            zorder=3,
        )
        legend_handles.append(line)
        legend_labels.append(model_display_label(class_df, model_key))
        valid = np.where(~np.isnan(means))[0]
        if valid.size:
            first_idx = int(valid[0])
            last_idx = int(valid[-1])
            add_logo_at_point(ax, model_key, x_positions[first_idx], float(means[first_idx]), xybox=(-18, 0), zoom=0.03)
            add_logo_at_point(ax, model_key, x_positions[last_idx], float(means[last_idx]), xybox=(18, 0), zoom=0.03)

    ax.set_xlim(-0.25, 5.25)
    y_min = max(0.0, y_mean_min - 0.03)
    y_max = min(1.05, y_mean_max + 0.02)
    ax.set_ylim(y_min, y_max)
    ax.set_xticks(x_positions)
    ax.set_xticklabels([str(i) for i in class_order])
    ax.set_ylabel("Avg. LangID Match")
    ax.set_xlabel("Language Class")
    ax.grid(axis="y", linestyle="--", linewidth=0.55, alpha=0.45)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(
        legend_handles,
        legend_labels,
        frameon=True,
        fancybox=True,
        framealpha=0.92,
        edgecolor="black",
        fontsize=8.1,
        loc="upper center",
        ncol=len(legend_handles),
        bbox_to_anchor=(0.5, 1.16),
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=SAVEFIG_DPI, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    args = parse_args()
    raw_df = build_long_tail_records(args)
    summary_df = summarize_records(raw_df)
    taxonomy_df = build_taxonomy_assignments(summary_df, args.taxonomy_txt)

    args.summary_csv.parent.mkdir(parents=True, exist_ok=True)
    summary_df.to_csv(args.summary_csv, index=False)
    args.taxonomy_map_csv.parent.mkdir(parents=True, exist_ok=True)
    taxonomy_df.to_csv(args.taxonomy_map_csv, index=False)

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    plot_main_figure(
        summary_df,
        args.main_figure,
        rolling_window=args.rolling_window,
        order_mode=args.language_order,
    )
    plot_bump_chart(summary_df, args.bump_figure, order_mode=args.language_order)
    plot_model_language_heatmap(summary_df, args.heatmap_figure, order_mode=args.language_order)
    plot_scatter_log_rank(summary_df, args.scatter_figure)
    plot_slopegraph(raw_df, summary_df, taxonomy_df, args.slopegraph_figure)

    print(f"Wrote {args.summary_csv}")
    print(f"Wrote {args.taxonomy_map_csv}")
    print(f"Wrote {args.main_figure}")
    print(f"Wrote {args.bump_figure}")
    print(f"Wrote {args.heatmap_figure}")
    print(f"Wrote {args.scatter_figure}")
    print(f"Wrote {args.slopegraph_figure}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
