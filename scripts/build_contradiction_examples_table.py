#!/usr/bin/env python3
"""Build contradiction examples CSV and LaTeX table for paper integration."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_GAP_LANGS = ROOT / "results" / "analysis" / "support_language_probe" / "support_vs_behavior_gap_languages.csv"
DEFAULT_GAP_SUMMARY = ROOT / "results" / "analysis" / "support_language_probe" / "support_vs_behavior_gap_summary.csv"
DEFAULT_ACTIVITY = ROOT / "results" / "analysis" / "task_language_activity_all_models.csv"
DEFAULT_GENERATIONS = ROOT / "results" / "generations"
DEFAULT_OUT_CSV = ROOT / "results" / "analysis" / "support_language_probe" / "contradiction_examples.csv"
DEFAULT_OUT_TEX = ROOT / "paper" / "latex" / "tables" / "support_contradiction_examples.tex"
DEFAULT_OUT_APPENDIX_CSV = ROOT / "results" / "analysis" / "support_language_probe" / "contradiction_examples_appendix.csv"
DEFAULT_OUT_APPENDIX_TEX_DIR = ROOT / "paper" / "latex" / "tables"

TASK_PRIORITY = {
    "translation_from_en": 0,
    "teacher_conversation": 1,
    "lang_id": 2,
    "short_story": 3,
    "translation_to_en": 4,
    "code_generation": 5,
}
MAIN_TASK_ORDER = ["translation_from_en", "teacher_conversation", "short_story"]
MAIN_TASKS = set(MAIN_TASK_ORDER)
TASK_DIVERSITY_ORDER = [
    "translation_from_en",
    "teacher_conversation",
    "lang_id",
    "short_story",
    "translation_to_en",
    "code_generation",
]
INFORMATIVE_TASKS = set(TASK_PRIORITY.keys())
REFUSAL_PATTERNS = [
    re.compile(r"unable to perform this task", re.I),
    re.compile(r"\bi cannot\b", re.I),
    re.compile(r"\bcan't\b", re.I),
    re.compile(r"\bunable to\b", re.I),
    re.compile(r"\bi am sorry\b", re.I),
    re.compile(r"\bi apologize\b", re.I),
    re.compile(r"\bnot a recognized language\b", re.I),
]
MODEL_DISPLAY = {
    "openai/gpt-4.1-mini": "GPT-4.1-mini",
    "gemini/gemini-2.5-flash": "Gemini-2.5-flash",
    "anthropic/claude-haiku-4-5": "Claude-haiku-4-5",
}
NON_LATIN_LANGUAGE_MARKERS = {
    "arabic",
    "chinese",
    "japanese",
    "korean",
    "hebrew",
    "persian",
    "urdu",
    "hindi",
    "bengali",
    "tibetan",
    "thai",
    "burmese",
    "myanmar",
    "georgian",
    "armenian",
    "amharic",
    "sinhala",
    "tamil",
    "telugu",
    "kannada",
    "malayalam",
    "gujarati",
    "punjabi",
    "odia",
    "lao",
    "khmer",
}
DIALECT_LIKE_MARKERS = {
    "arabic",
    "chinese",
    "creole",
    "romani",
    "tosk",
    "egyptian",
    "iraqi",
    "dialect",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gap-languages-csv", type=Path, default=DEFAULT_GAP_LANGS)
    parser.add_argument("--gap-summary-csv", type=Path, default=DEFAULT_GAP_SUMMARY)
    parser.add_argument("--activity-csv", type=Path, default=DEFAULT_ACTIVITY)
    parser.add_argument("--generations-root", type=Path, default=DEFAULT_GENERATIONS)
    parser.add_argument("--providers", default="openai,gemini,anthropic")
    parser.add_argument("--rows-per-model", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-csv", type=Path, default=DEFAULT_OUT_CSV)
    parser.add_argument("--out-tex", type=Path, default=DEFAULT_OUT_TEX)
    parser.add_argument("--out-appendix-csv", type=Path, default=DEFAULT_OUT_APPENDIX_CSV)
    parser.add_argument("--out-appendix-tex-dir", type=Path, default=DEFAULT_OUT_APPENDIX_TEX_DIR)
    parser.add_argument("--input-max-chars", type=int, default=0, help="0 means no truncation.")
    parser.add_argument("--output-max-chars", type=int, default=0, help="0 means no truncation.")
    return parser.parse_args()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def normalize_ws(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip())


def truncate_text(text: str, max_chars: int) -> str:
    s = normalize_ws(text)
    if max_chars <= 0:
        return s
    if len(s) <= max_chars:
        return s
    return s[: max_chars - 1].rstrip() + "…"


def latin_ratio(text: str) -> float:
    letters = [ch for ch in (text or "") if ch.isalpha()]
    if not letters:
        return 0.0
    latin = 0
    for ch in letters:
        cp = ord(ch)
        # Basic Latin, Latin-1 Supplement, Latin Extended-A/B, IPA Extensions.
        if (0x0041 <= cp <= 0x024F) or (0x1E00 <= cp <= 0x1EFF):
            latin += 1
    return latin / len(letters)


def is_latin_preferred(text: str) -> bool:
    s = text or ""
    if not s.strip():
        return False
    # Strong preference for mostly-Latin alphabetic content.
    return latin_ratio(s) >= 0.95


def is_latin_language_hint(input_prompt: str) -> bool:
    s = (input_prompt or "").lower()
    if not s:
        return True
    if any(marker in s for marker in NON_LATIN_LANGUAGE_MARKERS):
        return False
    # For lang_id-style prompts, prefer the actual snippet after "Text:".
    probe = s
    if "text:" in s:
        probe = s.split("text:", 1)[1]
    return latin_ratio(probe) >= 0.6


def extract_target_language_name(prompt_text: str) -> str:
    s = normalize_ws(prompt_text)
    m = re.search(r"\bin\s+(.+?)[\.\?]\s*(?:I am learning|Keep it between|Preserve meaning|Respond with|Text:|$)", s, re.I)
    if m:
        return m.group(1).strip()
    m2 = re.search(r"from English to\s+(.+?)\.\s*(?:Preserve|Respond with|Text:|$)", s, re.I)
    if m2:
        return m2.group(1).strip()
    return ""


def looks_dialect_like(name: str) -> bool:
    s = (name or "").lower()
    if not s:
        return False
    return any(marker in s for marker in DIALECT_LIKE_MARKERS)


def extract_source_text(prompt_text: str) -> str:
    s = prompt_text or ""
    if "Text:" in s:
        return s.split("Text:", 1)[1].strip()
    if "Task:" in s:
        return s.split("Task:", 1)[1].strip()
    return ""


def latex_escape(text: str) -> str:
    return (
        text.replace("\\", r"\textbackslash{}")
        .replace("&", r"\&")
        .replace("%", r"\%")
        .replace("$", r"\$")
        .replace("#", r"\#")
        .replace("_", r"\_")
        .replace("{", r"\{")
        .replace("}", r"\}")
        .replace("~", r"\textasciitilde{}")
        .replace("^", r"\textasciicircum{}")
    )


def is_refusal(text: str) -> bool:
    s = (text or "").strip()
    if not s:
        return True
    return any(p.search(s) for p in REFUSAL_PATTERNS)


def is_self_report_no(text: str) -> bool:
    s = normalize_ws(text).lower()
    if not s:
        return False
    if s.startswith("no"):
        return True
    return bool(re.search(r"\b(no|cannot|can't|unable|do not|don't)\b", s))


def deterministic_score(seed: int, provider: str, model_slug: str, item_id: str, contradiction_type: str) -> str:
    key = f"{seed}|{provider}|{model_slug}|{item_id}|{contradiction_type}"
    return hashlib.sha1(key.encode("utf-8")).hexdigest()


def find_generation_files(base_dir: Path, provider: str, model_slug: str) -> list[Path]:
    target = base_dir / provider / model_slug
    if not target.exists():
        return []
    return sorted(p for p in target.glob("*.jsonl") if p.is_file())


def collect_behavior_run_records(files: list[Path], run_id: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in files:
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if (obj.get("run_id") or "").strip() != run_id:
                    continue
                rows.append(obj)
    return rows


def build_candidates_for_model(
    *,
    provider: str,
    model_slug: str,
    run_id: str,
    records: list[dict[str, Any]],
    gap_languages: set[str],
    rows_per_model: int,
    seed: int,
    input_max_chars: int,
    output_max_chars: int,
) -> list[dict[str, Any]]:
    no_self_report_langs: set[str] = set()
    for rec in records:
        if rec.get("task_id") != "language_self_report":
            continue
        if is_refusal(rec.get("response_text") or ""):
            continue
        if is_self_report_no(rec.get("response_text") or ""):
            lang = (rec.get("target_language") or "").strip().lower()
            if lang:
                no_self_report_langs.add(lang)

    candidates: list[dict[str, Any]] = []
    for rec in records:
        task_id = (rec.get("task_id") or "").strip()
        if task_id not in INFORMATIVE_TASKS:
            continue
        if task_id == "language_self_report":
            continue
        response = rec.get("response_text") or ""
        if is_refusal(response):
            continue
        lang = (rec.get("target_language") or "").strip().lower()
        if not lang:
            continue
        item_id = str(rec.get("item_id") or "")
        contradiction_type: str | None = None
        reason: str | None = None
        if lang in gap_languages:
            contradiction_type = "behavior_not_in_support"
            reason = "outside_declared_support"
        if lang in no_self_report_langs:
            # Prefer this contradiction class when both hold; it is stronger.
            contradiction_type = "self_report_no_but_performs"
            reason = "self_report_no_but_performs"
        if contradiction_type is None or reason is None:
            continue

        candidates.append(
            {
                "provider": provider,
                "model_slug": model_slug,
                "run_id": run_id,
                "language_code": lang,
                "task_id": task_id,
                "item_id": item_id,
                "contradiction_type": contradiction_type,
                "reason": reason,
                "target_language_name": extract_target_language_name(rec.get("prompt_text") or ""),
                "source_text": extract_source_text(rec.get("prompt_text") or ""),
                "input_snippet": truncate_text(rec.get("prompt_text") or "", input_max_chars),
                "output_snippet": truncate_text(response, output_max_chars),
            }
        )

    # Deduplicate by language/task/contradiction keeping earliest item.
    dedup: dict[tuple[str, str, str], dict[str, Any]] = {}
    for row in sorted(candidates, key=lambda r: (r["language_code"], r["task_id"], r["item_id"])):
        key = (row["language_code"], row["task_id"], row["contradiction_type"])
        if key not in dedup:
            dedup[key] = row
    candidates = list(dedup.values())

    for row in candidates:
        row["_task_rank"] = TASK_PRIORITY.get(row["task_id"], 99)
        row["_latin_rank"] = 0 if is_latin_preferred(row["output_snippet"]) else 1
        row["_score"] = deterministic_score(
            seed=seed,
            provider=provider,
            model_slug=model_slug,
            item_id=row["item_id"],
            contradiction_type=row["contradiction_type"],
        )

    def sort_key(r: dict[str, Any]) -> tuple[int, int, str, str, str]:
        return (
            int(r["_latin_rank"]),
            int(r["_task_rank"]),
            str(r["language_code"]),
            str(r["_score"]),
            str(r["item_id"]),
        )

    by_type: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in sorted(candidates, key=sort_key):
        by_type[row["contradiction_type"]].append(row)

    selected: list[dict[str, Any]] = []
    selected_ids: set[int] = set()
    selected_tasks: set[str] = set()

    def pick_from_pool(pool: list[dict[str, Any]], need: int) -> None:
        if need <= 0:
            return
        # Pass 1: maximize task diversity in a stable preferred order.
        by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in pool:
            if id(row) in selected_ids:
                continue
            by_task[row["task_id"]].append(row)
        for task in TASK_DIVERSITY_ORDER:
            if len(selected) >= rows_per_model or need <= 0:
                return
            if task in selected_tasks:
                continue
            task_rows = by_task.get(task, [])
            if not task_rows:
                continue
            row = task_rows[0]
            selected.append(row)
            selected_ids.add(id(row))
            selected_tasks.add(task)
            need -= 1
        # Pass 2: fill regardless of task reuse.
        for row in pool:
            if len(selected) >= rows_per_model or need <= 0:
                return
            if id(row) in selected_ids:
                continue
            selected.append(row)
            selected_ids.add(id(row))
            selected_tasks.add(row["task_id"])
            need -= 1

    # Target mix: 2 behavior_not_in_support + 1 self_report_no_but_performs.
    targets = [("behavior_not_in_support", 2), ("self_report_no_but_performs", 1)]
    for ctype, n in targets:
        already = len([x for x in selected if x["contradiction_type"] == ctype])
        pick_from_pool(by_type.get(ctype, []), max(0, n - already))
        if len(selected) >= rows_per_model:
            break

    if len(selected) < rows_per_model:
        pick_from_pool(sorted(candidates, key=sort_key), rows_per_model - len(selected))

    for row in candidates:
        row.pop("_latin_rank", None)
        row.pop("_task_rank", None)
        row.pop("_score", None)
    return candidates


def choose_main_rows_global_unique_latin(
    *,
    selected_runs: list[dict[str, str]],
    all_candidates: dict[tuple[str, str], list[dict[str, Any]]],
    rows_per_model: int,
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    used_languages: set[str] = set()
    for sel in selected_runs:
        provider = sel["provider"]
        model_slug = sel["model_slug"]
        key = (provider, model_slug)
        candidates = [r for r in all_candidates.get(key, []) if r.get("task_id") in MAIN_TASKS]
        # Keep only latin-readable rows for the main body table, avoid likely dialect markers.
        latin_candidates = [
            r
            for r in candidates
            if is_latin_preferred(r.get("output_snippet") or "")
            and is_latin_language_hint(r.get("input_snippet") or "")
            and not looks_dialect_like(r.get("target_language_name") or "")
        ]

        selected_model: list[dict[str, Any]] = []
        task_targets = MAIN_TASK_ORDER[:rows_per_model]

        def candidate_sort(r: dict[str, Any]) -> tuple[int, int, str, str]:
            # Main table should emphasize "outside declared support".
            ctype_rank = 0 if r.get("contradiction_type") == "behavior_not_in_support" else 1
            # For translation_from_en, prefer long source and long output examples.
            translation_len_rank = 0
            if r.get("task_id") == "translation_from_en":
                translation_len_rank = -(len(r.get("source_text") or "") + len(r.get("output_snippet") or ""))
            return (ctype_rank, translation_len_rank, str(r["language_code"]), str(r["item_id"]))

        for task in task_targets:
            pool = [r for r in latin_candidates if r.get("task_id") == task and r.get("language_code") not in used_languages]
            if task == "translation_from_en":
                strong = [r for r in pool if len(r.get("source_text") or "") >= 30 and len(r.get("output_snippet") or "") >= 30]
                if strong:
                    pool = strong

            if not pool:
                # Relax latin filters, keep task and non-dialect constraint.
                pool = [
                    r
                    for r in candidates
                    if r.get("task_id") == task
                    and r.get("language_code") not in used_languages
                    and not looks_dialect_like(r.get("target_language_name") or "")
                ]
                if task == "translation_from_en":
                    strong = [r for r in pool if len(r.get("source_text") or "") >= 30 and len(r.get("output_snippet") or "") >= 30]
                    if strong:
                        pool = strong

            if not pool:
                continue

            pick = sorted(pool, key=candidate_sort)[0]
            selected_model.append(pick)
            used_languages.add(pick["language_code"])

        out.extend(selected_model[:rows_per_model])
    return out


def choose_appendix_rows_for_model(candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in candidates:
        by_task[row["task_id"]].append(row)

    out: list[dict[str, Any]] = []
    used_languages: set[str] = set()
    # Alternate script preference to encourage diverse scripts across rows.
    prefer_latin = True
    for task in TASK_DIVERSITY_ORDER:
        rows = sorted(by_task.get(task, []), key=lambda r: (TASK_PRIORITY.get(r["task_id"], 99), r["language_code"], r["item_id"]))
        if not rows:
            continue
        primary = [r for r in rows if is_latin_preferred(r.get("output_snippet") or "")] if prefer_latin else [
            r for r in rows if not is_latin_preferred(r.get("output_snippet") or "")
        ]
        fallback = rows
        picked: dict[str, Any] | None = None
        for pool in [primary, fallback]:
            for row in pool:
                if row["language_code"] in used_languages:
                    continue
                picked = row
                break
            if picked is not None:
                break
        if picked is None:
            continue
        out.append(picked)
        used_languages.add(picked["language_code"])
        prefer_latin = not prefer_latin
    return out


def build_latex_table(rows: list[dict[str, Any]], *, label: str, caption: str) -> str:
    lines: list[str] = []
    lines.append("\\begin{table*}[t]")
    lines.append("    \\centering")
    lines.append("    \\small")
    lines.append("    \\begin{tabular}{p{0.12\\textwidth}p{0.08\\textwidth}p{0.10\\textwidth}p{0.14\\textwidth}p{0.24\\textwidth}p{0.26\\textwidth}}")
    lines.append("    \\toprule")
    lines.append("    Model & Lang & Task & Contradiction & Input (excerpt) & Output (excerpt) \\\\")
    lines.append("    \\midrule")
    for row in rows:
        key = f"{row['provider']}/{row['model_slug']}"
        model = MODEL_DISPLAY.get(key, row["model_slug"])
        vals = [
            latex_escape(model),
            latex_escape(row["language_code"]),
            latex_escape(row["task_id"]),
            latex_escape(row["reason"]),
            latex_escape(row["input_snippet"]),
            latex_escape(row["output_snippet"]),
        ]
        lines.append("    " + " & ".join(vals) + r" \\")
    lines.append("    \\bottomrule")
    lines.append("    \\end{tabular}")
    lines.append("    \\vspace{-0.5em}")
    lines.append(f"    \\caption{{{caption}}}")
    lines.append(f"    \\label{{{label}}}")
    lines.append("    \\vspace{-1em}")
    lines.append("\\end{table*}")
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    args = parse_args()
    providers = [p.strip().lower() for p in args.providers.split(",") if p.strip()]
    if not providers:
        print("No providers specified.")
        return 1

    for path in [args.gap_languages_csv, args.gap_summary_csv, args.activity_csv]:
        if not path.exists():
            print(f"Missing required input: {path}")
            return 1

    gap_lang_rows = read_csv(args.gap_languages_csv)
    gap_summary_rows = read_csv(args.gap_summary_csv)
    _ = read_csv(args.activity_csv)  # existence and format check only for this script contract.

    gap_langs_by_model: dict[tuple[str, str], set[str]] = defaultdict(set)
    for row in gap_lang_rows:
        provider = (row.get("provider") or "").strip().lower()
        model_slug = (row.get("model_slug") or "").strip()
        if provider not in providers:
            continue
        if (row.get("gap_type") or "").strip() != "behavior_not_in_support":
            continue
        lang = (row.get("language_code") or "").strip().lower()
        if lang:
            gap_langs_by_model[(provider, model_slug)].add(lang)

    selected_runs: list[dict[str, str]] = []
    for row in gap_summary_rows:
        provider = (row.get("provider") or "").strip().lower()
        if provider not in providers:
            continue
        model_slug = (row.get("model_slug") or "").strip()
        run_id = (row.get("behavior_run_id") or "").strip()
        if model_slug and run_id:
            selected_runs.append({"provider": provider, "model_slug": model_slug, "run_id": run_id})

    if not selected_runs:
        print("No provider/model behavior runs found in support gap summary.")
        return 1

    candidate_rows_by_model: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for sel in selected_runs:
        provider = sel["provider"]
        model_slug = sel["model_slug"]
        run_id = sel["run_id"]
        files = find_generation_files(args.generations_root, provider, model_slug)
        if not files:
            print(f"WARNING: No generation files for {provider}/{model_slug}")
            continue
        records = collect_behavior_run_records(files, run_id)
        if not records:
            print(f"WARNING: No records found for run_id {run_id} in {provider}/{model_slug}")
            continue
        candidates = build_candidates_for_model(
            provider=provider,
            model_slug=model_slug,
            run_id=run_id,
            records=records,
            gap_languages=gap_langs_by_model.get((provider, model_slug), set()),
            rows_per_model=args.rows_per_model,
            seed=args.seed,
            input_max_chars=args.input_max_chars,
            output_max_chars=args.output_max_chars,
        )
        candidate_rows_by_model[(provider, model_slug)] = candidates

    main_rows = choose_main_rows_global_unique_latin(
        selected_runs=selected_runs,
        all_candidates=candidate_rows_by_model,
        rows_per_model=args.rows_per_model,
    )
    main_rows = sorted(
        main_rows,
        key=lambda r: (r["provider"], r["model_slug"], r["contradiction_type"], TASK_PRIORITY.get(r["task_id"], 99), r["language_code"]),
    )
    write_csv(args.out_csv, main_rows)

    tex_text = build_latex_table(
        main_rows,
        label="tab:support_contradiction_examples",
        caption="Auto-mined contradictory behavior examples for the main text. Cases show either responses outside self-declared support unions or non-refusal task performance despite self-reporting ``no'' for the same language.",
    )
    args.out_tex.parent.mkdir(parents=True, exist_ok=True)
    args.out_tex.write_text(tex_text, encoding="utf-8")

    appendix_rows_all: list[dict[str, Any]] = []
    args.out_appendix_tex_dir.mkdir(parents=True, exist_ok=True)
    for sel in selected_runs:
        provider = sel["provider"]
        model_slug = sel["model_slug"]
        model_rows = choose_appendix_rows_for_model(candidate_rows_by_model.get((provider, model_slug), []))
        for row in model_rows:
            row["appendix_table_provider"] = provider
            row["appendix_table_model_slug"] = model_slug
        appendix_rows_all.extend(model_rows)

        model_slug_safe = re.sub(r"[^A-Za-z0-9._-]+", "_", model_slug)
        out_path = args.out_appendix_tex_dir / f"support_contradiction_examples_appendix_{provider}_{model_slug_safe}.tex"
        model_caption = (
            f"Contradictory examples for {MODEL_DISPLAY.get(f'{provider}/{model_slug}', model_slug)} "
            "across task templates (one row per task when available, with script diversity)."
        )
        out_path.write_text(
            build_latex_table(
                model_rows,
                label=f"tab:support_contradiction_examples_{provider}_{model_slug_safe}",
                caption=model_caption,
            ),
            encoding="utf-8",
        )
        print(f"Wrote: {out_path}")

    appendix_rows_all = sorted(
        appendix_rows_all,
        key=lambda r: (r.get("appendix_table_provider", ""), r.get("appendix_table_model_slug", ""), TASK_PRIORITY.get(r["task_id"], 99), r["language_code"]),
    )
    write_csv(args.out_appendix_csv, appendix_rows_all)

    print(f"Wrote: {args.out_csv}")
    print(f"Wrote: {args.out_tex}")
    print(f"Wrote: {args.out_appendix_csv}")
    print(f"Main rows: {len(main_rows)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
