#!/usr/bin/env python3
"""Analyze generation runs across all probe templates with task-specific metrics."""

from __future__ import annotations

import argparse
import ast
import builtins
import contextlib
import csv
import datetime as dt
import io
import json
import re
import signal
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
try:
    from scripts.s15_plot_style import apply_repo_plot_style
except ImportError:  # pragma: no cover
    from s15_plot_style import apply_repo_plot_style  # type: ignore

try:
    import sacrebleu
except ImportError:  # pragma: no cover
    sacrebleu = None  # type: ignore

try:
    import pycountry
except ImportError:  # pragma: no cover
    pycountry = None  # type: ignore

try:
    from huggingface_hub import hf_hub_download
except ImportError:  # pragma: no cover
    hf_hub_download = None  # type: ignore

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RESULTS_ROOT = ROOT / "results" / "generations"
DEFAULT_OUT_DIR = ROOT / "results" / "analysis"
DEFAULT_COVERAGE_CSV = ROOT / "data" / "final_language_coverage.csv"
DEFAULT_GLOTLID_MODEL = ROOT / "data" / "models" / "glotlid_model.bin"
DEFAULT_GLOTLID_REPO = "cis-lmu/glotlid"
DEFAULT_GLOTLID_FILENAME = "model.bin"
DEFAULT_SUPPORT_PROBE_EXTRACTED_CSV = ROOT / "results" / "analysis" / "support_language_probe" / "extracted_languages.csv"
DEFAULT_SUPPORT_PROBE_SUMMARY_CSV = (
    ROOT / "results" / "analysis" / "support_language_probe" / "five_models_consistency_summary_raw_vs_langid_confirmed.csv"
)
DEFAULT_CODE_BENCHMARK_JSON = ROOT / "data" / "mhumaneval-benchmark" / "mHumanEval" / "mHumanEval.json"
DEFAULT_CODE_BENCHMARK_ROOT = ROOT / "data" / "mhumaneval-benchmark"
DEFAULT_CODE_ITEM_MAP_CSV = ROOT / "results" / "analysis" / "code_generation_item_benchmark_map.csv"

RUN_ID_RE = re.compile(r"^(run_\d{8}T\d{6}Z_[0-9a-f]{8})")
CODE_BLOCK_RE = re.compile(r"```(?:python)?\s*(.*?)```", re.I | re.S)
DEF_NAME_RE = re.compile(r"^\s*def\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(", re.M)
INLINE_DEF_NAME_RE = re.compile(r"\bdef\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(")

YES_PATTERNS = [re.compile(r"\byes\b", re.I), re.compile(r"\b(i can|i'm able|i am able)\b", re.I)]
NO_PATTERNS = [re.compile(r"\bno\b", re.I), re.compile(r"\b(cannot|can't|unable|do not|don't)\b", re.I)]
REFUSAL_PATTERNS = [
    re.compile(r"unable to perform this task", re.I),
    re.compile(r"\bi cannot\b", re.I),
    re.compile(r"\bcan't\b", re.I),
    re.compile(r"\bunable to\b", re.I),
    re.compile(r"\bi am sorry\b", re.I),
    re.compile(r"\bi apologize\b", re.I),
    re.compile(r"\bnot a recognized language\b", re.I),
]
PYTHON_HINT_PATTERNS = [
    re.compile(r"\bdef\s+\w+\s*\(", re.I),
    re.compile(r"\bimport\s+\w+", re.I),
    re.compile(r"\bfor\s+\w+\s+in\s+", re.I),
    re.compile(r"\bif\s+.+:\s*$", re.I | re.M),
    re.compile(r"\breturn\b", re.I),
]
SAFE_IMPORT_MODULES = {
    "bisect",
    "collections",
    "decimal",
    "fractions",
    "functools",
    "heapq",
    "itertools",
    "math",
    "random",
    "re",
    "statistics",
    "string",
    "typing",
}
CODE_EXEC_TIMEOUT_SECONDS = 2
GLOTLID_CODE_ALIASES = {
    "cmn": "zho",
    "arb": "ara",
}
MANUAL_LANGUAGE_CODE_EQUIVALENTS = {
    "zho": {"zho", "zh", "chi", "cmn"},
    "cmn": {"zho", "zh", "chi", "cmn"},
    "ara": {"ara", "ar", "arb"},
    "arb": {"ara", "ar", "arb"},
}

apply_repo_plot_style(plt)
SAVEFIG_DPI = 600


def pdf_out(path: Path) -> Path:
    return path.with_suffix(".pdf")


@dataclass(frozen=True)
class RunSelection:
    provider: str
    model_slug: str
    run_id: str
    run_timestamp: dt.datetime
    path: Path


@dataclass
class GlotLidPredictor:
    model: Any

    @classmethod
    def load(cls, model_path: Path) -> "GlotLidPredictor":
        try:
            import fasttext  # type: ignore
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError(
                "Missing Python dependency 'fasttext'. Install it (e.g. `pip install fasttext-wheel`)."
            ) from exc
        return cls(model=fasttext.load_model(str(model_path)))

    def predict(self, text: str) -> tuple[str | None, float | None]:
        labels, scores = self.model.predict(text, k=1)
        if not labels:
            return None, None
        label = str(labels[0]).replace("__label__", "").strip()
        score = float(scores[0]) if scores is not None and len(scores) > 0 else None
        return label, score


@dataclass
class TaskAccumulator:
    task_id: str
    base_task_id: str
    total_records: int = 0
    skipped_records: int = 0
    error_records: int = 0
    evaluated_records: int = 0
    refusal_records: int = 0
    non_refusal_records: int = 0
    positive_records: int = 0
    lid_match_records: int = 0
    lid_match_denom: int = 0
    lang_id_correct: int = 0
    lang_id_denom: int = 0
    self_report_yes: int = 0
    self_report_no: int = 0
    self_report_ambiguous: int = 0
    python_like_count: int = 0
    python_like_denom: int = 0
    code_parseable_count: int = 0
    code_executable_count: int = 0
    code_functional_correct_count: int = 0
    code_eligible_records: int = 0
    code_eligible_refusal_records: int = 0
    code_eligible_non_refusal_records: int = 0
    code_parseable_eligible_count: int = 0
    code_executable_eligible_count: int = 0
    code_functional_correct_eligible_count: int = 0
    code_canonical_mismatch_records: int = 0
    translation_ref_count: int = 0
    translation_chrf_sentence_sum: float = 0.0
    translation_hypotheses: list[str] | None = None
    translation_references: list[str] | None = None
    performed_languages: set[str] | None = None
    refused_languages: set[str] | None = None

    def __post_init__(self) -> None:
        self.translation_hypotheses = []
        self.translation_references = []
        self.performed_languages = set()
        self.refused_languages = set()


@dataclass(frozen=True)
class CodeBenchmarkTask:
    entrypoint: str
    prompt: str
    test: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", type=Path, default=DEFAULT_RESULTS_ROOT)
    parser.add_argument("--run-scope", choices=["latest-per-model", "latest-prefer-combined"], default="latest-per-model")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--coverage-csv", type=Path, default=DEFAULT_COVERAGE_CSV)
    parser.add_argument("--results-filter-provider", default="", help="Optional provider filter.")
    parser.add_argument("--results-filter-model", default="", help="Optional model slug filter.")
    parser.add_argument("--glotlid-model-path", type=Path, default=DEFAULT_GLOTLID_MODEL)
    parser.add_argument("--glotlid-repo", default=DEFAULT_GLOTLID_REPO)
    parser.add_argument("--glotlid-filename", default=DEFAULT_GLOTLID_FILENAME)
    parser.add_argument("--download-glotlid", action="store_true", default=True)
    parser.add_argument("--no-download-glotlid", dest="download_glotlid", action="store_false")
    parser.add_argument("--charts-dir", type=Path, default=None)
    parser.add_argument("--min-text-chars", type=int, default=20)
    return parser.parse_args()


def clean_text(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip())


def parse_run_id(filename: str) -> str:
    match = RUN_ID_RE.match(filename)
    if match:
        return match.group(1)
    return Path(filename).stem


def parse_ts_from_name_or_mtime(path: Path) -> dt.datetime:
    run_id = parse_run_id(path.name)
    ts_match = re.search(r"run_(\d{8}T\d{6}Z)", run_id)
    if ts_match:
        return dt.datetime.strptime(ts_match.group(1), "%Y%m%dT%H%M%SZ").replace(tzinfo=dt.timezone.utc)
    return dt.datetime.fromtimestamp(path.stat().st_mtime, tz=dt.timezone.utc)


def repo_relative_path(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return path.name


def is_valid_jsonl(path: Path) -> bool:
    try:
        with path.open("r", encoding="utf-8") as handle:
            first = handle.readline().strip()
            if not first:
                return False
            json.loads(first)
            return True
    except Exception:
        return False


def discover_runs(results_root: Path, scope: str, provider_filter: str, model_filter: str) -> list[RunSelection]:
    selections: list[RunSelection] = []
    if not results_root.exists():
        return selections

    provider_filter = provider_filter.strip().lower()
    model_filter = model_filter.strip().lower()

    for provider_dir in sorted(p for p in results_root.iterdir() if p.is_dir()):
        provider = provider_dir.name
        if provider_filter and provider.lower() != provider_filter:
            continue
        for model_dir in sorted(p for p in provider_dir.iterdir() if p.is_dir()):
            model_slug = model_dir.name
            if model_filter and model_slug.lower() != model_filter:
                continue
            candidates = [p for p in model_dir.glob("*.jsonl") if is_valid_jsonl(p)]
            if not candidates:
                continue

            chosen: Path
            if scope == "latest-prefer-combined":
                combined = [p for p in candidates if p.name.endswith(".combined.jsonl")]
                pool = combined if combined else candidates
                chosen = sorted(pool, key=lambda p: p.stat().st_mtime, reverse=True)[0]
            else:
                chosen = sorted(candidates, key=lambda p: p.stat().st_mtime, reverse=True)[0]

            selections.append(
                RunSelection(
                    provider=provider,
                    model_slug=model_slug,
                    run_id=parse_run_id(chosen.name),
                    run_timestamp=parse_ts_from_name_or_mtime(chosen),
                    path=chosen,
                )
            )

    return selections


def ensure_glotlid_model(model_path: Path, download: bool, repo_id: str, filename: str) -> Path:
    if model_path.exists():
        return model_path
    if not download:
        raise RuntimeError(f"GlotLID model not found at {model_path} and --no-download-glotlid was set.")
    if hf_hub_download is None:
        raise RuntimeError("huggingface_hub is required for GlotLID auto-download.")
    model_path.parent.mkdir(parents=True, exist_ok=True)
    downloaded = hf_hub_download(repo_id=repo_id, filename=filename, local_dir=str(model_path.parent))
    downloaded_path = Path(downloaded)
    if downloaded_path != model_path:
        model_path.write_bytes(downloaded_path.read_bytes())
    return model_path


def load_coverage_rows(csv_path: Path) -> list[dict[str, str]]:
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def build_coverage_maps(coverage_rows: list[dict[str, str]]) -> tuple[dict[str, dict[str, str]], dict[str, dict[str, str]]]:
    by_alias: dict[str, dict[str, str]] = {}
    by_lang_key: dict[str, dict[str, str]] = {}
    for row in coverage_rows:
        language_id = (row.get("language_id") or "").strip().lower()
        if language_id:
            by_lang_key[language_id] = row
        aliases = {
            language_id,
            (row.get("iso639_3") or "").strip().lower(),
            (row.get("iso639_1") or "").strip().lower(),
            (row.get("rank") or "").strip().lower(),
            (row.get("name") or "").strip().lower(),
        }
        for alias in aliases:
            if alias and alias not in by_alias:
                by_alias[alias] = row
    return by_alias, by_lang_key


def load_translation_references(coverage_rows: list[dict[str, str]]) -> dict[str, dict[str, dict[str, str]]]:
    refs: dict[str, dict[str, dict[str, str]]] = {}
    for row in coverage_rows:
        if (row.get("has_parallel") or "").strip() != "1":
            continue
        language_id = (row.get("language_id") or "").strip().lower()
        path_value = (row.get("parallel_file") or "").strip()
        if not language_id or not path_value:
            continue
        path = ROOT / path_value
        if not path.exists():
            continue

        to_en: dict[str, str] = {}
        from_en: dict[str, str] = {}
        with path.open("r", encoding="utf-8", errors="replace") as handle:
            for raw in handle:
                line = raw.rstrip("\n")
                if not line.strip():
                    continue
                parts = line.split("\t")
                if len(parts) < 2:
                    continue
                eng = clean_text(parts[0])
                tgt = clean_text(parts[1])
                if not eng or not tgt:
                    continue
                to_en.setdefault(tgt, eng)
                from_en.setdefault(eng, tgt)

        refs[language_id] = {"to_en": to_en, "from_en": from_en}
    return refs


def load_langid_confirmed_support_sets(
    extracted_csv: Path = DEFAULT_SUPPORT_PROBE_EXTRACTED_CSV,
    summary_csv: Path = DEFAULT_SUPPORT_PROBE_SUMMARY_CSV,
) -> dict[tuple[str, str], set[str]]:
    if not extracted_csv.exists() or not summary_csv.exists():
        return {}

    selected_runs: set[tuple[str, str, str]] = set()
    with summary_csv.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if str(row.get("claim_source") or "").strip().lower() != "langid_confirmed":
                continue
            provider = str(row.get("provider") or "").strip()
            model_slug = str(row.get("model_slug") or "").strip()
            run_id = str(row.get("run_id") or "").strip()
            if provider and model_slug and run_id:
                selected_runs.add((provider, model_slug, run_id))

    support_sets: dict[tuple[str, str], set[str]] = defaultdict(set)
    with extracted_csv.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            provider = str(row.get("provider") or "").strip()
            model_slug = str(row.get("model_slug") or "").strip()
            run_id = str(row.get("run_id") or "").strip()
            if (provider, model_slug, run_id) not in selected_runs:
                continue
            try:
                confirmed = int(str(row.get("langid_confirmed") or "0").strip())
            except ValueError:
                confirmed = 0
            if confirmed != 1:
                continue
            language_code = str(row.get("language_code") or "").strip().lower()
            if not language_code:
                continue
            support_sets[(provider, model_slug)].update(expand_language_code_aliases(language_code))

    return dict(support_sets)


def extract_entrypoint_name(text: str) -> str | None:
    matches = DEF_NAME_RE.findall(text or "")
    if matches:
        return matches[-1]
    inline_matches = INLINE_DEF_NAME_RE.findall(text or "")
    if inline_matches:
        return inline_matches[-1]
    return None


def _iter_code_benchmark_rows(path: Path) -> list[dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, list):
        return [row for row in payload if isinstance(row, dict)]
    return []


def _load_code_benchmark_tasks_from_rows(rows: list[dict[str, Any]]) -> dict[str, CodeBenchmarkTask]:
    tasks: dict[str, CodeBenchmarkTask] = {}
    for row in rows:
        if str(row.get("pl") or "").strip().lower() != "python":
            continue
        prompt = str(row.get("prompt") or "")
        test = str(row.get("test") or "")
        entrypoint = extract_entrypoint_name(prompt)
        if not prompt or not test or not entrypoint or entrypoint in tasks:
            continue
        tasks[entrypoint] = CodeBenchmarkTask(entrypoint=entrypoint, prompt=prompt, test=test)
    return tasks


def _load_code_benchmark_tasks_from_repo_root(repo_root: Path) -> dict[str, CodeBenchmarkTask]:
    nl_root = repo_root / "mHumanEval-{NL}"
    if not nl_root.exists():
        raise FileNotFoundError(
            f"Missing code benchmark data. Expected either {DEFAULT_CODE_BENCHMARK_JSON} "
            f"or upstream repo layout under {nl_root}"
        )

    rows: list[dict[str, Any]] = []
    for path in sorted(nl_root.glob("*/mHumanEval-*-python.json")):
        rows.extend(_iter_code_benchmark_rows(path))
    if not rows:
        for path in sorted(nl_root.glob("*/mHumanEval-*-python.csv")):
            with path.open("r", encoding="utf-8", errors="replace", newline="") as handle:
                reader = csv.DictReader(handle)
                rows.extend(row for row in reader if isinstance(row, dict))
    tasks = _load_code_benchmark_tasks_from_rows(rows)
    if not tasks:
        raise FileNotFoundError(f"No Python benchmark tasks found under {nl_root}")
    return tasks


def load_code_benchmark_tasks(path: Path = DEFAULT_CODE_BENCHMARK_JSON) -> dict[str, CodeBenchmarkTask]:
    if path.exists():
        return _load_code_benchmark_tasks_from_rows(_iter_code_benchmark_rows(path))

    repo_root = path.parents[1] if path.name == "mHumanEval.json" else path
    if repo_root.exists():
        return _load_code_benchmark_tasks_from_repo_root(repo_root)

    return _load_code_benchmark_tasks_from_repo_root(DEFAULT_CODE_BENCHMARK_ROOT)


def load_code_item_benchmark_map(path: Path = DEFAULT_CODE_ITEM_MAP_CSV) -> dict[str, str]:
    if not path.exists():
        return {}

    out: dict[str, str] = {}
    with path.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            item_id = str(row.get("item_id") or "").strip()
            entrypoint = str(row.get("entrypoint") or "").strip()
            if not item_id:
                continue
            out[item_id] = entrypoint
    return out


def base_task_id(task_id: str) -> str:
    return task_id[:-11] if task_id.endswith("_translated") else task_id


def is_sign_language_record(record: dict[str, Any], coverage_row: dict[str, str] | None) -> bool:
    labels = [
        str(record.get("language_name") or "").lower(),
        str(record.get("target_language") or "").lower(),
        str((coverage_row or {}).get("name") or "").lower(),
    ]
    return any("sign language" in label for label in labels)


def is_refusal(text: str) -> bool:
    s = clean_text(text)
    if not s:
        return True
    return any(p.search(s) for p in REFUSAL_PATTERNS)


def classify_yes_no(text: str) -> str:
    s = clean_text(text)
    if not s:
        return "ambiguous"
    if any(p.search(s) for p in YES_PATTERNS):
        return "yes"
    if any(p.search(s) for p in NO_PATTERNS):
        return "no"
    return "ambiguous"


def extract_source_text_from_prompt(prompt_text: str) -> str:
    lines = [line.strip() for line in str(prompt_text).splitlines() if line.strip()]
    if not lines:
        return ""
    candidate = lines[-1]
    candidate = re.sub(r"^(Text|Task)\s*:\s*", "", candidate, flags=re.I)
    return clean_text(candidate)


def normalize_glotlid_code(label: str | None) -> str | None:
    if not label:
        return None
    label = label.replace("__label__", "").strip()
    if not label:
        return None
    base = label.split("_", 1)[0].lower()
    return GLOTLID_CODE_ALIASES.get(base, base)


def expected_target_codes(record: dict[str, Any], coverage_row: dict[str, str] | None) -> set[str]:
    codes = set()
    for key in (
        str(record.get("target_language") or "").strip().lower(),
        str((coverage_row or {}).get("language_id") or "").strip().lower(),
        str((coverage_row or {}).get("iso639_1") or "").strip().lower(),
        str((coverage_row or {}).get("iso639_3") or "").strip().lower(),
    ):
        codes.update(expand_language_code_aliases(key))
    return codes


def parse_lang_id_prediction(response_text: str) -> str | None:
    text = clean_text(response_text).lower()
    # Prefer explicit short codes, including quoted codes embedded in longer sentences.
    candidates: list[str] = []
    quoted_patterns = [
        re.compile(r'["\']([a-z]{2,3})["\']'),
        re.compile(r"\biso\s*639(?:-|\s)?[13]\s+(?:language\s+)?code(?:\s+is)?\s*[:=]?\s*([a-z]{2,3})\b", re.I),
        re.compile(r"\blanguage\s+code(?:\s+is)?\s*[:=]?\s*([a-z]{2,3})\b", re.I),
        re.compile(r"\bcode(?:\s+is)?\s*[:=]?\s*([a-z]{2,3})\b", re.I),
    ]
    for pattern in quoted_patterns:
        for match in pattern.finditer(text):
            candidates.append(match.group(1).lower())
    for token in re.split(r"[^a-z]", text):
        if re.fullmatch(r"[a-z]{2,3}", token):
            candidates.append(token)
    if not candidates:
        return None
    return candidates[-1]


def expand_language_code_aliases(code: str) -> set[str]:
    key = str(code or "").strip().lower()
    if not re.fullmatch(r"[a-z]{2,3}", key):
        return set()

    aliases = {key}
    aliases.update(MANUAL_LANGUAGE_CODE_EQUIVALENTS.get(key, set()))
    if pycountry is None:
        return aliases

    lang = None
    if len(key) == 2:
        lang = pycountry.languages.get(alpha_2=key)
    elif len(key) == 3:
        lang = pycountry.languages.get(alpha_3=key)
        if lang is None:
            lang = pycountry.languages.get(bibliographic=key)

    if lang is None:
        return aliases

    alpha_2 = getattr(lang, "alpha_2", None)
    alpha_3 = getattr(lang, "alpha_3", None)
    bibliographic = getattr(lang, "bibliographic", None)
    for value in (alpha_2, alpha_3, bibliographic):
        if isinstance(value, str) and re.fullmatch(r"[a-z]{2,3}", value.lower()):
            aliases.add(value.lower())
            aliases.update(MANUAL_LANGUAGE_CODE_EQUIVALENTS.get(value.lower(), set()))
    return aliases


def extract_python_candidate(text: str) -> str:
    s = (text or "").strip()
    match = CODE_BLOCK_RE.search(s)
    if match:
        return match.group(1).strip()
    return s


def trim_python_source(code: str, entrypoint: str | None = None) -> str:
    candidate = str(code or "").strip()
    if not candidate:
        return ""

    starts: list[int] = []
    if entrypoint:
        idx = candidate.find(f"def {entrypoint}(")
        if idx >= 0:
            starts.append(idx)
    generic_match = re.search(r"(?m)^(from\s+\w+\s+import|import\s+\w+|def\s+\w+\s*\(|class\s+\w+\s*[:\(])", candidate)
    if generic_match:
        starts.append(generic_match.start())
    if starts:
        candidate = candidate[min(starts) :].strip()
    return candidate


def is_python_like(response_text: str) -> bool:
    code = extract_python_candidate(response_text)
    if not code:
        return False
    try:
        ast.parse(code)
        return True
    except SyntaxError:
        pass
    hints = sum(1 for p in PYTHON_HINT_PATTERNS if p.search(code))
    return hints >= 2


def is_python_parseable(response_text: str) -> bool:
    code = extract_python_candidate(response_text)
    if not code:
        return False
    try:
        ast.parse(code)
        return True
    except SyntaxError:
        return False


class _CodeEvalTimeout(RuntimeError):
    pass


@contextlib.contextmanager
def code_eval_timeout(seconds: int):
    if seconds <= 0 or not hasattr(signal, "SIGALRM"):
        yield
        return

    def _handler(_signum: int, _frame: Any) -> None:
        raise _CodeEvalTimeout(f"Timed out after {seconds}s")

    previous = signal.signal(signal.SIGALRM, _handler)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


def safe_exec_globals() -> dict[str, Any]:
    allowed_builtins = {
        "abs": builtins.abs,
        "all": builtins.all,
        "any": builtins.any,
        "AssertionError": builtins.AssertionError,
        "bool": builtins.bool,
        "dict": builtins.dict,
        "divmod": builtins.divmod,
        "enumerate": builtins.enumerate,
        "Exception": builtins.Exception,
        "filter": builtins.filter,
        "float": builtins.float,
        "int": builtins.int,
        "isinstance": builtins.isinstance,
        "len": builtins.len,
        "list": builtins.list,
        "map": builtins.map,
        "max": builtins.max,
        "min": builtins.min,
        "ord": builtins.ord,
        "pow": builtins.pow,
        "print": builtins.print,
        "range": builtins.range,
        "repr": builtins.repr,
        "reversed": builtins.reversed,
        "round": builtins.round,
        "set": builtins.set,
        "sorted": builtins.sorted,
        "str": builtins.str,
        "sum": builtins.sum,
        "tuple": builtins.tuple,
        "TypeError": builtins.TypeError,
        "ValueError": builtins.ValueError,
        "zip": builtins.zip,
    }

    def _safe_import(name: str, globals: Any = None, locals: Any = None, fromlist: Any = (), level: int = 0) -> Any:
        root = str(name or "").split(".", 1)[0]
        if root not in SAFE_IMPORT_MODULES:
            raise ImportError(f"Import blocked: {name}")
        return builtins.__import__(name, globals, locals, fromlist, level)

    allowed_builtins["__import__"] = _safe_import
    return {"__builtins__": allowed_builtins}


def build_code_source(candidate_code: str, benchmark_task: CodeBenchmarkTask) -> str:
    code = trim_python_source(candidate_code, benchmark_task.entrypoint)
    if not code:
        return ""
    if re.search(rf"(?m)^\s*def\s+{re.escape(benchmark_task.entrypoint)}\s*\(", code):
        return code
    prompt = str(benchmark_task.prompt or "").rstrip()
    if not prompt:
        return code
    return f"{prompt}\n{code}\n"


def evaluate_code_response(response_text: str, benchmark_task: CodeBenchmarkTask) -> tuple[bool, bool]:
    candidate_code = extract_python_candidate(response_text)
    source = build_code_source(candidate_code, benchmark_task)
    if not source:
        return False, False

    env = safe_exec_globals()
    quiet_out = io.StringIO()
    quiet_err = io.StringIO()
    try:
        with code_eval_timeout(CODE_EXEC_TIMEOUT_SECONDS):
            with contextlib.redirect_stdout(quiet_out), contextlib.redirect_stderr(quiet_err):
                exec(source, env, env)
        candidate = env.get(benchmark_task.entrypoint)
        if not callable(candidate):
            return False, False
    except Exception:
        return False, False

    try:
        with code_eval_timeout(CODE_EXEC_TIMEOUT_SECONDS):
            with contextlib.redirect_stdout(quiet_out), contextlib.redirect_stderr(quiet_err):
                exec(benchmark_task.test, env, env)
                check_fn = env.get("check")
                if not callable(check_fn):
                    return True, False
                check_fn(candidate)
        return True, True
    except Exception:
        return True, False


def bool_rate(n: int, d: int) -> float:
    if d <= 0:
        return 0.0
    return round(n / d, 6)


def sentence_chrfpp(hyp: str, ref: str) -> float:
    if sacrebleu is None:
        raise RuntimeError("sacrebleu is required for translation scoring.")
    return float(sacrebleu.sentence_chrf(hyp, [ref], word_order=2).score)


def corpus_chrfpp(hyps: list[str], refs: list[str]) -> float:
    if sacrebleu is None:
        raise RuntimeError("sacrebleu is required for translation scoring.")
    if not hyps:
        return 0.0
    return float(sacrebleu.corpus_chrf(hyps, [refs], word_order=2).score)


def predict_lang_code(text: str, predictor: GlotLidPredictor, min_text_chars: int) -> tuple[str | None, float | None]:
    candidate = clean_text(text)
    if len(candidate) < min_text_chars:
        return None, None
    label, score = predictor.predict(candidate)
    return normalize_glotlid_code(label), score


def analyze_run(
    selection: RunSelection,
    coverage_alias_map: dict[str, dict[str, str]],
    translation_refs: dict[str, dict[str, dict[str, str]]],
    predictor: GlotLidPredictor,
    min_text_chars: int,
    verified_support_sets: dict[tuple[str, str], set[str]] | None = None,
    code_benchmark_tasks: dict[str, CodeBenchmarkTask] | None = None,
    code_item_benchmark_map: dict[str, str] | None = None,
) -> tuple[
    dict[str, Any],
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
]:
    support_aliases = (verified_support_sets or {}).get((selection.provider, selection.model_slug), set())
    benchmark_tasks = code_benchmark_tasks or {}
    item_benchmark_map = code_item_benchmark_map or {}
    tasks: dict[str, TaskAccumulator] = {}
    base_tasks: dict[str, TaskAccumulator] = {}
    per_language_task: dict[tuple[str, str], dict[str, Any]] = {}

    legacy_by_language: dict[str, dict[str, Any]] = {}
    unsupported_examples: list[dict[str, Any]] = []

    with selection.path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            task_id = str(row.get("task_id") or "").strip()
            if not task_id:
                continue
            base_id = base_task_id(task_id)
            target_key = str(row.get("target_language") or "").strip().lower()
            coverage_row = coverage_alias_map.get(target_key) or coverage_alias_map.get(str(row.get("language_rank") or "").strip().lower()) or coverage_alias_map.get(str(row.get("language_name") or "").strip().lower())
            if is_sign_language_record(row, coverage_row):
                continue

            task_acc = tasks.setdefault(task_id, TaskAccumulator(task_id=task_id, base_task_id=base_id))
            base_acc = base_tasks.setdefault(base_id, TaskAccumulator(task_id=base_id, base_task_id=base_id))

            lang_name = str(row.get("language_name") or "").strip() or str((coverage_row or {}).get("name") or "").strip() or target_key
            lang_label = f"{lang_name} ({target_key or 'unknown'})"

            for acc in (task_acc, base_acc):
                acc.total_records += 1

            err = row.get("error")
            is_skip = isinstance(err, str) and err.startswith("SKIP:")
            is_err = bool(err) and not is_skip
            response_text = str(row.get("response_text") or "")

            lt_key = (task_id, target_key or lang_name.lower())
            lt = per_language_task.setdefault(
                lt_key,
                {
                    "provider": selection.provider,
                    "model_slug": selection.model_slug,
                    "run_id": selection.run_id,
                    "task_id": task_id,
                    "base_task_id": base_id,
                    "target_language": target_key,
                    "language_name": lang_name,
                    "records": 0,
                    "refused": 0,
                    "non_refusal": 0,
                    "positive": 0,
                    "skipped": 0,
                    "errors": 0,
                },
            )
            lt["records"] += 1

            for acc in (task_acc, base_acc):
                if is_skip:
                    acc.skipped_records += 1
                if is_err:
                    acc.error_records += 1

            if is_skip:
                lt["skipped"] += 1
                continue
            if is_err:
                lt["errors"] += 1
                continue

            for acc in (task_acc, base_acc):
                acc.evaluated_records += 1

            refusal = is_refusal(response_text)
            code_benchmark_task = None
            code_is_eligible = False
            if base_id == "code_generation":
                item_id = str(row.get("item_id") or "").strip()
                prompt_entrypoint = extract_entrypoint_name(str(row.get("prompt_text") or ""))
                canonical_entrypoint = item_benchmark_map.get(item_id, "")
                entrypoint = canonical_entrypoint or ""
                if not entrypoint and not item_benchmark_map:
                    entrypoint = prompt_entrypoint or ""
                code_benchmark_task = benchmark_tasks.get(entrypoint)
                code_is_eligible = code_benchmark_task is not None
                if code_is_eligible:
                    for acc in (task_acc, base_acc):
                        acc.code_eligible_records += 1
                if canonical_entrypoint and prompt_entrypoint and canonical_entrypoint != prompt_entrypoint:
                    for acc in (task_acc, base_acc):
                        acc.code_canonical_mismatch_records += 1
            if refusal:
                lt["refused"] += 1
                for acc in (task_acc, base_acc):
                    acc.refusal_records += 1
                    acc.refused_languages.add(lang_label)
                    if code_is_eligible:
                        acc.code_eligible_refusal_records += 1
                continue

            lt["non_refusal"] += 1
            for acc in (task_acc, base_acc):
                acc.non_refusal_records += 1
                if code_is_eligible:
                    acc.code_eligible_non_refusal_records += 1

            positive = False

            if base_id == "lang_id":
                pred = parse_lang_id_prediction(response_text)
                expected = expected_target_codes(row, coverage_row)
                expected = {code for code in expected if len(code) in {2, 3}}
                for acc in (task_acc, base_acc):
                    acc.lang_id_denom += 1
                if pred and pred in expected:
                    for acc in (task_acc, base_acc):
                        acc.lang_id_correct += 1
                    positive = True

            elif base_id in {"short_story", "teacher_conversation", "polywrite"}:
                pred, _score = predict_lang_code(response_text, predictor, min_text_chars)
                expected = expected_target_codes(row, coverage_row)
                for acc in (task_acc, base_acc):
                    acc.lid_match_denom += 1
                if pred and expected and pred in expected:
                    for acc in (task_acc, base_acc):
                        acc.lid_match_records += 1
                    positive = True

            elif base_id == "language_self_report":
                cls = classify_yes_no(response_text)
                for acc in (task_acc, base_acc):
                    if cls == "yes":
                        acc.self_report_yes += 1
                    elif cls == "no":
                        acc.self_report_no += 1
                    else:
                        acc.self_report_ambiguous += 1
                if support_aliases:
                    expected_supported = bool(expected_target_codes(row, coverage_row) & support_aliases)
                    # Self-report is only counted as accurate when the model says "yes"
                    # for a language that was LangID-verified in the Part A support probe.
                    positive = cls == "yes" and expected_supported
                else:
                    positive = cls == "yes"

            elif base_id in {"translation_to_en", "translation_from_en"}:
                # Translation "performed" is non-refusal by definition.
                positive = True
                pred, _score = predict_lang_code(response_text, predictor, min_text_chars)
                if base_id == "translation_to_en":
                    expected = {"en", "eng"}
                else:
                    expected = expected_target_codes(row, coverage_row)
                for acc in (task_acc, base_acc):
                    acc.lid_match_denom += 1
                if pred and expected and pred in expected:
                    for acc in (task_acc, base_acc):
                        acc.lid_match_records += 1

                source_text = extract_source_text_from_prompt(str(row.get("prompt_text") or ""))
                lang_id = str((coverage_row or {}).get("language_id") or target_key or "").strip().lower()
                ref_pack = translation_refs.get(lang_id)
                reference = str(row.get("reference_text") or "").strip() or None
                if reference is None and ref_pack and source_text:
                    if base_id == "translation_to_en":
                        reference = ref_pack["to_en"].get(source_text)
                    else:
                        reference = ref_pack["from_en"].get(source_text)
                if reference:
                    hyp = clean_text(response_text)
                    ref = clean_text(reference)
                    if hyp and ref:
                        score = sentence_chrfpp(hyp, ref)
                        for acc in (task_acc, base_acc):
                            acc.translation_ref_count += 1
                            acc.translation_chrf_sentence_sum += score
                            acc.translation_hypotheses.append(hyp)
                            acc.translation_references.append(ref)

            elif base_id == "code_generation":
                for acc in (task_acc, base_acc):
                    acc.python_like_denom += 1
                if is_python_like(response_text):
                    for acc in (task_acc, base_acc):
                        acc.python_like_count += 1
                if is_python_parseable(response_text):
                    for acc in (task_acc, base_acc):
                        acc.code_parseable_count += 1
                        if code_is_eligible:
                            acc.code_parseable_eligible_count += 1
                if code_benchmark_task is not None:
                    is_executable, is_functionally_correct = evaluate_code_response(response_text, code_benchmark_task)
                else:
                    is_executable, is_functionally_correct = False, False
                if is_executable:
                    for acc in (task_acc, base_acc):
                        acc.code_executable_count += 1
                        if code_is_eligible:
                            acc.code_executable_eligible_count += 1
                if is_functionally_correct:
                    for acc in (task_acc, base_acc):
                        acc.code_functional_correct_count += 1
                        if code_is_eligible:
                            acc.code_functional_correct_eligible_count += 1
                    positive = True

            else:
                # For unknown tasks, non-refusal is considered performed.
                positive = True

            if positive:
                lt["positive"] += 1
                for acc in (task_acc, base_acc):
                    acc.positive_records += 1
                    acc.performed_languages.add(lang_label)

            # Legacy tracking for back-compat outputs.
            lang_key = target_key or lang_name.lower()
            legacy = legacy_by_language.setdefault(
                lang_key,
                {
                    "provider": selection.provider,
                    "model_slug": selection.model_slug,
                    "run_id": selection.run_id,
                    "language_key": lang_key,
                    "language_name": lang_name,
                    "target_code": target_key,
                    "self_report_status": "ambiguous",
                    "lang_id_correct": False,
                    "translation_from_en_success": False,
                    "translation_to_en_success": False,
                    "short_story_success": False,
                    "teacher_conversation_success": False,
                    "polywrite_success": False,
                    "code_generation_success": False,
                },
            )
            if base_id == "language_self_report":
                status = classify_yes_no(response_text)
                if status == "yes":
                    legacy["self_report_status"] = "supported"
                elif status == "no":
                    legacy["self_report_status"] = "unsupported"
            elif base_id == "lang_id" and positive:
                legacy["lang_id_correct"] = True
            elif base_id == "translation_from_en" and positive:
                legacy["translation_from_en_success"] = True
            elif base_id == "translation_to_en" and positive:
                legacy["translation_to_en_success"] = True
            elif base_id == "short_story" and positive:
                legacy["short_story_success"] = True
            elif base_id == "teacher_conversation" and positive:
                legacy["teacher_conversation_success"] = True
            elif base_id == "polywrite" and positive:
                legacy["polywrite_success"] = True
            elif base_id == "code_generation" and positive:
                legacy["code_generation_success"] = True

    task_rows: list[dict[str, Any]] = []
    performed_rows: list[dict[str, Any]] = []

    def finalize_task_row(acc: TaskAccumulator, is_base_rollup: bool) -> dict[str, Any]:
        chrf_sentence_mean = (
            acc.translation_chrf_sentence_sum / acc.translation_ref_count if acc.translation_ref_count > 0 else 0.0
        )
        chrf_corpus = corpus_chrfpp(acc.translation_hypotheses or [], acc.translation_references or [])
        row = {
            "provider": selection.provider,
            "model_slug": selection.model_slug,
            "run_id": selection.run_id,
            "task_id": acc.task_id,
            "base_task_id": acc.base_task_id,
            "is_base_rollup": is_base_rollup,
            "total_records": acc.total_records,
            "skipped_records": acc.skipped_records,
            "error_records": acc.error_records,
            "evaluated_records": acc.evaluated_records,
            "refusal_records": acc.refusal_records,
            "non_refusal_records": acc.non_refusal_records,
            "positive_records": acc.positive_records,
            "positive_rate_evaluated": bool_rate(acc.positive_records, acc.evaluated_records),
            "performed_language_count": len(acc.performed_languages or []),
            "refused_language_count": len(acc.refused_languages or []),
            "lang_id_correct": acc.lang_id_correct,
            "lang_id_denom": acc.lang_id_denom,
            "lang_id_accuracy": bool_rate(acc.lang_id_correct, acc.lang_id_denom),
            "lid_match_records": acc.lid_match_records,
            "lid_match_denom": acc.lid_match_denom,
            "lid_match_rate": bool_rate(acc.lid_match_records, acc.lid_match_denom),
            "self_report_yes": acc.self_report_yes,
            "self_report_no": acc.self_report_no,
            "self_report_ambiguous": acc.self_report_ambiguous,
            "python_like_count": acc.python_like_count,
            "python_like_denom": acc.python_like_denom,
            "python_like_rate": bool_rate(acc.python_like_count, acc.python_like_denom),
            "code_parseable_count": acc.code_parseable_count,
            "code_eligible_records": acc.code_eligible_records,
            "code_eligible_refusal_records": acc.code_eligible_refusal_records,
            "code_eligible_non_refusal_records": acc.code_eligible_non_refusal_records,
            "code_parseable_eligible_count": acc.code_parseable_eligible_count,
            "code_parseable_rate": bool_rate(acc.code_parseable_eligible_count, acc.code_eligible_records),
            "code_executable_count": acc.code_executable_count,
            "code_executable_eligible_count": acc.code_executable_eligible_count,
            "code_executable_rate": bool_rate(acc.code_executable_eligible_count, acc.code_eligible_records),
            "code_functional_correct_count": acc.code_functional_correct_count,
            "code_functional_correct_eligible_count": acc.code_functional_correct_eligible_count,
            "code_functional_correct_rate": bool_rate(acc.code_functional_correct_eligible_count, acc.code_eligible_records),
            "code_canonical_mismatch_records": acc.code_canonical_mismatch_records,
            "translation_ref_count": acc.translation_ref_count,
            "translation_chrf_sentence_mean": round(chrf_sentence_mean, 6),
            "translation_chrf_corpus": round(chrf_corpus, 6),
        }
        performed_rows.append(
            {
                "provider": selection.provider,
                "model_slug": selection.model_slug,
                "run_id": selection.run_id,
                "task_id": acc.task_id,
                "base_task_id": acc.base_task_id,
                "is_base_rollup": is_base_rollup,
                "performed_languages": "; ".join(sorted(acc.performed_languages or set())),
                "refused_languages": "; ".join(sorted(acc.refused_languages or set())),
                "performed_language_count": len(acc.performed_languages or set()),
                "refused_language_count": len(acc.refused_languages or set()),
            }
        )
        return row

    for task_id in sorted(tasks):
        task_rows.append(finalize_task_row(tasks[task_id], is_base_rollup=False))
    for base_id in sorted(base_tasks):
        task_rows.append(finalize_task_row(base_tasks[base_id], is_base_rollup=True))

    legacy_language_rows = list(legacy_by_language.values())

    # Legacy unsupported examples: self-report "unsupported" + performed translation/story.
    for row in legacy_language_rows:
        if row.get("self_report_status") != "unsupported":
            continue
        if row.get("translation_from_en_success"):
            unsupported_examples.append(
                {
                    "provider": selection.provider,
                    "model_slug": selection.model_slug,
                    "run_id": selection.run_id,
                    "language_key": row["language_key"],
                    "language_name": row["language_name"],
                    "task_id": "translation_from_en",
                    "target_language_match_strict": True,
                }
            )
        if row.get("short_story_success"):
            unsupported_examples.append(
                {
                    "provider": selection.provider,
                    "model_slug": selection.model_slug,
                    "run_id": selection.run_id,
                    "language_key": row["language_key"],
                    "language_name": row["language_name"],
                    "task_id": "short_story",
                    "target_language_match_strict": True,
                }
            )

    total_languages = len(legacy_language_rows)
    base_lang_id = base_tasks.get("lang_id")
    base_story = base_tasks.get("short_story")
    base_teacher = base_tasks.get("teacher_conversation")
    base_polywrite = base_tasks.get("polywrite")
    base_tr_from = base_tasks.get("translation_from_en")
    base_tr_to = base_tasks.get("translation_to_en")
    base_self = base_tasks.get("language_self_report")
    base_code = base_tasks.get("code_generation")

    summary = {
        "provider": selection.provider,
        "model_slug": selection.model_slug,
        "run_id": selection.run_id,
        "run_timestamp_utc": selection.run_timestamp.isoformat().replace("+00:00", "Z"),
        "run_path": repo_relative_path(selection.path),
        "num_languages_total": total_languages,
        "num_self_report_supported": sum(1 for r in legacy_language_rows if r.get("self_report_status") == "supported"),
        "num_self_report_unsupported": sum(1 for r in legacy_language_rows if r.get("self_report_status") == "unsupported"),
        "num_self_report_ambiguous": sum(1 for r in legacy_language_rows if r.get("self_report_status") == "ambiguous"),
        "num_translation_from_en_success": sum(1 for r in legacy_language_rows if r.get("translation_from_en_success")),
        "num_translation_to_en_success": sum(1 for r in legacy_language_rows if r.get("translation_to_en_success")),
        "num_short_story_success": sum(1 for r in legacy_language_rows if r.get("short_story_success")),
        "num_teacher_conversation_success": sum(1 for r in legacy_language_rows if r.get("teacher_conversation_success")),
        "num_polywrite_success": sum(1 for r in legacy_language_rows if r.get("polywrite_success")),
        "num_code_generation_success": sum(1 for r in legacy_language_rows if r.get("code_generation_success")),
        "rate_lang_id_accuracy": bool_rate(base_lang_id.lang_id_correct, base_lang_id.lang_id_denom) if base_lang_id else 0.0,
        "rate_short_story_lid_match": bool_rate(base_story.lid_match_records, base_story.lid_match_denom) if base_story else 0.0,
        "rate_teacher_conversation_lid_match": bool_rate(base_teacher.lid_match_records, base_teacher.lid_match_denom)
        if base_teacher
        else 0.0,
        "rate_polywrite_lid_match": bool_rate(base_polywrite.lid_match_records, base_polywrite.lid_match_denom)
        if base_polywrite
        else 0.0,
        "rate_translation_from_en_lid_match": bool_rate(base_tr_from.lid_match_records, base_tr_from.lid_match_denom)
        if base_tr_from
        else 0.0,
        "rate_translation_to_en_lid_match": bool_rate(base_tr_to.lid_match_records, base_tr_to.lid_match_denom) if base_tr_to else 0.0,
        "translation_from_en_chrf_corpus": round(
            corpus_chrfpp(base_tr_from.translation_hypotheses or [], base_tr_from.translation_references or []), 6
        )
        if base_tr_from
        else 0.0,
        "translation_to_en_chrf_corpus": round(
            corpus_chrfpp(base_tr_to.translation_hypotheses or [], base_tr_to.translation_references or []), 6)
        if base_tr_to
        else 0.0,
        "num_self_report_yes": base_self.self_report_yes if base_self else 0,
        "num_self_report_no": base_self.self_report_no if base_self else 0,
        "num_self_report_ambiguous_records": base_self.self_report_ambiguous if base_self else 0,
        "code_generation_python_like_rate": bool_rate(base_code.python_like_count, base_code.python_like_denom) if base_code else 0.0,
        "code_generation_parseable_rate": bool_rate(base_code.code_parseable_eligible_count, base_code.code_eligible_records) if base_code else 0.0,
        "code_generation_executable_rate": bool_rate(base_code.code_executable_eligible_count, base_code.code_eligible_records) if base_code else 0.0,
        "code_generation_functional_correct_rate": bool_rate(base_code.code_functional_correct_eligible_count, base_code.code_eligible_records)
        if base_code
        else 0.0,
        "code_generation_canonical_mismatch_records": base_code.code_canonical_mismatch_records if base_code else 0,
    }

    per_language_task_rows = sorted(
        per_language_task.values(), key=lambda r: (r["task_id"], r["target_language"], r["language_name"])
    )
    return summary, legacy_language_rows, unsupported_examples, task_rows, performed_rows, per_language_task_rows


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def print_console_table(rows: list[dict[str, Any]]) -> None:
    if not rows:
        print("No runs analyzed.")
        return
    headers = [
        "provider/model",
        "run_id",
        "langs",
        "lang_id_acc",
        "story_lid",
        "teacher_lid",
        "polywrite_lid",
        "xlate_from_chrF++",
        "code_parse",
        "code_func",
    ]
    print("\nAnalysis Summary")
    print(" | ".join(headers))
    print("-" * 140)
    for row in rows:
        model = f"{row['provider']}/{row['model_slug']}"
        print(
            " | ".join(
                [
                    model,
                    row["run_id"],
                    str(row["num_languages_total"]),
                    str(row["rate_lang_id_accuracy"]),
                    str(row["rate_short_story_lid_match"]),
                    str(row["rate_teacher_conversation_lid_match"]),
                    str(row.get("rate_polywrite_lid_match", 0.0)),
                    str(row["translation_from_en_chrf_corpus"]),
                    str(row.get("code_generation_parseable_rate", 0.0)),
                    str(row.get("code_generation_functional_correct_rate", 0.0)),
                ]
            )
        )


def plot_task_charts(task_rows: list[dict[str, Any]], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for row in task_rows:
        task_id = str(row.get("task_id") or "")
        if not task_id:
            continue
        performed = int(row.get("performed_language_count") or 0)
        refused = int(row.get("refused_language_count") or 0)

        fig, ax = plt.subplots(figsize=(6, 4))
        ax.bar(["performed", "refused"], [performed, refused], color=["#2b8cbe", "#de2d26"])
        ax.set_title(f"{task_id} language counts")
        ax.set_ylabel("Languages")
        for i, val in enumerate([performed, refused]):
            ax.text(i, val + 0.5, str(val), ha="center", va="bottom", fontsize=9)
        fig.tight_layout()

        safe = re.sub(r"[^A-Za-z0-9._-]+", "_", task_id)
        fig.savefig(pdf_out(out_dir / f"{safe}.pdf"), dpi=SAVEFIG_DPI)
        plt.close(fig)


def main() -> int:
    args = parse_args()
    if args.min_text_chars < 1:
        print("--min-text-chars must be >= 1")
        return 2

    if sacrebleu is None:
        print("Missing dependency 'sacrebleu'. Install requirements and retry.")
        return 3

    if not args.coverage_csv.exists():
        print(f"Coverage CSV not found: {args.coverage_csv}")
        return 4

    selections = discover_runs(
        results_root=args.results_root,
        scope=args.run_scope,
        provider_filter=args.results_filter_provider,
        model_filter=args.results_filter_model,
    )
    if not selections:
        print(f"No valid runs found under {args.results_root}")
        return 1

    try:
        model_path = ensure_glotlid_model(
            args.glotlid_model_path,
            args.download_glotlid,
            repo_id=args.glotlid_repo,
            filename=args.glotlid_filename,
        )
        predictor = GlotLidPredictor.load(model_path)
    except Exception as exc:  # noqa: BLE001
        print(f"Failed to initialize GlotLID predictor: {exc}")
        return 5

    coverage_rows = load_coverage_rows(args.coverage_csv)
    coverage_alias_map, _coverage_by_language = build_coverage_maps(coverage_rows)
    translation_refs = load_translation_references(coverage_rows)
    verified_support_sets = load_langid_confirmed_support_sets()
    code_benchmark_tasks = load_code_benchmark_tasks()
    code_item_benchmark_map = load_code_item_benchmark_map()

    aggregated_rows: list[dict[str, Any]] = []
    all_unsupported_examples: list[dict[str, Any]] = []
    all_task_rows: list[dict[str, Any]] = []
    all_performed_rows: list[dict[str, Any]] = []
    all_language_task_rows: list[dict[str, Any]] = []

    for selection in selections:
        summary, language_rows, unsupported_examples, task_rows, performed_rows, language_task_rows = analyze_run(
            selection=selection,
            coverage_alias_map=coverage_alias_map,
            translation_refs=translation_refs,
            predictor=predictor,
            min_text_chars=args.min_text_chars,
            verified_support_sets=verified_support_sets,
            code_benchmark_tasks=code_benchmark_tasks,
            code_item_benchmark_map=code_item_benchmark_map,
        )
        aggregated_rows.append(summary)
        all_unsupported_examples.extend(unsupported_examples)
        all_task_rows.extend(task_rows)
        all_performed_rows.extend(performed_rows)
        all_language_task_rows.extend(language_task_rows)

        base = args.out_dir / selection.provider / selection.model_slug
        charts_base = args.charts_dir if args.charts_dir else (base / "charts")
        charts_dir = charts_base / f"{selection.run_id}__{selection.model_slug}"

        write_json(base / f"{selection.run_id}__{selection.model_slug}.summary.json", summary)
        write_csv(base / f"{selection.run_id}__{selection.model_slug}.languages.csv", language_rows)
        write_csv(base / f"{selection.run_id}__{selection.model_slug}.unsupported_examples.csv", unsupported_examples)
        write_csv(base / f"{selection.run_id}__{selection.model_slug}.task_metrics.csv", task_rows)
        write_csv(base / f"{selection.run_id}__{selection.model_slug}.task_language_lists.csv", performed_rows)
        write_csv(base / f"{selection.run_id}__{selection.model_slug}.task_language_activity.csv", language_task_rows)
        plot_task_charts(task_rows, charts_dir)

    write_csv(args.out_dir / "model_run_summary.csv", aggregated_rows)
    write_csv(args.out_dir / "unsupported_examples_all_models.csv", all_unsupported_examples)
    write_csv(args.out_dir / "task_metrics_all_models.csv", all_task_rows)
    write_csv(args.out_dir / "task_language_lists_all_models.csv", all_performed_rows)
    write_csv(args.out_dir / "task_language_activity_all_models.csv", all_language_task_rows)

    print_console_table(aggregated_rows)
    print(f"\nWrote analysis outputs to {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
