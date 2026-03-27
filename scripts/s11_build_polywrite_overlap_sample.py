#!/usr/bin/env python3
"""Build a balanced PolyWrite overlap sample under the translated-inventory language set."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

try:
    from scripts.s01_template_catalog import load_templates_document, split_template_groups
except ImportError:  # pragma: no cover
    from s01_template_catalog import load_templates_document, split_template_groups  # type: ignore


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_POLYWRITE_ROOT = Path("/scratch") / (Path.home().name or "") / ".cache" / "polywrite_full"
MANDATORY_BONUS = 1_000_000


@dataclass(frozen=True)
class CandidateStats:
    category: str
    name: str
    languages: frozenset[str]
    avg_bleu: float
    avg_chrf: float

    @property
    def coverage(self) -> int:
        return len(self.languages)


class MinCostMaxFlow:
    def __init__(self, n: int) -> None:
        self.n = n
        self.graph: list[list[list[int]]] = [[] for _ in range(n)]

    def add_edge(self, u: int, v: int, cap: int, cost: int) -> int:
        fwd = [v, len(self.graph[v]), cap, cost]
        rev = [u, len(self.graph[u]), 0, -cost]
        self.graph[u].append(fwd)
        self.graph[v].append(rev)
        return len(self.graph[u]) - 1

    def min_cost_flow(self, source: int, sink: int, max_flow: int) -> tuple[int, int]:
        flow = 0
        cost = 0
        while flow < max_flow:
            dist = [10**18] * self.n
            in_queue = [False] * self.n
            prev_node = [-1] * self.n
            prev_edge = [-1] * self.n
            queue = [source]
            head = 0
            dist[source] = 0
            in_queue[source] = True
            while head < len(queue):
                u = queue[head]
                head += 1
                in_queue[u] = False
                for edge_idx, edge in enumerate(self.graph[u]):
                    v, rev_idx, cap, edge_cost = edge
                    if cap <= 0:
                        continue
                    new_dist = dist[u] + edge_cost
                    if new_dist >= dist[v]:
                        continue
                    dist[v] = new_dist
                    prev_node[v] = u
                    prev_edge[v] = edge_idx
                    if not in_queue[v]:
                        queue.append(v)
                        in_queue[v] = True
            if dist[sink] == 10**18:
                break
            add = max_flow - flow
            v = sink
            while v != source:
                u = prev_node[v]
                edge = self.graph[u][prev_edge[v]]
                add = min(add, edge[2])
                v = u
            v = sink
            while v != source:
                u = prev_node[v]
                edge = self.graph[u][prev_edge[v]]
                edge[2] -= add
                rev = self.graph[v][edge[1]]
                rev[2] += add
                v = u
            flow += add
            cost += add * dist[sink]
        return flow, cost


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--templates", type=Path, default=ROOT / "prompts" / "templates.yaml")
    parser.add_argument("--polywrite-root", type=Path, default=DEFAULT_POLYWRITE_ROOT)
    parser.add_argument("--sample-size", type=int, default=500)
    parser.add_argument("--out-csv", type=Path, default=ROOT / "data" / "polywrite" / "polywrite_overlap_sample_500.csv")
    parser.add_argument(
        "--out-metadata-json",
        type=Path,
        default=ROOT / "data" / "polywrite" / "polywrite_overlap_sample_500.metadata.json",
    )
    return parser.parse_args()


def load_overlap_languages(templates_path: Path) -> set[str]:
    payload = load_templates_document(templates_path)
    _, translated_groups = split_template_groups(payload["templates"])
    return {str(code).strip() for group in translated_groups.values() for code in group.keys() if str(code).strip()}


def load_polywrite_rows(polywrite_root: Path, overlap_languages: set[str]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in sorted(polywrite_root.glob("*.jsonl")):
        if path.stem not in overlap_languages:
            continue
        with path.open("r", encoding="utf-8") as handle:
            for raw_line in handle:
                line = raw_line.strip()
                if not line:
                    continue
                payload = json.loads(line)
                rows.append(payload)
    if not rows:
        raise ValueError(f"No PolyWrite rows found under overlap languages in {polywrite_root}")
    return rows


def build_candidate_stats(rows: list[dict[str, Any]]) -> tuple[dict[str, list[CandidateStats]], dict[tuple[str, str, str], dict[str, Any]], set[str]]:
    score_accum: dict[tuple[str, str], dict[str, Any]] = {}
    row_lookup: dict[tuple[str, str, str], dict[str, Any]] = {}
    all_languages: set[str] = set()
    for row in rows:
        lang = str(row["lang_script"]).strip()
        category = str(row["category"]).strip()
        name = str(row["name"]).strip()
        bleu = float(row["bleu"])
        chrf = float(row["chrf++"])
        all_languages.add(lang)
        row_lookup[(lang, category, name)] = row
        key = (category, name)
        if key not in score_accum:
            score_accum[key] = {"langs": set(), "bleu_sum": 0.0, "chrf_sum": 0.0, "count": 0}
        score_accum[key]["langs"].add(lang)
        score_accum[key]["bleu_sum"] += bleu
        score_accum[key]["chrf_sum"] += chrf
        score_accum[key]["count"] += 1

    candidates_by_category: dict[str, list[CandidateStats]] = defaultdict(list)
    for (category, name), accum in score_accum.items():
        count = accum["count"]
        candidates_by_category[category].append(
            CandidateStats(
                category=category,
                name=name,
                languages=frozenset(sorted(accum["langs"])),
                avg_bleu=accum["bleu_sum"] / count,
                avg_chrf=accum["chrf_sum"] / count,
            )
        )
    for category, candidates in candidates_by_category.items():
        candidates.sort(key=lambda item: (-item.coverage, -item.avg_bleu, -item.avg_chrf, item.name))
    return candidates_by_category, row_lookup, all_languages


def choose_anchor_names(candidates_by_category: dict[str, list[CandidateStats]], all_languages: set[str]) -> dict[str, CandidateStats]:
    selected = {category: candidates[0] for category, candidates in candidates_by_category.items()}
    covered = set().union(*(item.languages for item in selected.values()))
    while covered != all_languages:
        missing = all_languages - covered
        best_swap: tuple[int, int, int, float, float, str, CandidateStats] | None = None
        for category, current in selected.items():
            covered_without = set().union(*(item.languages for cat, item in selected.items() if cat != category))
            for candidate in candidates_by_category[category]:
                if candidate.name == current.name:
                    continue
                new_covered = covered_without | set(candidate.languages)
                missing_hit = len(new_covered & missing)
                if missing_hit == 0:
                    continue
                gain = len(new_covered) - len(covered)
                swap_key = (
                    missing_hit,
                    gain,
                    candidate.coverage,
                    candidate.avg_bleu,
                    candidate.avg_chrf,
                    category,
                    candidate,
                )
                if best_swap is None or swap_key > best_swap:
                    best_swap = swap_key
        if best_swap is None:
            break
        selected[best_swap[5]] = best_swap[6]
        covered = set().union(*(item.languages for item in selected.values()))
    if covered != all_languages:
        missing = sorted(all_languages - covered)
        raise ValueError(f"Failed to find category anchors covering all overlap languages. Missing: {missing}")
    return selected


def build_category_quotas(selected: dict[str, CandidateStats], sample_size: int) -> dict[str, int]:
    categories = sorted(selected)
    base = sample_size // len(categories)
    extra = sample_size - (base * len(categories))
    quotas = {category: base for category in categories}
    ranked = sorted(
        categories,
        key=lambda category: (
            -selected[category].coverage,
            -selected[category].avg_bleu,
            -selected[category].avg_chrf,
            category,
        ),
    )
    for category in ranked[:extra]:
        quotas[category] += 1
    return quotas


def build_language_stats(
    selected: dict[str, CandidateStats],
    row_lookup: dict[tuple[str, str, str], dict[str, Any]],
    all_languages: set[str],
) -> dict[str, dict[str, Any]]:
    stats: dict[str, dict[str, Any]] = {}
    for lang in sorted(all_languages):
        categories: list[str] = []
        bleu_values: list[float] = []
        chrf_values: list[float] = []
        for category, candidate in selected.items():
            if lang not in candidate.languages:
                continue
            row = row_lookup[(lang, category, candidate.name)]
            categories.append(category)
            bleu_values.append(float(row["bleu"]))
            chrf_values.append(float(row["chrf++"]))
        if len(categories) < 3:
            raise ValueError(f"Language {lang} has only {len(categories)} available anchor categories; need at least 3.")
        stats[lang] = {
            "available_categories": sorted(categories),
            "avg_bleu": sum(bleu_values) / len(bleu_values),
            "avg_chrf": sum(chrf_values) / len(chrf_values),
        }
    return stats


def build_language_clone_quotas(language_stats: dict[str, dict[str, Any]], sample_size: int) -> dict[str, int]:
    languages = sorted(language_stats)
    base = sample_size // len(languages)
    extra = sample_size - (base * len(languages))
    quotas = {lang: base for lang in languages}
    ranked = sorted(
        languages,
        key=lambda lang: (
            len(language_stats[lang]["available_categories"]),
            language_stats[lang]["avg_bleu"],
            language_stats[lang]["avg_chrf"],
            lang,
        ),
    )
    for lang in ranked[:extra]:
        quotas[lang] += 1
    return quotas


def edge_score(row: dict[str, Any]) -> int:
    bleu = float(row["bleu"])
    chrf = float(row["chrf++"])
    return round((bleu + chrf) * 1000)


def build_sample_rows(
    selected: dict[str, CandidateStats],
    row_lookup: dict[tuple[str, str, str], dict[str, Any]],
    all_languages: set[str],
    sample_size: int,
) -> tuple[list[dict[str, Any]], dict[str, int], dict[str, int]]:
    category_quotas = build_category_quotas(selected, sample_size)
    language_stats = build_language_stats(selected, row_lookup, all_languages)
    language_quotas = build_language_clone_quotas(language_stats, sample_size)

    source = 0
    sink = 1
    next_node = 2
    flow = MinCostMaxFlow(10_000)

    category_nodes: dict[str, int] = {}
    for category in sorted(selected):
        category_nodes[category] = next_node
        next_node += 1
    for category, quota in category_quotas.items():
        flow.add_edge(category_nodes[category], sink, quota, 0)

    lc_nodes: dict[tuple[str, str], int] = {}
    lc_edge_refs: dict[tuple[str, str], tuple[int, int]] = {}
    for lang in sorted(all_languages):
        for category, candidate in selected.items():
            if lang not in candidate.languages:
                continue
            node = next_node
            next_node += 1
            lc_nodes[(lang, category)] = node
            row = row_lookup[(lang, category, candidate.name)]
            edge_idx = flow.add_edge(node, category_nodes[category], 1, -edge_score(row))
            lc_edge_refs[(lang, category)] = (node, edge_idx)

    for lang in sorted(all_languages):
        available = language_stats[lang]["available_categories"]
        mandatory_count = sample_size // len(all_languages)
        optional_count = language_quotas[lang] - mandatory_count
        for clone_idx in range(mandatory_count):
            clone_node = next_node
            next_node += 1
            flow.add_edge(source, clone_node, 1, -MANDATORY_BONUS)
            for category in available:
                flow.add_edge(clone_node, lc_nodes[(lang, category)], 1, 0)
        for clone_idx in range(optional_count):
            clone_node = next_node
            next_node += 1
            flow.add_edge(source, clone_node, 1, 0)
            for category in available:
                flow.add_edge(clone_node, lc_nodes[(lang, category)], 1, 0)

    flow_result, _ = flow.min_cost_flow(source, sink, sample_size)
    if flow_result != sample_size:
        raise ValueError(f"Failed to realize requested sample size {sample_size}; only got {flow_result}.")

    selected_rows: list[dict[str, Any]] = []
    for (lang, category), (node, edge_idx) in lc_edge_refs.items():
        edge = flow.graph[node][edge_idx]
        if edge[2] == 0:
            candidate = selected[category]
            selected_rows.append(row_lookup[(lang, category, candidate.name)])

    language_counts: dict[str, int] = defaultdict(int)
    category_counts: dict[str, int] = defaultdict(int)
    for row in selected_rows:
        language_counts[str(row["lang_script"]).strip()] += 1
        category_counts[str(row["category"]).strip()] += 1

    if len(selected_rows) != sample_size:
        raise ValueError(f"Expected {sample_size} rows, got {len(selected_rows)}.")
    if set(language_counts) != all_languages:
        missing = sorted(all_languages - set(language_counts))
        raise ValueError(f"Some overlap languages were dropped from the sample: {missing}")
    if set(category_counts) != set(selected):
        missing = sorted(set(selected) - set(category_counts))
        raise ValueError(f"Some categories were dropped from the sample: {missing}")

    return selected_rows, dict(language_counts), dict(category_counts)


def write_csv(rows: list[dict[str, Any]], out_csv: Path) -> None:
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    ordered_rows = sorted(rows, key=lambda row: (str(row["lang_script"]), str(row["category"]), str(row["name"])))
    fieldnames = [
        "lang_script",
        "category",
        "name",
        "uuid",
        "bleu",
        "chrf++",
        "prompt_en",
        "prompt_translated",
        "prompt_backtranslated",
    ]
    with out_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in ordered_rows:
            writer.writerow({field: row.get(field, "") for field in fieldnames})


def write_metadata(
    *,
    selected: dict[str, CandidateStats],
    selected_rows: list[dict[str, Any]],
    language_counts: dict[str, int],
    category_counts: dict[str, int],
    out_json: Path,
) -> None:
    out_json.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "sample_size": len(selected_rows),
        "unique_languages": len(language_counts),
        "unique_categories": len(category_counts),
        "language_count_min": min(language_counts.values()),
        "language_count_max": max(language_counts.values()),
        "category_count_min": min(category_counts.values()),
        "category_count_max": max(category_counts.values()),
        "selected_anchor_names": {
            category: {
                "name": candidate.name,
                "coverage": candidate.coverage,
                "avg_bleu": round(candidate.avg_bleu, 4),
                "avg_chrf": round(candidate.avg_chrf, 4),
            }
            for category, candidate in sorted(selected.items())
        },
        "language_counts": dict(sorted(language_counts.items())),
        "category_counts": dict(sorted(category_counts.items())),
    }
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    overlap_languages = load_overlap_languages(args.templates)
    rows = load_polywrite_rows(args.polywrite_root, overlap_languages)
    candidates_by_category, row_lookup, all_languages = build_candidate_stats(rows)
    selected = choose_anchor_names(candidates_by_category, all_languages)
    selected_rows, language_counts, category_counts = build_sample_rows(
        selected=selected,
        row_lookup=row_lookup,
        all_languages=all_languages,
        sample_size=args.sample_size,
    )
    write_csv(selected_rows, args.out_csv)
    write_metadata(
        selected=selected,
        selected_rows=selected_rows,
        language_counts=language_counts,
        category_counts=category_counts,
        out_json=args.out_metadata_json,
    )
    print(f"Wrote {len(selected_rows)} rows to {args.out_csv}")
    print(f"Wrote metadata to {args.out_metadata_json}")


if __name__ == "__main__":
    main()
