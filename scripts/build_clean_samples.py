#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import re
import unicodedata
from pathlib import Path
from typing import Iterable


def slugify(value: str) -> str:
    normalized = unicodedata.normalize("NFKD", value).encode("ascii", "ignore").decode("ascii")
    normalized = normalized.lower()
    normalized = re.sub(r"[^a-z0-9]+", "_", normalized).strip("_")
    return normalized or "unknown"


def build_isocodes_lookup(mapping: dict[str, str]) -> dict[str, str]:
    lookup: dict[str, str] = {}
    for key, value in mapping.items():
        lookup[key] = value
        lookup[key.lower()] = value
    return lookup


def canonical_language_id(raw_label: str, isocodes_lookup: dict[str, str], map_2_to_3: dict[str, str]) -> str:
    label = (raw_label or "").strip()
    if not label:
        return "unknown"

    lower = label.lower()
    if re.fullmatch(r"[a-z]{3}", lower):
        return lower
    if re.fullmatch(r"[a-z]{2}", lower):
        return map_2_to_3.get(lower, lower)
    if re.fullmatch(r"[a-z]{3}_[a-z0-9]+", lower):
        return lower.split("_", 1)[0]

    mapped = isocodes_lookup.get(label) or isocodes_lookup.get(lower)
    if mapped:
        mapped = mapped.strip().lower()
        if re.fullmatch(r"[a-z]{3}", mapped):
            return mapped
        if re.fullmatch(r"[a-z]{2}", mapped):
            return map_2_to_3.get(mapped, mapped)
        if re.fullmatch(r"[a-z]{3}_[a-z0-9]+", mapped):
            return mapped.split("_", 1)[0]
        return slugify(mapped)

    for token in re.split(r"[^A-Za-z0-9]+", label):
        tok = token.lower()
        if re.fullmatch(r"[a-z]{3}", tok):
            return tok
        if re.fullmatch(r"[a-z]{2}", tok):
            return map_2_to_3.get(tok, tok)

    return slugify(label)


def clean_text(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip())


def dedupe_keep_order(lines: Iterable[str]) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for line in lines:
        if not line or line in seen:
            continue
        seen.add(line)
        out.append(line)
    return out


def collect_limit_parallel_files(limit_parallel_dir: Path, canonicalize) -> dict[str, tuple[str, str, Path]]:
    selected: dict[str, tuple[str, str, Path]] = {}
    for path in sorted(limit_parallel_dir.glob("*.json"), key=lambda p: p.name):
        match = re.fullmatch(r"(.+)-(.+)\.json", path.name)
        if not match:
            continue
        left, right = match.group(1), match.group(2)
        left_c, right_c = canonicalize(left), canonicalize(right)
        if left_c == "eng" and right_c != "eng":
            selected.setdefault(right_c, (left, right, path))
        elif right_c == "eng" and left_c != "eng":
            selected.setdefault(left_c, (left, right, path))
    return selected


def sample_limit_parallel(file_info: tuple[str, str, Path], sample_size: int) -> list[tuple[str, str]]:
    left, right, path = file_info
    data = json.loads(path.read_text(encoding="utf-8"))
    keys = sorted(
        data.keys(),
        key=lambda x: (0, int(x)) if str(x).isdigit() else (1, str(x)),
    )

    eng_side = left if left == "eng" else right
    tgt_side = right if eng_side == left else left
    pairs: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()

    for key in keys:
        record = data.get(key, {})
        if not isinstance(record, dict):
            continue
        eng_list = record.get(eng_side)
        tgt_list = record.get(tgt_side)
        if not isinstance(eng_list, list) or not isinstance(tgt_list, list):
            continue
        for eng_raw, tgt_raw in zip(eng_list, tgt_list):
            eng = clean_text(str(eng_raw))
            tgt = clean_text(str(tgt_raw))
            if not eng or not tgt:
                continue
            pair = (eng, tgt)
            if pair in seen:
                continue
            seen.add(pair)
            pairs.append(pair)
            if len(pairs) >= sample_size:
                return pairs
    return pairs


def sample_opus_parallel(opus_tsv: Path, sample_size: int) -> list[tuple[str, str]]:
    pairs: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    with opus_tsv.open("r", encoding="utf-8", errors="replace", newline="") as f:
        reader = csv.reader(f, delimiter="\t")
        for row in reader:
            if len(row) < 2:
                continue
            eng = clean_text(row[0])
            tgt = clean_text(row[1])
            if not eng or not tgt:
                continue
            pair = (eng, tgt)
            if pair in seen:
                continue
            seen.add(pair)
            pairs.append(pair)
            if len(pairs) >= sample_size:
                break
    return pairs


def sample_text_lines(path: Path, limit: int) -> list[str]:
    out: list[str] = []
    with path.open("r", encoding="utf-8", errors="replace") as f:
        for raw in f:
            text = clean_text(raw)
            if text:
                out.append(text)
                if len(out) >= limit:
                    break
    return out


def sample_glotlid_language(dir_paths: list[Path], limit: int) -> list[str]:
    lines: list[str] = []
    for lang_dir in sorted(dir_paths, key=lambda p: str(p)):
        for file_path in sorted((p for p in lang_dir.glob("*.txt") if p.is_file()), key=lambda p: p.name):
            remaining = limit - len(lines)
            if remaining <= 0:
                return lines
            lines.extend(sample_text_lines(file_path, remaining))
    return lines


def take_unique(target: list[str], source: list[str], n: int) -> None:
    seen = set(target)
    for item in source:
        if item in seen:
            continue
        target.append(item)
        seen.add(item)
        if len(target) >= n:
            break


def write_parallel_file(path: Path, pairs: list[tuple[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, delimiter="\t", lineterminator="\n")
        for eng, tgt in pairs:
            writer.writerow([eng, tgt])


def write_mono_file(path: Path, lines: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for line in lines:
            f.write(f"{line}\n")


def clear_output_files(path: Path) -> None:
    if not path.exists():
        path.mkdir(parents=True, exist_ok=True)
        return
    for item in path.glob("*"):
        if item.is_file():
            item.unlink()


def build() -> int:
    parser = argparse.ArgumentParser(description="Build cleaned 10-sample language datasets.")
    parser.add_argument("--sample-size", type=int, default=10, help="Sample size per language file.")
    parser.add_argument("--mix-preferred", type=int, default=5, help="Target per source when mixing LIMIT+GlotLID.")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    data_dir = root / "data"

    limit_parallel_dir = data_dir / "limit" / "data" / "parallel" / "combined"
    limit_mono_dir = data_dir / "limit" / "data" / "language-id" / "monolingual"
    opus_dir = data_dir / "opus_samples"
    glotlid_roots = [
        data_dir / "glotlid-corpus" / "v3.1",
        data_dir / "glotlid-corpus" / "v4.0-ext",
        data_dir / "glotlid-corpus" / "zxx",
    ]

    out_root = data_dir / "clean_samples"
    out_parallel = out_root / "parallel"
    out_mono = out_root / "monolingual"
    out_manifest = out_root / "language_coverage.csv"

    isocodes = json.loads((data_dir / "limit" / "data" / "parallel" / "isocodes.json").read_text(encoding="utf-8"))
    mappings_langid = json.loads(
        (data_dir / "limit" / "data" / "language-id" / "mappings_langid.json").read_text(encoding="utf-8")
    )
    isocodes_lookup = build_isocodes_lookup(isocodes)

    def canonicalize(label: str) -> str:
        return canonical_language_id(label, isocodes_lookup, mappings_langid)

    clear_output_files(out_parallel)
    clear_output_files(out_mono)
    out_root.mkdir(parents=True, exist_ok=True)

    limit_parallel = collect_limit_parallel_files(limit_parallel_dir, canonicalize)

    opus_parallel: dict[str, Path] = {}
    for tsv in sorted(opus_dir.glob("en-*.tsv"), key=lambda p: p.name):
        raw = tsv.stem.split("-", 1)[1]
        cid = canonicalize(raw)
        if cid != "eng":
            opus_parallel.setdefault(cid, tsv)

    limit_mono: dict[str, Path] = {}
    for txt in sorted(limit_mono_dir.glob("*.txt"), key=lambda p: p.name):
        cid = canonicalize(txt.stem)
        limit_mono.setdefault(cid, txt)

    glotlid_mono: dict[str, list[Path]] = {}
    for base in glotlid_roots:
        if not base.exists():
            continue
        for child in sorted(base.iterdir(), key=lambda p: p.name):
            if not child.is_dir():
                continue
            cid = canonicalize(child.name)
            glotlid_mono.setdefault(cid, []).append(child)

    opus_mono: dict[str, Path] = {}
    for tsv in sorted(opus_dir.glob("en-*.tsv"), key=lambda p: p.name):
        raw = tsv.stem.split("-", 1)[1]
        cid = canonicalize(raw)
        if cid != "eng":
            opus_mono.setdefault(cid, tsv)

    parallel_rows: dict[str, dict[str, str | int]] = {}
    all_parallel_languages = sorted(set(limit_parallel) | set(opus_parallel))
    for cid in all_parallel_languages:
        source = ""
        pairs: list[tuple[str, str]] = []
        if cid in limit_parallel:
            pairs = sample_limit_parallel(limit_parallel[cid], args.sample_size)
            source = "limit"
        elif cid in opus_parallel:
            pairs = sample_opus_parallel(opus_parallel[cid], args.sample_size)
            source = "opus"
        if not pairs:
            continue

        output_file = out_parallel / f"en-{cid}.tsv"
        write_parallel_file(output_file, pairs)
        parallel_rows[cid] = {
            "parallel_source": source,
            "parallel_file": str(output_file.relative_to(root)),
            "parallel_count": len(pairs),
        }

    mono_rows: dict[str, dict[str, str | int]] = {}
    all_mono_languages = sorted(set(limit_mono) | set(glotlid_mono) | set(opus_mono))
    for cid in all_mono_languages:
        has_limit = cid in limit_mono
        has_glot = cid in glotlid_mono
        has_opus = cid in opus_mono

        lines: list[str] = []
        source_tag = ""

        if has_limit and has_glot:
            limit_lines = dedupe_keep_order(sample_text_lines(limit_mono[cid], args.sample_size * 4))
            glot_lines = dedupe_keep_order(sample_glotlid_language(glotlid_mono[cid], args.sample_size * 4))
            take_unique(lines, limit_lines, args.mix_preferred)
            take_unique(lines, glot_lines, args.sample_size)
            if len(lines) < args.sample_size:
                take_unique(lines, limit_lines, args.sample_size)
            if len(lines) < args.sample_size:
                take_unique(lines, glot_lines, args.sample_size)
            source_tag = "limit+glotlid"
        elif has_limit:
            limit_lines = dedupe_keep_order(sample_text_lines(limit_mono[cid], args.sample_size * 4))
            take_unique(lines, limit_lines, args.sample_size)
            source_tag = "limit"
        elif has_glot:
            glot_lines = dedupe_keep_order(sample_glotlid_language(glotlid_mono[cid], args.sample_size * 4))
            take_unique(lines, glot_lines, args.sample_size)
            source_tag = "glotlid"
        elif has_opus:
            pairs = sample_opus_parallel(opus_mono[cid], args.sample_size * 4)
            opus_lines = dedupe_keep_order([tgt for _, tgt in pairs])
            take_unique(lines, opus_lines, args.sample_size)
            source_tag = "opus"

        if not lines:
            continue

        output_file = out_mono / f"{cid}.txt"
        write_mono_file(output_file, lines[: args.sample_size])
        mono_rows[cid] = {
            "monolingual_sources": source_tag,
            "monolingual_file": str(output_file.relative_to(root)),
            "monolingual_count": min(len(lines), args.sample_size),
        }

    manifest_rows: list[dict[str, str | int]] = []
    all_languages = sorted(set(parallel_rows) | set(mono_rows))
    for cid in all_languages:
        has_parallel = int(cid in parallel_rows)
        has_mono = int(cid in mono_rows)
        if has_parallel and has_mono:
            category = "both"
        elif has_parallel:
            category = "parallel_only"
        else:
            category = "monolingual_only"

        p = parallel_rows.get(cid, {})
        m = mono_rows.get(cid, {})
        manifest_rows.append(
            {
                "language_id": cid,
                "has_parallel": has_parallel,
                "has_monolingual": has_mono,
                "category": category,
                "parallel_source": p.get("parallel_source", ""),
                "monolingual_sources": m.get("monolingual_sources", ""),
                "parallel_file": p.get("parallel_file", ""),
                "monolingual_file": m.get("monolingual_file", ""),
                "parallel_count": p.get("parallel_count", 0),
                "monolingual_count": m.get("monolingual_count", 0),
            }
        )

    with out_manifest.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "language_id",
                "has_parallel",
                "has_monolingual",
                "category",
                "parallel_source",
                "monolingual_sources",
                "parallel_file",
                "monolingual_file",
                "parallel_count",
                "monolingual_count",
            ],
        )
        writer.writeheader()
        writer.writerows(manifest_rows)

    print(f"Wrote parallel samples: {len(parallel_rows)}")
    print(f"Wrote monolingual samples: {len(mono_rows)}")
    print(f"Wrote manifest: {out_manifest.relative_to(root)} ({len(manifest_rows)} rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(build())
