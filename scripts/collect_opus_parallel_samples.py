#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import os
import subprocess
import time
from pathlib import Path


def parse_languages(raw: str) -> list[str]:
    langs = []
    for part in raw.split(","):
        lang = part.strip()
        if not lang or lang == "en":
            continue
        langs.append(lang)
    return sorted(set(langs))


def line_count(path: Path) -> int:
    if not path.exists():
        return 0
    with path.open("r", encoding="utf-8", errors="replace") as f:
        return sum(1 for _ in f)


def run() -> int:
    parser = argparse.ArgumentParser(description="Collect small en-xx parallel samples from OPUS")
    parser.add_argument("--corpus", default="Tatoeba", help="OPUS corpus name (default: Tatoeba)")
    parser.add_argument("--max-pairs", type=int, default=10, help="Max sentence pairs per language")
    parser.add_argument("--min-pairs", type=int, default=5, help="Minimum accepted pairs to mark success")
    parser.add_argument("--timeout-sec", type=int, default=240, help="Timeout per language")
    parser.add_argument("--download-dir", default="data/opus_cache", help="Where OPUS downloads are cached")
    parser.add_argument("--output-dir", default="data/opus_samples", help="Where sample TSV files are stored")
    parser.add_argument(
        "--summary-csv",
        default="data/opus_samples/summary.csv",
        help="Summary CSV path",
    )
    parser.add_argument(
        "--python-bin",
        default=".venv/bin/python",
        help="Python binary used to run OpusTools scripts",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip languages that already have non-empty output files",
    )
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    opus_pkg = repo_root / "data" / "OpusTools" / "opustools_pkg"
    opus_get = opus_pkg / "bin" / "opus_get"
    opus_read = opus_pkg / "bin" / "opus_read"

    out_dir = repo_root / args.output_dir
    dl_dir = repo_root / args.download_dir
    summary_csv = repo_root / args.summary_csv
    out_dir.mkdir(parents=True, exist_ok=True)
    dl_dir.mkdir(parents=True, exist_ok=True)
    summary_csv.parent.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env["PYTHONPATH"] = str(opus_pkg)

    langs_cmd = [
        args.python_bin,
        str(opus_get),
        "--list_languages",
        "--directory",
        args.corpus,
        "--source",
        "en",
        "--local_db",
    ]
    langs_proc = subprocess.run(
        langs_cmd,
        cwd=repo_root,
        env=env,
        text=True,
        capture_output=True,
    )
    if langs_proc.returncode != 0:
        print("Failed to list languages.")
        print(langs_proc.stderr.strip() or langs_proc.stdout.strip())
        return 1

    languages = parse_languages(langs_proc.stdout)
    print(f"Found {len(languages)} target languages paired with English in {args.corpus}.", flush=True)

    rows: list[dict[str, str]] = []
    for i, lang in enumerate(languages, start=1):
        out_file = out_dir / f"en-{lang}.tsv"
        if args.skip_existing and line_count(out_file) > 0:
            rows.append(
                {
                    "language": lang,
                    "status": "skipped_existing",
                    "pairs": str(line_count(out_file)),
                    "elapsed_sec": "0.00",
                    "file": str(out_file.relative_to(repo_root)),
                    "error": "",
                }
            )
            print(f"[{i}/{len(languages)}] {lang}: skipped_existing", flush=True)
            continue
        cmd = [
            args.python_bin,
            str(opus_read),
            "--directory",
            args.corpus,
            "--source",
            "en",
            "--target",
            lang,
            "--preprocess",
            "raw",
            "--maximum",
            str(args.max_pairs),
            "--src_range",
            "1",
            "--tgt_range",
            "1",
            "--leave_non_alignments_out",
            "--write_mode",
            "moses",
            "--write",
            str(out_file),
            "--download_dir",
            str(dl_dir),
            "--suppress_prompts",
        ]

        start = time.time()
        status = "failed"
        error = ""
        try:
            proc = subprocess.run(
                cmd,
                cwd=repo_root,
                env=env,
                text=True,
                capture_output=True,
                timeout=args.timeout_sec,
            )
            elapsed = time.time() - start
            n_lines = line_count(out_file)
            if proc.returncode == 0 and n_lines >= args.min_pairs:
                status = "success"
            elif proc.returncode == 0 and n_lines > 0:
                status = "partial"
            else:
                status = "failed"
                error = (proc.stderr or proc.stdout).strip().replace("\n", " ")[:500]
        except subprocess.TimeoutExpired:
            elapsed = time.time() - start
            n_lines = line_count(out_file)
            status = "timeout"
            error = f"timeout after {args.timeout_sec}s"

        rows.append(
            {
                "language": lang,
                "status": status,
                "pairs": str(n_lines),
                "elapsed_sec": f"{elapsed:.2f}",
                "file": str(out_file.relative_to(repo_root)),
                "error": error,
            }
        )
        print(f"[{i}/{len(languages)}] {lang}: {status} ({n_lines} pairs)", flush=True)

    with summary_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["language", "status", "pairs", "elapsed_sec", "file", "error"],
        )
        writer.writeheader()
        writer.writerows(rows)

    success = sum(1 for r in rows if r["status"] == "success")
    partial = sum(1 for r in rows if r["status"] == "partial")
    timeout = sum(1 for r in rows if r["status"] == "timeout")
    failed = sum(1 for r in rows if r["status"] == "failed")
    skipped = sum(1 for r in rows if r["status"] == "skipped_existing")
    print(
        f"Done. success={success}, partial={partial}, timeout={timeout}, failed={failed}, skipped={skipped}, total={len(rows)}",
        flush=True,
    )
    print(f"Summary written to: {summary_csv}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(run())
