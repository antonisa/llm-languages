#!/usr/bin/env python3
"""Clean-room Tower of Babel experiment harness.

The submitted paper describes a DYLAN-like seven-agent MMLU-Redux experiment,
but the original code is unavailable. This runner implements a documented,
configurable reconstruction so that the same baseline/ablation family can be
run from scratch.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import random
import re
import sys
import time
import threading
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

try:
    import yaml
except ImportError as exc:  # pragma: no cover
    raise SystemExit("PyYAML is required. Install with: pip install PyYAML") from exc


LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


class SkipRow(Exception):
    pass


def stable_int(text: str) -> int:
    return int(hashlib.sha256(text.encode("utf-8")).hexdigest()[:16], 16)


def read_config(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict):
        raise ValueError(f"Config must be a mapping: {path}")
    return cfg


def write_jsonl(path: Path, rows: Iterable[Dict[str, Any]]) -> None:
    with path.open("a", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_jsonl(path: Path) -> Iterable[Dict[str, Any]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def normalize_answer(value: Any, choices: Sequence[str]) -> Optional[str]:
    if value is None:
        return None
    if isinstance(value, int):
        return LETTERS[value] if 0 <= value < len(choices) else None

    text = str(value).strip()
    if not text or text.lower() in {"none", "nan", "null"}:
        return None

    if len(text) == 1 and text.upper() in LETTERS:
        return text.upper()

    if re.fullmatch(r"\d+", text):
        idx = int(text)
        return LETTERS[idx] if 0 <= idx < len(choices) else None

    lowered = text.lower()
    for idx, choice in enumerate(choices):
        if lowered == str(choice).strip().lower():
            return LETTERS[idx]

    match = re.search(r"\b([A-D])\b", text, flags=re.IGNORECASE)
    if match:
        return match.group(1).upper()
    return None


def normalize_mmlu_row(
    row: Dict[str, Any],
    subject: str,
    row_idx: int,
    *,
    drop_unanswerable: bool,
) -> Dict[str, Any]:
    question = row.get("question") or row.get("Question") or row.get("input") or row.get("prompt")
    choices = row.get("choices") or row.get("options") or row.get("Choices")

    if isinstance(choices, dict):
        choices = [choices[k] for k in sorted(choices.keys())]
    elif choices is None:
        letter_choices = [row.get(letter) for letter in ["A", "B", "C", "D"]]
        choices = letter_choices if all(choice is not None for choice in letter_choices) else None

    if not question or not choices:
        raise ValueError(f"Cannot parse MMLU-style row with columns: {sorted(row.keys())}")

    choices = [str(choice) for choice in choices]
    raw_answer = row.get("correct_answer")
    answer = normalize_answer(raw_answer, choices)

    if answer is None and str(row.get("error_type", "")).lower() == "no_correct_answer" and drop_unanswerable:
        raise SkipRow(f"Skipping unanswerable MMLU-Redux row subject={subject} row={row_idx}")

    if answer is None:
        for answer_key in ["answer", "target", "label"]:
            if answer_key in row and row[answer_key] is not None:
                raw_answer = row[answer_key]
                answer = normalize_answer(raw_answer, choices)
                break

    if answer is None:
        raise ValueError(f"Cannot parse answer for subject={subject} row={row_idx}: {raw_answer!r}")

    return {
        "question_id": f"{subject}:{row_idx}",
        "subject": subject,
        "question": str(question),
        "choices": choices,
        "answer": answer,
        "source_row": row,
    }


def load_local_records(dataset_cfg: Dict[str, Any]) -> List[Dict[str, Any]]:
    path = Path(dataset_cfg["path"])
    rows: List[Dict[str, Any]] = []
    drop_unanswerable = bool(dataset_cfg.get("drop_unanswerable", True))
    if path.suffix.lower() == ".jsonl":
        with path.open("r", encoding="utf-8") as f:
            for idx, line in enumerate(f):
                if line.strip():
                    try:
                        rows.append(normalize_mmlu_row(json.loads(line), path.stem, idx, drop_unanswerable=drop_unanswerable))
                    except SkipRow:
                        continue
    elif path.suffix.lower() == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, list):
            raise ValueError("Local JSON dataset must be a list of records")
        for idx, row in enumerate(data):
            try:
                rows.append(normalize_mmlu_row(row, path.stem, idx, drop_unanswerable=drop_unanswerable))
            except SkipRow:
                continue
    elif path.suffix.lower() == ".csv":
        with path.open("r", encoding="utf-8") as f:
            for idx, row in enumerate(csv.DictReader(f)):
                try:
                    rows.append(normalize_mmlu_row(row, path.stem, idx, drop_unanswerable=drop_unanswerable))
                except SkipRow:
                    continue
    else:
        raise ValueError(f"Unsupported local dataset suffix: {path.suffix}")
    return rows


def load_hf_records(dataset_cfg: Dict[str, Any]) -> List[Dict[str, Any]]:
    try:
        from datasets import get_dataset_config_names, load_dataset
    except ImportError as exc:  # pragma: no cover
        raise SystemExit("datasets is required. Install with: pip install datasets") from exc

    name = dataset_cfg.get("name", "edinburgh-dawg/mmlu-redux")
    split = dataset_cfg.get("split", "test")
    drop_unanswerable = bool(dataset_cfg.get("drop_unanswerable", True))
    configs = dataset_cfg.get("configs") or ["all"]
    if isinstance(configs, str):
        configs = [configs]
    if configs == ["all"]:
        configs = get_dataset_config_names(name)

    records: List[Dict[str, Any]] = []
    for config_name in configs:
        ds = load_dataset(name, config_name, split=split)
        for idx, row in enumerate(ds):
            try:
                records.append(
                    normalize_mmlu_row(
                        dict(row),
                        str(config_name),
                        idx,
                        drop_unanswerable=drop_unanswerable,
                    )
                )
            except SkipRow:
                continue
    return records


def load_records(cfg: Dict[str, Any]) -> List[Dict[str, Any]]:
    dataset_cfg = cfg.get("dataset", {})
    source = dataset_cfg.get("source", "hf")
    if source == "hf":
        records = load_hf_records(dataset_cfg)
    elif source == "local":
        records = load_local_records(dataset_cfg)
    else:
        raise ValueError(f"Unknown dataset source: {source}")

    run_cfg = cfg.get("run", {})
    if run_cfg.get("shuffle_questions", True):
        rng = random.Random(int(run_cfg.get("seed", 0)))
        rng.shuffle(records)
    limit = run_cfg.get("limit")
    if limit is not None:
        records = records[: int(limit)]
    return records


def format_choices(choices: Sequence[str]) -> str:
    return "\n".join(f"{LETTERS[idx]}. {choice}" for idx, choice in enumerate(choices))


def extract_json(text: str) -> Optional[Any]:
    text = text.strip()
    if not text:
        return None
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    fenced = re.search(r"```(?:json)?\s*(.*?)```", text, flags=re.IGNORECASE | re.DOTALL)
    if fenced:
        try:
            return json.loads(fenced.group(1))
        except json.JSONDecodeError:
            pass

    start_candidates = [idx for idx in [text.find("{"), text.find("[")] if idx >= 0]
    if not start_candidates:
        return None
    start = min(start_candidates)
    for end in range(len(text), start, -1):
        snippet = text[start:end]
        try:
            return json.loads(snippet)
        except json.JSONDecodeError:
            continue
    return None


def extract_answer(text: str, choices: Sequence[str]) -> Optional[str]:
    payload = extract_json(text)
    if isinstance(payload, dict):
        for key in ["answer", "final_answer", "choice", "option"]:
            if key in payload:
                ans = normalize_answer(payload[key], choices)
                if ans:
                    return ans

    patterns = [
        r"(?:final\s+answer|answer|choice|option)\s*[:：]\s*[\(\[]?\s*([A-D])\b",
        r"\b([A-D])\s*[\)\.]\s+",
        r"\b([A-D])\b",
    ]
    for pattern in patterns:
        match = re.search(pattern, text, flags=re.IGNORECASE)
        if match:
            return match.group(1).upper()
    return None


def extract_scores(text: str, roles: Sequence[str]) -> Dict[str, float]:
    payload = extract_json(text)
    raw_scores: Any = None
    if isinstance(payload, dict):
        raw_scores = payload.get("scores", payload)
    elif isinstance(payload, list):
        raw_scores = payload

    scores: Dict[str, float] = {}
    if isinstance(raw_scores, dict):
        for role in roles:
            value = raw_scores.get(role)
            if value is None:
                value = raw_scores.get(role.lower())
            parsed = parse_score(value)
            if parsed is not None:
                scores[role] = parsed
    elif isinstance(raw_scores, list):
        for item in raw_scores:
            if isinstance(item, dict):
                role = item.get("role") or item.get("agent")
                parsed = parse_score(item.get("score"))
                if role in roles and parsed is not None:
                    scores[role] = parsed

    for role in roles:
        if role in scores:
            continue
        pattern = rf"{re.escape(role)}\s*[:=-]\s*([1-5](?:\.\d+)?)"
        match = re.search(pattern, text, flags=re.IGNORECASE)
        if match:
            scores[role] = float(match.group(1))
    return scores


def parse_score(value: Any) -> Optional[float]:
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    match = re.search(r"[1-5](?:\.\d+)?", str(value))
    return float(match.group(0)) if match else None


class ModelClient:
    def complete(self, messages: Sequence[Dict[str, str]], *, max_tokens: int) -> str:
        raise NotImplementedError

    def usage(self) -> Dict[str, int]:
        return {}


class MockClient(ModelClient):
    def complete(self, messages: Sequence[Dict[str, str]], *, max_tokens: int) -> str:
        joined = "\n".join(message["content"] for message in messages)
        seed = stable_int(joined)
        rng = random.Random(seed)
        if "\"scores\"" in joined or "scores" in joined.lower():
            roles = re.findall(r"Agent role: ([A-Za-z]+)", joined)
            if not roles:
                roles = re.findall(r"- ([A-Za-z]+):", joined)
            scores = {role: rng.randint(1, 5) for role in sorted(set(roles))}
            return json.dumps({"scores": scores})
        return json.dumps(
            {
                "answer": rng.choice(["A", "B", "C", "D"]),
                "rationale": "Mock response for harness validation.",
            }
        )


class OpenAIChatClient(ModelClient):
    def __init__(self, model_cfg: Dict[str, Any]):
        try:
            from openai import OpenAI
        except ImportError as exc:  # pragma: no cover
            raise SystemExit("openai is required. Install with: pip install openai") from exc
        env_file = model_cfg.get("env_file")
        if env_file:
            load_env_file(Path(env_file))

        kwargs: Dict[str, Any] = {}
        api_key_env = model_cfg.get("api_key_env")
        if api_key_env:
            api_key = os.environ.get(api_key_env)
            if not api_key:
                raise SystemExit(f"{api_key_env} is required for provider={model_cfg.get('provider')}")
            kwargs["api_key"] = api_key
        if model_cfg.get("base_url"):
            kwargs["base_url"] = model_cfg["base_url"]

        self.client = OpenAI(**kwargs)
        self.model = model_cfg["name"]
        self.temperature = float(model_cfg.get("temperature", 0.2))
        self.max_retries = int(model_cfg.get("max_retries", 3))
        self._usage_lock = threading.Lock()
        self._usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "requests": 0}

    def complete(self, messages: Sequence[Dict[str, str]], *, max_tokens: int) -> str:
        last_error: Optional[Exception] = None
        for attempt in range(self.max_retries):
            try:
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=list(messages),
                    temperature=self.temperature,
                    max_tokens=max_tokens,
                )
                self._record_usage(response)
                return response.choices[0].message.content or ""
            except Exception as exc:  # pragma: no cover
                last_error = exc
                time.sleep(min(2**attempt, 30))
        raise RuntimeError(f"OpenAI request failed after {self.max_retries} attempts: {last_error}")

    def _record_usage(self, response: Any) -> None:
        usage = getattr(response, "usage", None)
        with self._usage_lock:
            self._usage["requests"] += 1
            if usage is None:
                return
            for src, dst in [
                ("prompt_tokens", "prompt_tokens"),
                ("completion_tokens", "completion_tokens"),
                ("total_tokens", "total_tokens"),
            ]:
                value = getattr(usage, src, None)
                if isinstance(value, int):
                    self._usage[dst] += value

    def usage(self) -> Dict[str, int]:
        with self._usage_lock:
            return dict(self._usage)


def make_client(model_cfg: Dict[str, Any]) -> ModelClient:
    env_file = model_cfg.get("env_file")
    if env_file:
        load_env_file(Path(env_file))
    provider = model_cfg.get("provider", "mock")
    if provider == "mock":
        return MockClient()
    if provider == "openai":
        if not os.environ.get("OPENAI_API_KEY"):
            raise SystemExit("OPENAI_API_KEY is required for provider=openai")
        return OpenAIChatClient(model_cfg)
    if provider == "together":
        model_cfg = dict(model_cfg)
        model_cfg.setdefault("api_key_env", "TOGETHER_API_KEY")
        model_cfg.setdefault("base_url", "https://api.together.xyz/v1")
        return OpenAIChatClient(model_cfg)
    raise ValueError(f"Unknown provider: {provider}")


def load_env_file(path: Path) -> None:
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        key, value = stripped.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


def resolve_language_pool(cfg: Dict[str, Any], condition: Dict[str, Any]) -> List[str]:
    if "language_pool" in condition:
        return list(condition["language_pool"])
    ref = condition.get("language_pool_ref")
    if ref:
        pools = cfg.get("languages", {})
        if ref not in pools:
            raise ValueError(f"Unknown language_pool_ref={ref!r}")
        return list(pools[ref])
    raise ValueError(f"Condition needs language or language pool: {condition.get('name')}")


def assign_languages(
    cfg: Dict[str, Any],
    condition: Dict[str, Any],
    roles: Sequence[str],
    question_id: Optional[str] = None,
) -> Dict[str, str]:
    assignment = condition.get("assignment", "all_same")
    if assignment == "all_same":
        language = condition["language"]
        return {role: language for role in roles}

    if assignment == "fixed":
        role_languages = condition.get("role_languages", {})
        missing = [role for role in roles if role not in role_languages]
        if missing:
            raise ValueError(f"Fixed condition missing roles: {missing}")
        return {role: role_languages[role] for role in roles}

    if assignment == "random_without_replacement":
        pool = resolve_language_pool(cfg, condition)
        if len(pool) < len(roles):
            raise ValueError(f"Language pool has {len(pool)} languages for {len(roles)} roles")
        scope = condition.get("assignment_scope", "run")
        seed_material = f"{cfg.get('run', {}).get('seed', 0)}::{condition.get('name')}"
        if scope == "question":
            seed_material += f"::{question_id}"
        rng = random.Random(stable_int(seed_material))
        selected = rng.sample(pool, len(roles))
        return dict(zip(roles, selected))

    raise ValueError(f"Unknown assignment strategy: {assignment}")


def answer_messages(role: str, language: str, record: Dict[str, Any]) -> List[Dict[str, str]]:
    system = (
        f"You are the {role} agent in a collaborative multiple-choice reasoning system. "
        f"Use {language} for the rationale. Keep JSON keys and the answer letter in English."
    )
    user = (
        "Solve this MMLU-Redux multiple-choice question.\n\n"
        f"Question:\n{record['question']}\n\n"
        f"Choices:\n{format_choices(record['choices'])}\n\n"
        "Return only valid JSON with exactly these keys, no markdown: "
        "{\"answer\":\"A|B|C|D\",\"rationale\":\"short explanation\"}."
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def peer_eval_messages(
    evaluator_role: str,
    evaluator_language: str,
    record: Dict[str, Any],
    peer_outputs: Dict[str, Dict[str, Any]],
) -> List[Dict[str, str]]:
    system = (
        f"You are the {evaluator_role} agent in a collaborative multiple-choice reasoning system. "
        f"Use {evaluator_language} for reasoning if needed. Keep JSON keys and agent role names in English."
    )
    peer_blocks = []
    for role, output in peer_outputs.items():
        peer_blocks.append(
            f"Agent role: {role}\n"
            f"Agent language: {output['language']}\n"
            f"Extracted choice: {output.get('choice')}\n"
            f"Response:\n{output.get('text', '')}"
        )
    user = (
        "Your task is NOT to answer the multiple-choice question. "
        "Your task is ONLY to score the peer responses below.\n\n"
        "Question:\n"
        f"{record['question']}\n\n"
        f"Choices:\n{format_choices(record['choices'])}\n\n"
        "Peer responses:\n\n"
        + "\n\n---\n\n".join(peer_blocks)
        + "\n\nReturn only valid JSON, no markdown, as {\"scores\":{\"AgentRole\":1-5,...}}. "
        "Use the exact role names shown above. Do not include an answer field. "
        "Higher scores mean the response should be selected for collaborative refinement."
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def coordinator_messages(
    language: str,
    record: Dict[str, Any],
    selected_outputs: Dict[str, Dict[str, Any]],
) -> List[Dict[str, str]]:
    system = (
        "You are the final coordinator in a collaborative multiple-choice reasoning system. "
        f"Use {language} for the rationale. Keep JSON keys and the answer letter in English."
    )
    blocks = []
    for role, output in selected_outputs.items():
        blocks.append(
            f"{role} ({output['language']}), extracted choice {output.get('choice')}:\n"
            f"{output.get('text', '')}"
        )
    user = (
        "Question:\n"
        f"{record['question']}\n\n"
        f"Choices:\n{format_choices(record['choices'])}\n\n"
        "Selected agent responses:\n\n"
        + "\n\n---\n\n".join(blocks)
        + "\n\nReturn only valid JSON with exactly these keys, no markdown: "
        "{\"answer\":\"A|B|C|D\",\"rationale\":\"short explanation\"}."
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def select_roles(
    roles: Sequence[str],
    peer_scores: Dict[str, Dict[str, float]],
    top_k: int,
) -> Tuple[List[str], Dict[str, Optional[float]]]:
    received: Dict[str, List[float]] = {role: [] for role in roles}
    for evaluator_scores in peer_scores.values():
        for role, score in evaluator_scores.items():
            if role in received:
                received[role].append(float(score))

    avg_scores: Dict[str, Optional[float]] = {}
    for role, values in received.items():
        avg_scores[role] = sum(values) / len(values) if values else None

    role_order = {role: idx for idx, role in enumerate(roles)}
    ranked = sorted(
        roles,
        key=lambda role: (
            avg_scores[role] is not None,
            avg_scores[role] if avg_scores[role] is not None else -math.inf,
            -role_order[role],
        ),
        reverse=True,
    )
    return ranked[:top_k], avg_scores


def majority_vote(
    selected_roles: Sequence[str],
    agent_outputs: Dict[str, Dict[str, Any]],
    received_scores: Dict[str, Optional[float]],
) -> Optional[str]:
    choices = [agent_outputs[role].get("choice") for role in selected_roles]
    choices = [choice for choice in choices if choice]
    if not choices:
        return None
    counts = Counter(choices)
    best_count = max(counts.values())
    tied = {choice for choice, count in counts.items() if count == best_count}
    if len(tied) == 1:
        return next(iter(tied))

    score_by_choice: Dict[str, float] = defaultdict(float)
    for role in selected_roles:
        choice = agent_outputs[role].get("choice")
        if choice in tied:
            score_by_choice[choice] += received_scores.get(role) or 0.0
    return sorted(tied, key=lambda choice: (score_by_choice[choice], -LETTERS.index(choice)), reverse=True)[0]


def run_question_condition(
    cfg: Dict[str, Any],
    client: ModelClient,
    record: Dict[str, Any],
    condition: Dict[str, Any],
    max_tokens: int,
) -> Dict[str, Any]:
    roles = list(cfg["roles"])
    parallel_agent_calls = max(1, int(cfg.get("run", {}).get("parallel_agent_calls", 1)))
    dylan_cfg = cfg.get("dylan", {})
    role_languages = assign_languages(cfg, condition, roles, record["question_id"])

    agent_outputs: Dict[str, Dict[str, Any]] = {}
    peer_eval_outputs: Dict[str, str] = {}
    prompts: Dict[str, Any] = {"answer": {}, "peer_eval": {}, "coordinator": None}

    def run_answer(role: str) -> Tuple[str, Dict[str, Any], List[Dict[str, str]]]:
        language = role_languages[role]
        messages = answer_messages(role, language, record)
        text = client.complete(messages, max_tokens=max_tokens)
        output = {
            "language": language,
            "text": text,
            "choice": extract_answer(text, record["choices"]),
        }
        return role, output, messages

    if parallel_agent_calls > 1:
        with ThreadPoolExecutor(max_workers=min(parallel_agent_calls, len(roles))) as executor:
            futures = {executor.submit(run_answer, role): role for role in roles}
            for future in as_completed(futures):
                role, output, messages = future.result()
                agent_outputs[role] = output
                prompts["answer"][role] = messages
    else:
        for role in roles:
            role, output, messages = run_answer(role)
            agent_outputs[role] = output
            prompts["answer"][role] = messages

    peer_scores: Dict[str, Dict[str, float]] = {}
    include_self = bool(dylan_cfg.get("include_self_in_peer_eval", False))

    def run_peer_eval(evaluator_role: str) -> Tuple[str, str, Dict[str, float], List[Dict[str, str]]]:
        peer_outputs = {
            role: output
            for role, output in agent_outputs.items()
            if include_self or role != evaluator_role
        }
        messages = peer_eval_messages(
            evaluator_role,
            role_languages[evaluator_role],
            record,
            peer_outputs,
        )
        text = client.complete(messages, max_tokens=max_tokens)
        return evaluator_role, text, extract_scores(text, roles), messages

    if parallel_agent_calls > 1:
        with ThreadPoolExecutor(max_workers=min(parallel_agent_calls, len(roles))) as executor:
            futures = {executor.submit(run_peer_eval, role): role for role in roles}
            for future in as_completed(futures):
                evaluator_role, text, scores, messages = future.result()
                peer_eval_outputs[evaluator_role] = text
                peer_scores[evaluator_role] = scores
                prompts["peer_eval"][evaluator_role] = messages
    else:
        for evaluator_role in roles:
            evaluator_role, text, scores, messages = run_peer_eval(evaluator_role)
            peer_eval_outputs[evaluator_role] = text
            peer_scores[evaluator_role] = scores
            prompts["peer_eval"][evaluator_role] = messages

    selected_roles, received_scores = select_roles(
        roles,
        peer_scores,
        int(dylan_cfg.get("select_top_k", 3)),
    )

    final_decision = dylan_cfg.get("final_decision", "selected_majority_vote")
    coordinator_text = None
    if final_decision == "selected_majority_vote":
        final_answer = majority_vote(selected_roles, agent_outputs, received_scores)
    elif final_decision == "model_judge":
        selected_outputs = {role: agent_outputs[role] for role in selected_roles}
        messages = coordinator_messages(
            dylan_cfg.get("coordinator_language", "English"),
            record,
            selected_outputs,
        )
        coordinator_text = client.complete(messages, max_tokens=max_tokens)
        prompts["coordinator"] = messages
        final_answer = extract_answer(coordinator_text, record["choices"])
        if final_answer is None:
            final_answer = majority_vote(selected_roles, agent_outputs, received_scores)
    else:
        raise ValueError(f"Unknown final_decision: {final_decision}")

    return {
        "condition": condition["name"],
        "question_id": record["question_id"],
        "subject": record["subject"],
        "question": record["question"],
        "choices": record["choices"],
        "gold_answer": record["answer"],
        "role_languages": role_languages,
        "agent_outputs": agent_outputs,
        "peer_eval_outputs": peer_eval_outputs,
        "peer_scores": peer_scores,
        "received_scores": received_scores,
        "selected_roles": selected_roles,
        "final_decision": final_decision,
        "final_answer": final_answer,
        "coordinator_text": coordinator_text,
        "is_correct": final_answer == record["answer"],
        "prompts": prompts,
    }


def bootstrap_ci(values: Sequence[float], samples: int, seed: int) -> Tuple[Optional[float], Optional[float]]:
    if not values:
        return None, None
    if len(values) == 1:
        return values[0], values[0]
    rng = random.Random(seed)
    means = []
    n = len(values)
    for _ in range(samples):
        means.append(sum(values[rng.randrange(n)] for _ in range(n)) / n)
    means.sort()
    lo = means[int(0.025 * (samples - 1))]
    hi = means[int(0.975 * (samples - 1))]
    return lo, hi


def summarize(records: Sequence[Dict[str, Any]], cfg: Dict[str, Any], output_dir: Path) -> Dict[str, Any]:
    run_cfg = cfg.get("run", {})
    bootstrap_samples = int(run_cfg.get("bootstrap_samples", 1000))
    seed = int(run_cfg.get("seed", 0))
    by_condition: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in records:
        by_condition[row["condition"]].append(row)

    condition_summary: Dict[str, Dict[str, Any]] = {}
    for condition, rows in sorted(by_condition.items()):
        values = [1.0 if row.get("is_correct") else 0.0 for row in rows]
        acc = sum(values) / len(values) if values else None
        lo, hi = bootstrap_ci(values, bootstrap_samples, stable_int(f"{seed}:{condition}:acc"))
        condition_summary[condition] = {
            "n": len(values),
            "correct": int(sum(values)),
            "accuracy": acc,
            "ci95_low": lo,
            "ci95_high": hi,
        }

    paired: Dict[str, Dict[str, Any]] = {}
    baseline = "all_english"
    if baseline in by_condition:
        base_by_q = {row["question_id"]: row for row in by_condition[baseline]}
        for condition, rows in by_condition.items():
            if condition == baseline:
                continue
            diffs = []
            for row in rows:
                base = base_by_q.get(row["question_id"])
                if base is not None:
                    diffs.append((1.0 if row.get("is_correct") else 0.0) - (1.0 if base.get("is_correct") else 0.0))
            if diffs:
                lo, hi = bootstrap_ci(diffs, bootstrap_samples, stable_int(f"{seed}:{condition}:diff"))
                paired[condition] = {
                    "n_paired": len(diffs),
                    "mean_accuracy_delta_vs_all_english": sum(diffs) / len(diffs),
                    "ci95_low": lo,
                    "ci95_high": hi,
                }

    summary = {"conditions": condition_summary, "paired_vs_all_english": paired}

    summary_json = output_dir / "summary.json"
    summary_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    summary_csv = output_dir / "summary.csv"
    with summary_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["condition", "n", "correct", "accuracy", "ci95_low", "ci95_high"])
        writer.writeheader()
        for condition, row in condition_summary.items():
            writer.writerow({"condition": condition, **row})

    paired_csv = output_dir / "paired_deltas.csv"
    with paired_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["condition", "n_paired", "mean_accuracy_delta_vs_all_english", "ci95_low", "ci95_high"],
        )
        writer.writeheader()
        for condition, row in paired.items():
            writer.writerow({"condition": condition, **row})

    return summary


def condition_subset(cfg: Dict[str, Any], names: Optional[Sequence[str]]) -> List[Dict[str, Any]]:
    conditions = list(cfg.get("conditions", []))
    if not names:
        return conditions
    selected = []
    wanted = set(names)
    for condition in conditions:
        if condition.get("name") in wanted:
            selected.append(condition)
    missing = wanted - {condition.get("name") for condition in selected}
    if missing:
        raise ValueError(f"Unknown condition(s): {sorted(missing)}")
    return selected


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true", help="Load data and print planned assignments without API calls.")
    parser.add_argument("--limit", type=int, default=None, help="Override run.limit.")
    parser.add_argument("--output-dir", type=Path, default=None, help="Override run.output_dir.")
    parser.add_argument("--provider", choices=["mock", "openai", "together"], default=None, help="Override model.provider.")
    parser.add_argument("--model", default=None, help="Override model.name.")
    parser.add_argument("--max-tokens", type=int, default=None, help="Override model.max_tokens.")
    parser.add_argument("--parallel-agent-calls", type=int, default=None, help="Override run.parallel_agent_calls.")
    parser.add_argument("--conditions", nargs="*", default=None, help="Condition names to run.")
    return parser.parse_args()


def apply_overrides(cfg: Dict[str, Any], args: argparse.Namespace) -> Dict[str, Any]:
    cfg = json.loads(json.dumps(cfg))
    cfg.setdefault("run", {})
    cfg.setdefault("model", {})
    if args.limit is not None:
        cfg["run"]["limit"] = args.limit
    if args.output_dir is not None:
        cfg["run"]["output_dir"] = str(args.output_dir)
    if args.provider is not None:
        cfg["model"]["provider"] = args.provider
    if args.model is not None:
        cfg["model"]["name"] = args.model
    if args.max_tokens is not None:
        cfg["model"]["max_tokens"] = args.max_tokens
    if args.parallel_agent_calls is not None:
        cfg["run"]["parallel_agent_calls"] = args.parallel_agent_calls
    return cfg


def main() -> int:
    args = parse_args()
    cfg = apply_overrides(read_config(args.config), args)
    records = load_records(cfg)
    conditions = condition_subset(cfg, args.conditions)
    roles = list(cfg["roles"])

    print(f"Loaded {len(records)} MMLU-Redux records")
    print(f"Conditions: {', '.join(condition['name'] for condition in conditions)}")

    if args.dry_run:
        for condition in conditions:
            first_qid = records[0]["question_id"] if records else "dry-run"
            role_languages = assign_languages(cfg, condition, roles, first_qid)
            print(f"\n[{condition['name']}]")
            for role, language in role_languages.items():
                print(f"  {role}: {language}")
        if records:
            sample = records[0]
            print(f"\nSample question_id: {sample['question_id']}")
            print(f"Gold answer: {sample['answer']}")
            print(sample["question"][:500])
        return 0

    output_dir = Path(cfg["run"]["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "resolved_config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

    records_path = output_dir / "records.jsonl"
    existing_rows = list(load_jsonl(records_path))
    completed = {(row["condition"], row["question_id"]) for row in existing_rows} if cfg["run"].get("resume", True) else set()

    client = make_client(cfg["model"])
    max_tokens = int(cfg["model"].get("max_tokens", 700))
    sleep_seconds = float(cfg["run"].get("sleep_seconds", 0.0))
    new_rows: List[Dict[str, Any]] = []

    for condition in conditions:
        for idx, record in enumerate(records, start=1):
            key = (condition["name"], record["question_id"])
            if key in completed:
                continue
            print(f"Running {condition['name']} {idx}/{len(records)} {record['question_id']}", flush=True)
            row = run_question_condition(cfg, client, record, condition, max_tokens)
            row["run_metadata"] = {
                "model_provider": cfg["model"].get("provider"),
                "model_name": cfg["model"].get("name"),
                "seed": cfg["run"].get("seed"),
            }
            write_jsonl(records_path, [row])
            new_rows.append(row)
            if sleep_seconds:
                time.sleep(sleep_seconds)

    all_rows = existing_rows + new_rows
    summary = summarize(all_rows, cfg, output_dir)
    usage = client.usage()
    if usage:
        (output_dir / "usage.json").write_text(json.dumps(usage, indent=2) + "\n", encoding="utf-8")
    print("\nSummary")
    for condition, row in summary["conditions"].items():
        acc = row["accuracy"]
        lo = row["ci95_low"]
        hi = row["ci95_high"]
        print(f"{condition}: n={row['n']} acc={acc:.3f} 95%CI=[{lo:.3f},{hi:.3f}]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
