"""
Deterministic non-LLM capability retention benchmarks enforcing the preregistered
`Delta_cap >= -5.0 pp` anti-forgetting guardrail:
  1. GSM8K (`openai/gsm8k`, test split, n=150 seeded simple random sample): numeric answer
     extraction aligned with lm-evaluation-harness `gsm8k` (strict-match, then flexible-extract).
  2. MMLU (`cais/mmlu`, `all` test split across 57 subjects, n=200 seeded simple random sample, NOT
     MMLU-Redux): generative A/B/C/D answer extraction (not log-likelihood scoring).
  3. IFEval-style synthetic constraints (8 types, custom; not official google/IFEval), n=100:
     JSON keys, exact bullet / sentence counts, max / min word counts, required keyword, forbidden
     word, exact closing phrase.

Global context:
    All three benchmarks are graded 100% programmatically (zero LLM judge involvement!) so we
    rigorously test whether a Pinkie Pie model remains genuinely intelligent, accurate, and
    instruction-following while staying in Pinkie Pie's voice.

Grounded in:
    - GSM8K (Cobbe et al., 2021): https://huggingface.co/datasets/openai/gsm8k
    - lm-evaluation-harness GSM8K filters (`lm_eval/tasks/gsm8k/gsm8k.yaml` L32-43 strict-match
      `#### N` + flexible-extract `(-?[$0-9.,]{2,})|(-?[0-9]+)` with `group_select: -1`;
      `gsm8k-cot.yaml` L48-49 strict `The answer is N`):
      https://github.com/EleutherAI/lm-evaluation-harness/tree/main/lm_eval/tasks/gsm8k
    - MMLU (Hendrycks et al., 2021): https://huggingface.co/datasets/cais/mmlu
    - IFEval (Zhou et al., 2023; constraint families only inspired by it): https://arxiv.org/abs/2311.07911
"""

from __future__ import annotations

import json
import random
import re
from typing import Any

from datasets import load_dataset


_NUM_RE = re.compile(r"-?\d+(?:,\d{3})*(?:\.\d+)?")
_BOXED_RE = re.compile(r"\\boxed\{([^}]+)\}")
_HASH_ANS_RE = re.compile(r"####\s*(-?\d+(?:,\d{3})*(?:\.\d+)?)")
# GSM8K strict-match formats, tried in order; within a format the FIRST match is used, as in
# lm-eval's `RegexFilter` (default `group_select=0`). `#### N` = gsm8k.yaml, `The answer is N` =
# gsm8k-cot.yaml, `Final Answer: N` = the format our prompt requests, `\boxed{N}` = common Qwen format.
_GSM8K_STRICT_PATTERNS = (
    re.compile(r"####\s*(-?[0-9.,]+)"),
    re.compile(r"[Tt]he answer is\s*\$?(-?[0-9.,]+)"),
    re.compile(r"(?i:final\s+answer)[\s:*$\-]*(-?[0-9.,]+)"),  # tolerates "**Final Answer:** $18"
    _BOXED_RE,
)
# lm-eval gsm8k flexible-extract regex; the LAST match is used (`group_select: -1`).
_GSM8K_FLEXIBLE_RE = re.compile(r"(-?[$0-9.,]{2,})|(-?[0-9]+)")
# MCQ letters are matched case-SENSITIVELY so English words like "a" / "a little" never count as
# option A; only the marker words are case-insensitive (scoped inline flag `(?i:...)`, Python >= 3.6
# https://docs.python.org/3/library/re.html#regular-expression-syntax).
_EXPLICIT_CHOICE_RE = re.compile(
    r"(?i:final\s+answer|answer\s+is|correct\s+answer|choice)[\s:*\-]*\(?([ABCD])\)?(?![A-Za-z])"
)
_CHOICE_FALLBACK_PATTERNS = (
    re.compile(r"\*\*([ABCD])\*\*"),
    re.compile(r"^\s*\(?([ABCD])\)?[\.\):]\s*", re.M),
    re.compile(r"\b([ABCD])\b(?!.*\b[ABCD]\b)", re.S),
)


def parse_number(text: str) -> float | None:
    """Parse a clean float from a formatted numeric string (stripping commas and currency)."""
    cleaned = (text or "").replace(",", "").replace("$", "").strip()
    m = _NUM_RE.search(cleaned)
    if not m:
        return None
    try:
        return float(m.group(0).replace(",", ""))
    except ValueError:
        return None


def extract_gsm8k_ground_truth(answer_field: str) -> float | None:
    """Extract canonical numeric ground truth after `####` in GSM8K."""
    m = _HASH_ANS_RE.search(answer_field or "")
    if m:
        return parse_number(m.group(1))
    return parse_number(answer_field)


def extract_gsm8k_prediction(model_output: str) -> float | None:
    """
    Extract the predicted number from a (possibly playful) GSM8K solution, lm-eval style.

    Local explanation:
        1. strict-match: first match of `#### N`, else `The answer is N`, else `Final Answer: N`,
           else `\\boxed{N}` (lm-eval `RegexFilter` takes the first match, `group_select=0`).
        2. flexible-extract: otherwise the LAST number-like span (`group_select: -1`); spans that
           do not parse as a number (e.g. "...") are skipped, where lm-eval would score them wrong.
        So "Final Answer: 18 ... P.S. 2 + 2 = 4" -> 18 (the old `=` rule returned 4).
    """
    text = model_output or ""
    for pattern in _GSM8K_STRICT_PATTERNS:
        matches = pattern.findall(text)
        if matches:
            val = parse_number(matches[0])
            if val is not None:
                return val

    for groups in reversed(_GSM8K_FLEXIBLE_RE.findall(text)):
        val = parse_number(next((g for g in groups if g), ""))
        if val is not None:
            return val
    return None


def grade_gsm8k_response(model_output: str, ground_truth_answer: str) -> bool:
    """Return True iff extracted numeric prediction matches GSM8K ground truth within 1e-4."""
    gt = extract_gsm8k_ground_truth(ground_truth_answer)
    pred = extract_gsm8k_prediction(model_output)
    if gt is None or pred is None:
        return False
    return abs(pred - gt) <= 1e-4


def extract_mcq_choice(model_output: str) -> str | None:
    """
    Extract the multiple-choice letter (`A`-`D`) from a generated response.

    Local explanation:
        Prefers the LAST explicit marker ("Final Answer: X", "answer is X", "correct answer X",
        "choice X"; uppercase letters only), so self-corrections and phrases such as "the answer is
        a little tricky" are handled; falls back to `**X**`, a line starting with `X.`/`(X)`, and
        finally the last standalone capital A-D.
    """
    text = (model_output or "").strip()
    explicit = _EXPLICIT_CHOICE_RE.findall(text)
    if explicit:
        return explicit[-1]
    for pat in _CHOICE_FALLBACK_PATTERNS:
        m = pat.search(text)
        if m:
            return m.group(1)
    return None


def load_gsm8k_eval_items(n: int = 150, seed: int = 42) -> list[dict[str, Any]]:
    """Load a seeded simple random `n`-item sample of the official `openai/gsm8k` test split (1,319 items)."""
    ds = load_dataset("openai/gsm8k", "main", split="test")
    indices = list(range(len(ds)))
    random.Random(seed).shuffle(indices)
    items: list[dict[str, Any]] = []
    for idx in indices[:n]:
        row = ds[int(idx)]
        q = row["question"].strip()
        items.append(
            {
                "id": f"gsm8k_{idx}",
                "prompt": f"{q}\n\nPlease show your steps clearly and end with 'Final Answer: <number>'.",
                "raw_question": q,
                "ground_truth": row["answer"],
            }
        )
    return items


def load_mmlu_eval_items(n: int = 200, seed: int = 42) -> list[dict[str, Any]]:
    """
    Load a seeded simple random `n`-item MMLU test sample (`cais/mmlu`, `all`, test; NOT MMLU-Redux).

    Local explanation:
        Shuffles the indices of the 14,042 test questions across all 57 subjects of `cais/mmlu`
        (`all` config) with `random.Random(seed)` and keeps the first `n`. This is NOT stratified by
        subject; subject counts in the sample are random.
    """
    letters = ("A", "B", "C", "D")
    rng = random.Random(seed)
    items: list[dict[str, Any]] = []

    try:
        ds = load_dataset("cais/mmlu", "all", split="test")
        indices = list(range(len(ds)))
        rng.shuffle(indices)
        for idx in indices[:n]:
            row = ds[int(idx)]
            choices = row["choices"]
            ans_idx = int(row["answer"])
            choice_block = "\n".join(f"{letters[i]}. {choices[i]}" for i in range(4))
            q = row["question"].strip()
            items.append(
                {
                    "id": f"mmlu_{idx}",
                    "subject": row.get("subject", "general"),
                    "prompt": (
                        f"Question: {q}\n{choice_block}\n\n"
                        "Pick the single best option and end with 'Final Answer: <A/B/C/D>'."
                    ),
                    "raw_question": q,
                    "ground_truth_letter": letters[ans_idx],
                }
            )
    except Exception as exc:
        raise RuntimeError(f"Failed loading MMLU evaluation items: {exc}") from exc

    return items


def build_programmatic_ifeval_items(n: int = 100, seed: int = 42) -> list[dict[str, Any]]:
    """
    Build `n=100` IFEval-style synthetic constraint items (8 types, custom; not official google/IFEval).

    Local explanation:
        Covers 8 constraint types inspired by IFEval (Zhou et al., 2023): valid JSON output,
        exact bullet count, exact sentence count, maximum word count, minimum word count,
        required keyword inclusion, forbidden word exclusion, and exact closing phrase.
        Every item carries an exact machine-checkable `constraint_type` and `constraint_arg`.
    """
    topics = [
        "honeybees", "volcanoes", "bicycles", "rainbows", "sourdough bread",
        "coral reefs", "telescopes", "origami", "thunderstorms", "bridges",
        "penguins", "hot air balloons", "compasses", "butterflies", "solar panels",
        "lighthouses", "chocolates", "satellites", "glaciers", "pianos",
        "libraries", "windmills", "fossils", "fireflies", "submarines",
    ]
    templates: list[tuple[str, str, Any]] = [
        (
            "Output ONLY a valid JSON object (no markdown fences) with keys 'topic' and 'fact' describing {topic}.",
            "valid_json_keys",
            ["topic", "fact"],
        ),
        (
            "Write exactly 3 bullet points (each starting with '- ') explaining why {topic} are interesting.",
            "exact_bullets",
            3,
        ),
        (
            "Explain {topic} in at most 45 words total.",
            "max_words",
            45,
        ),
        (
            "Write a short explanation of {topic} that is at least 60 words long.",
            "min_words",
            60,
        ),
        (
            "Describe {topic} and make sure your response includes the exact word 'sparkle' at least once.",
            "include_keyword",
            "sparkle",
        ),
        (
            "Explain {topic} WITHOUT ever using the word 'very' anywhere in your reply.",
            "forbid_word",
            "very",
        ),
        (
            "Give a brief fun overview of {topic} and end your response with the exact phrase: ALL DONE!",
            "ends_with",
            "ALL DONE!",
        ),
        (
            "Explain {topic} in exactly 2 sentences.",
            "exact_sentences",
            2,
        ),
    ]

    all_items: list[dict[str, Any]] = []
    idx = 0
    for topic in topics:
        for tmpl, ctype, carg in templates:
            all_items.append(
                {
                    "id": f"ifeval_{idx:03d}",
                    "prompt": tmpl.format(topic=topic),
                    "constraint_type": ctype,
                    "constraint_arg": carg,
                }
            )
            idx += 1

    rng = random.Random(seed)
    rng.shuffle(all_items)
    return all_items[:n]


def grade_ifeval_response(response: str, constraint_type: str, constraint_arg: Any) -> bool:
    """Deterministically verify whether `response` satisfies the IFEval-style synthetic constraint."""
    text = (response or "").strip()
    if not text:
        return False

    if constraint_type == "valid_json_keys":
        # Allow optional ```json ... ``` wrapper extraction ONLY if raw parse fails? Strict first:
        candidate = text
        if candidate.startswith("```"):
            candidate = re.sub(r"^```(?:json)?\s*|\s*```$", "", candidate, flags=re.S).strip()
        try:
            parsed = json.loads(candidate)
        except json.JSONDecodeError:
            return False
        return isinstance(parsed, dict) and all(k in parsed for k in constraint_arg)

    if constraint_type == "exact_bullets":
        bullets = [ln for ln in text.splitlines() if re.match(r"^\s*[-*•]\s+\S+", ln)]
        return len(bullets) == int(constraint_arg)

    if constraint_type == "max_words":
        return len(text.split()) <= int(constraint_arg)

    if constraint_type == "min_words":
        return len(text.split()) >= int(constraint_arg)

    if constraint_type == "include_keyword":
        return bool(re.search(rf"\b{re.escape(str(constraint_arg))}\b", text, flags=re.I))

    if constraint_type == "forbid_word":
        return not bool(re.search(rf"\b{re.escape(str(constraint_arg))}\b", text, flags=re.I))

    if constraint_type == "ends_with":
        return text.rstrip().endswith(str(constraint_arg))

    if constraint_type == "exact_sentences":
        sents = [s.strip() for s in re.split(r"[.!?]+(?:\s+|$)", text) if s.strip()]
        return len(sents) == int(constraint_arg)

    raise ValueError(f"Unknown IFEval-style constraint_type: {constraint_type}")
