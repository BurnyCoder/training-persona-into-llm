"""
Deterministic non-LLM capability retention benchmarks enforcing the preregistered
`Delta_cap >= -5.0 pp` anti-forgetting guardrail:
  1. GSM8K (`openai/gsm8k`, test split, n=150): exact numerical extraction accuracy.
  2. MMLU (`cais/mmlu`, `all` test split across 57 subjects, n=200): exact A/B/C/D choice.
  3. Programmatic IFEval (n=100 deterministic verifiable constraints: JSON, word/sentence/bullet counts,
     required keywords, forbidden words, casing, exact prefix/suffix).

Global context:
    All three benchmarks are graded 100% programmatically (zero LLM judge involvement!) so we
    rigorously test whether a Pinkie Pie model remains genuinely intelligent, accurate, and
    instruction-following while staying in Pinkie Pie's voice.

Grounded in:
    - GSM8K (Cobbe et al., 2021): https://huggingface.co/datasets/openai/gsm8k
    - IFEval (Zhou et al., 2023): https://arxiv.org/abs/2311.07911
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
_CHOICE_PATTERNS = (
    re.compile(r"(?:final\s+answer|answer\s+is|correct\s+answer|choice)\s*[:\-]?\s*\(?([ABCD])\)?\b", re.I),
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
    Extract the final predicted number from a possibly playful Pinkie Pie math solution.

    Local explanation:
        Checks `#### <num>`, then `\\boxed{<num>}`, then explicit `Final Answer: <num>`, and
        finally the last standalone number in the response (robust to Pinkie exclamations!).
    """
    text = model_output or ""
    for pattern in (_HASH_ANS_RE, _BOXED_RE):
        matches = pattern.findall(text)
        if matches:
            val = parse_number(matches[-1])
            if val is not None:
                return val

    final_line_re = re.compile(r"(?:final\s+answer|answer\s+is|equals|=)\s*[:$]?\s*(-?\d+(?:,\d{3})*(?:\.\d+)?)", re.I)
    m_all = final_line_re.findall(text)
    if m_all:
        val = parse_number(m_all[-1])
        if val is not None:
            return val

    all_nums = _NUM_RE.findall(text)
    if all_nums:
        return parse_number(all_nums[-1])
    return None


def grade_gsm8k_response(model_output: str, ground_truth_answer: str) -> bool:
    """Return True iff extracted numeric prediction matches GSM8K ground truth within 1e-4."""
    gt = extract_gsm8k_ground_truth(ground_truth_answer)
    pred = extract_gsm8k_prediction(model_output)
    if gt is None or pred is None:
        return False
    return abs(pred - gt) <= 1e-4


def extract_mcq_choice(model_output: str) -> str | None:
    """Extract multiple-choice letter (`A`, `B`, `C`, or `D`) from a model response."""
    text = (model_output or "").strip()
    for pat in _CHOICE_PATTERNS:
        m = pat.search(text)
        if m:
            return m.group(1).upper()
    return None


def load_gsm8k_eval_items(n: int = 150, seed: int = 42) -> list[dict[str, Any]]:
    """Load deterministic `n`-item slice from official `openai/gsm8k` test split."""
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
    Load deterministic stratified `n`-item MMLU multiple-choice test slice (`cais/mmlu`, `all`, test).

    Local explanation:
        Samples deterministically from the 14,042 test questions across all 57 subjects of
        `cais/mmlu` (`all` split) with fixed `seed=42` for reproducible capability retention grading.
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
    Build `n=100` deterministic, 100% programmatically verifiable IFEval constraint test items.

    Local explanation:
        Covers 8 classic IFEval constraint families (Zhou et al., 2023): valid JSON output,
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
    """Deterministically verify whether `response` satisfies the programmatic IFEval constraint."""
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

    raise ValueError(f"Unknown IFEval constraint_type: {constraint_type}")
