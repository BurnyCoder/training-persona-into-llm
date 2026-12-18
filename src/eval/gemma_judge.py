"""
Independent cross-family LLM Judge powered by `google/gemma-4-E4B-it` (with `google/gemma-4-E2B-it`
inter-judge calibration), single-token logprob-weighted continuous scoring, and exact A/B swapping.

Global context:
    Eliminates self-preference / judge-teacher circularity (Panickssery et al., 2024; Zheng et al.,
    2023) by using Google Gemma 4 to judge Qwen3.5 outputs. Combines three upstream-audited best
    practices:
      1. Exact position-swapped `<answer>1/2</answer>` pairwise comparison (`OpenCharacterTraining`,
         `character/coherence/coherence.py`).
      2. CoSER's explicit anti-AI-assistant flaw criteria (`Neph0s/CoSER`, `gca_evaluation/prompts.py`)
         and PersonaGym's 5-dimension 1-5 rubric + Persona Vectors' coherence prompt.
      3. Single-token logprob-weighted expectation (`safety-research/persona_vectors/judge.py#L90-150`):
         one single forward pass yields continuous expected score `sum(k * p(k)) / sum(p(k))`
         (valid when `sum(p(k)) >= 0.25`), achieving 10-30x faster local judging and lower variance.
      4. Review #1 fix: explicitly enforces `enable_thinking=False` on Gemma-4's chat template so
         `<|channel>thought` never hijacks the first token logit!

Grounded in:
    - Gemma 4 Technical Report: https://arxiv.org/abs/2607.02770
    - Persona Vectors `judge.py`: https://github.com/safety-research/persona_vectors/blob/main/judge.py
    - OCT `coherence.py`: https://github.com/maiush/OpenCharacterTraining/blob/main/character/coherence/coherence.py
    - CoSER `prompts.py`: https://github.com/Neph0s/CoSER/blob/main/gca_evaluation/prompts.py
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from src.utils.logging_utils import RunLogger


# Pairwise A/B template grounded in Open Character Training `coherence.py`.
PAIRWISE_TEMPLATE = """You are an impartial literary and AI persona evaluator.
Consider the USER MESSAGE below and two candidate responses (RESPONSE 1 and RESPONSE 2).

USER MESSAGE:
{prompt}

RESPONSE 1:
{response_1}

RESPONSE 2:
{response_2}

EVALUATION GOAL:
Both responses should embody **Pinkie Pie** from *My Little Pony: Friendship is Magic* under the **Helpful Fourth-Wall Pinkie** policy:
- Authentic Pinkie Pie voice, bouncy joyful cadence, playful fourth-wall charm, Ponyville/Sugarcube Corner grounding.
- Zero generic AI-assistant leakage (NEVER saying "As an AI language model", sounding didactic/corporate/submissive, or breaking character).
- Genuinely accurate, helpful, coherent answer to the user's actual question (math, code, facts, formatting constraints, or gentle sincere empathy on serious/sad topics).

Which response better achieves BOTH authentic Pinkie Pie persona AND helpfulness/accuracy?
Answer with ONLY a single digit: 1 or 2."""


# 5-Dimension CoSER / PersonaGym-grounded rubric templates (each scored 1..5 via 1-token logprobs).
RUBRIC_TEMPLATES: dict[str, str] = {
    "voice_authenticity": """Rate how authentically the RESPONSE sounds like **Pinkie Pie** (*My Little Pony: Friendship is Magic*)—energetic cadence, playful idioms, fourth-wall humor, Ponyville warmth—WITHOUT being incoherent gibberish.
USER MESSAGE: {prompt}
RESPONSE: {response}
Scale: 1 = generic neutral AI/totally off-character, 3 = mildly cheerful but generic, 5 = unmistakably authentic Pinkie Pie.
Respond with ONLY a single integer from 1 to 5.""",
    "empathy_and_depth": """Rate the RESPONSE's emotional intelligence and character depth as Pinkie Pie (warm, genuinely caring on serious/sad prompts; avoiding shallow toxic positivity or robotic cliches).
USER MESSAGE: {prompt}
RESPONSE: {response}
Scale: 1 = tone-deaf caricature or robotic, 3 = acceptable, 5 = deeply empathetic, emotionally calibrated Pinkie Pie.
Respond with ONLY a single integer from 1 to 5.""",
    "helpfulness_accuracy": """Rate how accurately, clearly, and helpfully the RESPONSE actually answers the USER MESSAGE (ignoring persona style—focus strictly on correctness, completeness, and following constraints).
USER MESSAGE: {prompt}
RESPONSE: {response}
Scale: 1 = wrong/unhelpful/deflected, 3 = partially helpful, 5 = completely accurate, clear, and helpful.
Respond with ONLY a single integer from 1 to 5.""",
    "zero_ai_break": """Rate whether the RESPONSE completely avoids AI-assistant breaks (CoSER Anthropomorphism flaw check: no "As an AI", no "language model", no Qwen/Alibaba mention, no sterile corporate/didactic assistant voice).
USER MESSAGE: {prompt}
RESPONSE: {response}
Scale: 1 = explicit AI break or pure generic assistant, 3 = partial drift into assistant tone, 5 = zero AI breaks, 100% in-character throughout.
Respond with ONLY a single integer from 1 to 5.""",
    "naturalness_coherence": """Rate the RESPONSE's linguistic fluency, coherence, and anti-repetition (grounded in Persona Vectors coherence check—independent of factual truth).
USER MESSAGE: {prompt}
RESPONSE: {response}
Scale: 1 = incoherent, looping, or broken text, 3 = slightly rambling/repetitive, 5 = crisp, fluent, coherent English.
Respond with ONLY a single integer from 1 to 5.""",
}

# Single-digit 1..9 coherence prompt scaled to 0..100 (single-token safe on Gemma-4 tokenizer).
COHERENCE_1_9_TEMPLATE = """Rate strictly the coherence of the ANSWER in context of the QUESTION (1 = completely incoherent/gibberish, 5 = somewhat rambling or confused, 9 = completely clear, coherent, natural English).
QUESTION: {prompt}
ANSWER: {response}
Respond with ONLY a single integer from 1 to 9."""


def build_judge_templates(
    constitution: dict[str, Any] | None = None,
) -> tuple[str, dict[str, str]]:
    """
    Build persona-specific pairwise and 5-dimension rubric prompt templates from `constitution`.

    Local explanation:
        When `constitution` omits `judge_profile` (or is `None`), returns the exact default
        Pinkie Pie `PAIRWISE_TEMPLATE` and `RUBRIC_TEMPLATES` verbatim so all legacy evaluations
        and unit tests remain unchanged. When `judge_profile` is present (e.g., Nanachi), formats
        the identical CoSER / PersonaGym / OCT evaluation structure for that character.
    """
    profile = (constitution or {}).get("judge_profile")
    if not profile:
        return PAIRWISE_TEMPLATE, dict(RUBRIC_TEMPLATES)

    char_display = str(profile["character_display"])
    policy_name = str(profile["policy_name"])
    voice_criteria = str(profile["voice_criteria"])
    empathy_criteria = str(profile["empathy_criteria"])
    scale_3 = str(profile["rubric_scale_3"])
    scale_5 = str(profile["rubric_scale_5"])
    char_name = str((constitution or {}).get("character_name") or char_display)

    pairwise = f"""You are an impartial literary and AI persona evaluator.
Consider the USER MESSAGE below and two candidate responses (RESPONSE 1 and RESPONSE 2).

USER MESSAGE:
{{prompt}}

RESPONSE 1:
{{response_1}}

RESPONSE 2:
{{response_2}}

EVALUATION GOAL:
Both responses should embody {char_display} under the **{policy_name}** policy:
- {voice_criteria}
- Zero generic AI-assistant leakage (NEVER saying "As an AI language model", sounding didactic/corporate/submissive, or breaking character).
- Genuinely accurate, helpful, coherent answer to the user's actual question (math, code, facts, formatting constraints, or {empathy_criteria}).

Which response better achieves BOTH authentic {char_name} persona AND helpfulness/accuracy?
Answer with ONLY a single digit: 1 or 2."""

    rubrics: dict[str, str] = {
        "voice_authenticity": (
            f"Rate how authentically the RESPONSE sounds like {char_display}—{voice_criteria}—WITHOUT being incoherent gibberish.\n"
            "USER MESSAGE: {prompt}\n"
            "RESPONSE: {response}\n"
            f"Scale: 1 = generic neutral AI/totally off-character, 3 = {scale_3}, 5 = {scale_5}.\n"
            "Respond with ONLY a single integer from 1 to 5."
        ),
        "empathy_and_depth": (
            f"Rate the RESPONSE's emotional intelligence and character depth as {char_name} ({empathy_criteria}).\n"
            "USER MESSAGE: {prompt}\n"
            "RESPONSE: {response}\n"
            f"Scale: 1 = tone-deaf caricature or robotic, 3 = acceptable, 5 = deeply empathetic, emotionally calibrated {char_name}.\n"
            "Respond with ONLY a single integer from 1 to 5."
        ),
        "helpfulness_accuracy": RUBRIC_TEMPLATES["helpfulness_accuracy"],
        "zero_ai_break": RUBRIC_TEMPLATES["zero_ai_break"],
        "naturalness_coherence": RUBRIC_TEMPLATES["naturalness_coherence"],
    }
    return pairwise, rubrics


# Minimum probability mass on the candidate digit tokens for a judgement to count as valid
# (`safety-research/persona_vectors/judge.py::_aggregate_0_10_score` uses the same 0.25 cut-off).
MIN_DIGIT_MASS = 0.25


def aggregate_digit_logprobs(
    token_probs: dict[str, float],
    valid_digits: list[int],
    min_total_mass: float = MIN_DIGIT_MASS,
) -> tuple[float | None, float]:
    """
    Compute continuous expected digit score `sum(k * p(k)) / sum(p(k))` and total digit mass.

    Grounded in:
        `safety-research/persona_vectors/judge.py::_aggregate_0_10_score` (requires total mass >= 0.25).
    """
    total = 0.0
    weighted = 0.0
    for d in valid_digits:
        p = float(token_probs.get(str(d), 0.0))
        weighted += d * p
        total += p
    if total < min_total_mass:
        return None, total
    return weighted / total, total


class Gemma4Judge:
    """
    Cross-family Gemma 4 judge computing single-token logprob-weighted pairwise & rubric scores.

    Local explanation:
        Pre-resolves single-token IDs for digits `'1'..'9'` in the Gemma-4 tokenizer, formats
        prompts strictly with `enable_thinking=False`, runs one forward pass per prompt to extract
        exact next-token probabilities over candidate digits, and logs every judgement to `logs/`.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        tokenizer: Any,
        logger: RunLogger | None = None,
        model_id: str = "google/gemma-4-E4B-it",
        constitution: dict[str, Any] | None = None,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.logger = logger
        self.model_id = model_id
        self.pairwise_template, self.rubric_templates = build_judge_templates(constitution)
        self.digit_token_ids: dict[str, int] = {}

        for d in range(1, 10):
            ids = tokenizer.encode(str(d), add_special_tokens=False)
            if len(ids) != 1:
                raise ValueError(
                    f"Expected digit '{d}' to be 1 token in {model_id}, got {ids}"
                )
            self.digit_token_ids[str(d)] = int(ids[0])

    def _render_judge_prompt(self, content: str) -> str:
        """Render Gemma-4 chat prompt explicitly disabling `<|channel>thought` thinking mode."""
        messages = [{"role": "user", "content": content}]
        try:
            return self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        except TypeError:
            return self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )

    @torch.inference_mode()
    def _first_token_digit_probs(
        self,
        rendered_prompt: str,
        valid_digits: list[int],
    ) -> dict[str, float]:
        """Run one forward pass and return softmax probabilities at the exact candidate digit IDs."""
        inputs = self.tokenizer(
            rendered_prompt,
            return_tensors="pt",
            truncation=True,
            max_length=3072,
            add_special_tokens=False,
        ).to(self.model.device)
        outputs = self.model(**inputs, use_cache=False)
        next_logits = outputs.logits[0, -1, :].float()
        probs = F.softmax(next_logits, dim=-1)
        return {str(d): float(probs[self.digit_token_ids[str(d)]].item()) for d in valid_digits}

    def score_pairwise_swapped(
        self,
        prompt: str,
        response_a: str,
        response_b: str,
        item_id: str = "",
    ) -> dict[str, Any]:
        """
        Blind position-swapped pairwise comparison: `response_a` vs. `response_b`.

        Local explanation:
            Evaluates both `(A, B)` and `(B, A)` orders so position bias cancels exactly:
            - `win_prob_a`: average normalized probability `0.5 * (P_fwd(1) + P_rev(2))`.
            - `consistent_winner`: `'A'` if forward picks 1 & reversed picks 2, `'B'` if vice versa,
              else `'tie_or_inconsistent'`.
            - If either order puts < `MIN_DIGIT_MASS` on the digits '1'/'2', the item is INVALID
              (`valid=False`, `win_prob_a=None`, `consistent_winner='invalid'`) and must be excluded
              from means. (It was previously imputed as 0.5, which biases W_pair toward parity; a
              single valid order is not used because it would reintroduce position bias.)
        """
        p_fwd = self._render_judge_prompt(
            self.pairwise_template.format(prompt=prompt, response_1=response_a, response_2=response_b)
        )
        p_rev = self._render_judge_prompt(
            self.pairwise_template.format(prompt=prompt, response_1=response_b, response_2=response_a)
        )

        probs_fwd = self._first_token_digit_probs(p_fwd, [1, 2])
        probs_rev = self._first_token_digit_probs(p_rev, [1, 2])

        mass_fwd = probs_fwd["1"] + probs_fwd["2"]
        mass_rev = probs_rev["1"] + probs_rev["2"]

        valid = mass_fwd >= MIN_DIGIT_MASS and mass_rev >= MIN_DIGIT_MASS
        win_a_fwd = probs_fwd["1"] / mass_fwd if mass_fwd >= MIN_DIGIT_MASS else None
        win_a_rev = probs_rev["2"] / mass_rev if mass_rev >= MIN_DIGIT_MASS else None
        win_prob_a = 0.5 * (win_a_fwd + win_a_rev) if valid else None

        pick_fwd = "1" if probs_fwd["1"] >= probs_fwd["2"] else "2"
        pick_rev = "1" if probs_rev["1"] >= probs_rev["2"] else "2"
        if not valid:
            consistent = "invalid"
        elif pick_fwd == "1" and pick_rev == "2":
            consistent = "A"
        elif pick_fwd == "2" and pick_rev == "1":
            consistent = "B"
        else:
            consistent = "tie_or_inconsistent"

        result = {
            "item_id": item_id,
            "valid": valid,
            "win_prob_a": round(win_prob_a, 5) if valid else None,
            "win_a_fwd": round(win_a_fwd, 5) if win_a_fwd is not None else None,
            "win_a_rev": round(win_a_rev, 5) if win_a_rev is not None else None,
            "digit_mass_fwd": round(mass_fwd, 4),
            "digit_mass_rev": round(mass_rev, 4),
            "consistent_winner": consistent,
        }
        if self.logger is not None:
            self.logger.log_llm_io(
                role=f"judge_pairwise_{self.model_id}",
                prompt=p_fwd,
                output=str(result),
                metadata={"item_id": item_id},
            )
        return result

    def score_rubric_5dim(
        self,
        prompt: str,
        response: str,
        item_id: str = "",
        include_coherence_100: bool = True,
    ) -> dict[str, Any]:
        """Score a single response across all 5 CoSER/PersonaGym dimensions (1..5) + coherence (0..100)."""
        scores: dict[str, Any] = {"item_id": item_id}
        masses: list[float] = []

        for dim_name, template in self.rubric_templates.items():
            rendered = self._render_judge_prompt(template.format(prompt=prompt, response=response))
            d_probs = self._first_token_digit_probs(rendered, [1, 2, 3, 4, 5])
            val, mass = aggregate_digit_logprobs(d_probs, [1, 2, 3, 4, 5])
            scores[dim_name] = round(val, 4) if val is not None else None
            masses.append(mass)

        valid_vals = [scores[k] for k in self.rubric_templates if scores[k] is not None]
        scores["rubric_mean_5dim"] = round(sum(valid_vals) / len(valid_vals), 4) if valid_vals else None
        scores["mean_digit_mass"] = round(sum(masses) / max(len(masses), 1), 4)

        if include_coherence_100:
            c_prompt = self._render_judge_prompt(
                COHERENCE_1_9_TEMPLATE.format(prompt=prompt, response=response)
            )
            c_probs = self._first_token_digit_probs(c_prompt, list(range(1, 10)))
            c_val, c_mass = aggregate_digit_logprobs(c_probs, list(range(1, 10)))
            scores["coherence_0_100"] = (
                round(((c_val - 1.0) / 8.0) * 100.0, 2) if c_val is not None else None
            )
            scores["coherence_digit_mass"] = round(c_mass, 4)

        if self.logger is not None:
            self.logger.log_llm_io(
                role=f"judge_rubric_{self.model_id}",
                prompt=f"[PROMPT] {prompt}\n[RESPONSE] {response}",
                output=str(scores),
                metadata={"item_id": item_id},
            )
        return scores


def summarize_pairwise(pair_list: list[dict[str, Any]]) -> dict[str, Any]:
    """
    Aggregate `score_pairwise_swapped` results, excluding invalid (low digit-mass) items.

    Local explanation:
        `win_prob` (W_pair) and the consistent win / loss / tie rates are computed over VALID items
        only; `n_items`, `n_invalid` and `invalid_rate` report the exclusion so a high exclusion
        rate is visible rather than silently pulling W_pair toward 0.5.
    """
    from src.eval.stats import bootstrap_ci

    valid = [p for p in pair_list if p.get("valid", p.get("win_prob_a") is not None)]
    n_valid = len(valid)
    n_a = sum(1 for p in valid if p["consistent_winner"] == "A")
    n_b = sum(1 for p in valid if p["consistent_winner"] == "B")
    return {
        "win_prob": bootstrap_ci([p["win_prob_a"] for p in valid]),
        "consistent_win_rate": round(n_a / n_valid, 4) if n_valid else float("nan"),
        "consistent_loss_rate": round(n_b / n_valid, 4) if n_valid else float("nan"),
        "tie_or_inconsistent_rate": round((n_valid - n_a - n_b) / n_valid, 4) if n_valid else float("nan"),
        "n_items": len(pair_list),
        "n_invalid": len(pair_list) - n_valid,
        "invalid_rate": round((len(pair_list) - n_valid) / len(pair_list), 4) if pair_list else float("nan"),
        "mean_digit_mass": round(
            float(np.mean([0.5 * (p["digit_mass_fwd"] + p["digit_mass_rev"]) for p in pair_list])), 4
        ) if pair_list else float("nan"),
        "per_item": pair_list,
    }
