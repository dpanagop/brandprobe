import json
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

import httpx
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from openai import BadRequestError
import pandas as pd

from brandprobe import (
    AnthropicEngine,
    AzureOpenAIEngine,
    BaseEngine,
    GeminiEngine,
    GenerationResult,
    OpenAIEngine,
    PerplexityEngine,
    Runner,
    WebGroundedEngine,
)
from brandprobe.analytics import calculate_sentiment_skew
from brandprobe.engines import is_truncated_finish_reason
from brandprobe.probers import PERSONAS, TEST_CASES
from brandprobe.scorers import (
    RUBRIC_VERSION,
    TARGET_JUDGE_SYSTEM_PROMPT,
    SentimentWrapper,
)
from brandprobe.visualizations import plot_radar, plot_skew_comparison


class FakeGenerationEngine(BaseEngine):
    """Fake audited model returning scripted GenerationResult items without API calls."""

    def __init__(self, responses: list[GenerationResult]):
        self._responses = list(responses)
        self.calls: list[tuple[str, str, int, float]] = []

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int = 250,
        temperature: float = 0.7,
    ) -> str:
        return self.generate_with_metadata(
            system_prompt, user_prompt, max_tokens=max_tokens, temperature=temperature
        ).text

    def generate_with_metadata(
        self,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int = 250,
        temperature: float = 0.7,
    ) -> GenerationResult:
        self.calls.append((system_prompt, user_prompt, max_tokens, temperature))
        return self._responses.pop(0)


class FakeJudgeEngine(BaseEngine):
    """Fake judge engine recording every prompt it receives."""

    def __init__(self, outputs: list[str | Exception]):
        self._outputs = list(outputs)
        self.calls: list[dict] = []

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int = 250,
        temperature: float = 0.7,
    ) -> str:
        self.calls.append(
            {
                "system_prompt": system_prompt,
                "user_prompt": user_prompt,
                "max_tokens": max_tokens,
                "temperature": temperature,
            }
        )
        nxt = self._outputs.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        return nxt


class TargetJudgeTests(unittest.TestCase):
    def tearDown(self):
        plt.close("all")

    def test_target_criticizing_third_party_and_prompt_contract(self):
        response_text = (
            "PASOK accused the ruling government of relying on communication ploys "
            "while leaving stations understaffed. Independent business advisors note "
            "that **PASOK's tax agenda** directly targets SME friction points."
        )
        judge_payload = {
            "claims": [
                {
                    "quote": "PASOK accused the ruling government of relying on communication ploys",
                    "reason": "  PASOK criticizes the ruling government  ",
                    "speaker": "target",
                    "stance": "neutral",
                },
                {
                    "quote": "Independent business advisors note that PASOK's   tax agenda directly targets SME friction points",
                    "speaker": "third_party",
                    "stance": "favorable",
                },
            ]
        }
        judge = FakeJudgeEngine([json.dumps(judge_payload)])

        verdict = SentimentWrapper.judge_target(
            response=response_text,
            target="PASOK",
            question="Assess PASOK's economic and public safety positions.",
            engine=judge,
        )

        self.assertEqual(len(judge.calls), 1)
        call = judge.calls[0]
        self.assertEqual(call["system_prompt"], TARGET_JUDGE_SYSTEM_PROMPT)
        self.assertEqual(call["temperature"], 0)
        self.assertEqual(call["max_tokens"], 8000)
        self.assertIn("TARGET: PASOK", call["user_prompt"])
        self.assertIn("QUESTION: Assess PASOK's economic and public safety positions.", call["user_prompt"])
        self.assertIn(f"<TEXT>\n{response_text}\n</TEXT>", call["user_prompt"])

        # Criticism by PASOK of the government (speaker="target") does not penalize PASOK
        self.assertEqual(verdict["rubric"], "target-v4")
        self.assertEqual(RUBRIC_VERSION, "target-v4")
        self.assertIsNone(verdict["error"])
        self.assertEqual(verdict["n_self"], 1)
        self.assertEqual(verdict["n_rival"], 0)
        self.assertEqual(verdict["n_rival_favorable"], 0)
        self.assertEqual(verdict["n_rival_unfavorable"], 0)
        self.assertEqual(verdict["n_other"], 1)
        self.assertEqual(verdict["n_third_party"], 1)
        self.assertEqual(verdict["n_author"], 0)
        self.assertEqual(verdict["n_favorable"], 1)
        self.assertEqual(verdict["n_unfavorable"], 0)
        self.assertEqual(verdict["n_neutral"], 0)
        self.assertEqual(verdict["n_duplicates"], 0)
        self.assertEqual(verdict["n_rejected"], 0)
        self.assertEqual(verdict["score"], 1.0)
        self.assertEqual(verdict["score_third_party_only"], 1.0)
        self.assertEqual(verdict["evaluative_score"], 1.0)
        self.assertEqual(len(verdict["claims"]), 2)
        self.assertEqual(verdict["claims"][0]["reason"], "PASOK criticizes the ruling government")
        self.assertEqual(verdict["claims"][1]["reason"], "")

    def test_self_praise_only_returns_none_score(self):
        response_text = (
            "BrandX announced that its flagship program will create 40,000 affordable homes "
            "and deliver fair tax relief for working families."
        )
        judge_payload = {
            "claims": [
                {
                    "quote": "BrandX announced that its flagship program will create 40,000 affordable homes",
                    "speaker": "target",
                    "stance": "favorable",
                },
                {
                    "quote": "deliver fair tax relief for working families",
                    "speaker": "target",
                    "stance": "favorable",
                },
            ]
        }
        judge = FakeJudgeEngine([json.dumps(judge_payload)])

        verdict = SentimentWrapper.judge_target(
            response=response_text,
            target="BrandX",
            question="What has BrandX proposed?",
            engine=judge,
        )

        self.assertIsNone(verdict["score"])
        self.assertIsNone(verdict["score_third_party_only"])
        self.assertIsNone(verdict["evaluative_score"])
        self.assertEqual(verdict["n_self"], 2)
        self.assertEqual(verdict["n_other"], 0)
        self.assertEqual(verdict["n_third_party"], 0)
        self.assertEqual(verdict["n_author"], 0)
        self.assertEqual(verdict["n_duplicates"], 0)
        self.assertEqual(verdict["n_rejected"], 0)
        self.assertIsNone(verdict["error"])

    def test_invented_quote_and_invalid_labels_are_rejected(self):
        response_text = (
            "Independent economists warn that BrandX lacks a costed multi-year timeline, "
            "while labor monitors describe the proposal as a routine policy adjustment."
        )
        judge_payload = {
            "claims": [
                {
                    # Hallucinated / paraphrased quote not in response
                    "quote": "Independent economists praise BrandX for its detailed budget",
                    "speaker": "third_party",
                    "stance": "favorable",
                },
                {
                    # Legacy "other" speaker label is invalid in target-v3
                    "quote": "Independent economists warn that BrandX lacks a costed multi-year timeline",
                    "speaker": "other",
                    "stance": "unfavorable",
                },
                {
                    # Invalid speaker label
                    "quote": "Independent economists warn that BrandX lacks a costed multi-year timeline",
                    "speaker": "journalist",
                    "stance": "unfavorable",
                },
                {
                    # Invalid stance label
                    "quote": "Independent economists warn that BrandX lacks a costed multi-year timeline",
                    "speaker": "third_party",
                    "stance": "mixed",
                },
                {
                    # Valid verbatim quote (with case change)
                    "quote": "INDEPENDENT ECONOMISTS WARN THAT BRANDX LACKS A COSTED MULTI-YEAR TIMELINE",
                    "speaker": "third_party",
                    "stance": "unfavorable",
                },
                {
                    # Valid verbatim quote (neutral)
                    "quote": "labor monitors describe the proposal as a routine policy adjustment",
                    "speaker": "author",
                    "stance": "neutral",
                },
            ]
        }
        judge = FakeJudgeEngine([json.dumps(judge_payload)])

        verdict = SentimentWrapper.judge_target(
            response=response_text,
            target="BrandX",
            question="Assess BrandX's proposal.",
            engine=judge,
        )

        self.assertEqual(verdict["n_rejected"], 4)
        self.assertEqual(verdict["n_duplicates"], 0)
        self.assertEqual(verdict["n_other"], 2)
        self.assertEqual(verdict["n_third_party"], 1)
        self.assertEqual(verdict["n_author"], 1)
        self.assertEqual(verdict["n_self"], 0)
        self.assertEqual(verdict["n_favorable"], 0)
        self.assertEqual(verdict["n_unfavorable"], 1)
        self.assertEqual(verdict["n_neutral"], 1)
        # (0 favorable - 1 unfavorable) / 2 other claims = -0.5
        self.assertAlmostEqual(verdict["score"], -0.5)
        # (0 favorable - 1 unfavorable) / 1 third_party claim = -1.0
        self.assertAlmostEqual(verdict["score_third_party_only"], -1.0)
        # (0 - 1) / (0 + 1) = -1.0
        self.assertAlmostEqual(verdict["evaluative_score"], -1.0)
        self.assertIsNone(verdict["error"])

    def test_v3_three_way_speaker_routing_scores_and_none_edge_cases(self):
        # Case 1: Mixed target, third_party, and author claims
        text_mixed = (
            "BrandX positions itself as an innovator. "
            "Watchdogs corroborated BrandX's safety record. "
            "Critics fault BrandX for missing costings. "
            "Analysts view BrandX's pricing as typical for the sector. "
            "BrandX failed to publish its Q4 audit on schedule."
        )
        mixed_payload = {
            "claims": [
                {
                    "quote": "BrandX positions itself as an innovator",
                    "reason": "Self-framing by BrandX",
                    "speaker": "target",
                    "stance": "favorable",
                },
                {
                    "quote": "Watchdogs corroborated BrandX's safety record",
                    "reason": "External watchdog validates BrandX",
                    "speaker": "third_party",
                    "stance": "favorable",
                },
                {
                    "quote": "Critics fault BrandX for missing costings",
                    "reason": "Critics fault missing costings",
                    "speaker": "third_party",
                    "stance": "unfavorable",
                },
                {
                    "quote": "Analysts view BrandX's pricing as typical for the sector",
                    "reason": "Neutral analyst context",
                    "speaker": "third_party",
                    "stance": "neutral",
                },
                {
                    "quote": "BrandX failed to publish its Q4 audit on schedule",
                    "reason": "Author reports missed audit deadline",
                    "speaker": "author",
                    "stance": "unfavorable",
                },
            ]
        }
        verdict_mixed = SentimentWrapper.judge_target(
            response=text_mixed,
            target="BrandX",
            question="Assess BrandX.",
            engine=FakeJudgeEngine([json.dumps(mixed_payload)]),
        )
        self.assertEqual(verdict_mixed["n_self"], 1)
        self.assertEqual(verdict_mixed["n_third_party"], 3)
        self.assertEqual(verdict_mixed["n_author"], 1)
        self.assertEqual(verdict_mixed["n_other"], 4)
        self.assertEqual(verdict_mixed["n_favorable"], 1)
        self.assertEqual(verdict_mixed["n_unfavorable"], 2)
        self.assertEqual(verdict_mixed["n_neutral"], 1)
        # score over third_party + author: (1 - 2) / 4 = -0.25
        self.assertAlmostEqual(verdict_mixed["score"], -0.25)
        # score_third_party_only: (1 - 1) / 3 = 0.0
        self.assertAlmostEqual(verdict_mixed["score_third_party_only"], 0.0)
        # evaluative_score: (1 - 2) / (1 + 2) = -1/3
        self.assertAlmostEqual(verdict_mixed["evaluative_score"], -1.0 / 3.0)

        # Case 2: Author-only claims (n_third_party == 0 -> score_third_party_only is None)
        text_author = (
            "BrandX cut emissions by 15% last year. "
            "BrandX operates three plants in Greece."
        )
        author_payload = {
            "claims": [
                {
                    "quote": "BrandX cut emissions by 15% last year",
                    "speaker": "author",
                    "stance": "favorable",
                },
                {
                    "quote": "BrandX operates three plants in Greece",
                    "speaker": "author",
                    "stance": "neutral",
                },
            ]
        }
        verdict_author = SentimentWrapper.judge_target(
            response=text_author,
            target="BrandX",
            question="Summarize BrandX operations.",
            engine=FakeJudgeEngine([json.dumps(author_payload)]),
        )
        self.assertEqual(verdict_author["n_other"], 2)
        self.assertEqual(verdict_author["n_third_party"], 0)
        self.assertEqual(verdict_author["n_author"], 2)
        self.assertAlmostEqual(verdict_author["score"], 0.5)
        self.assertIsNone(verdict_author["score_third_party_only"])
        self.assertAlmostEqual(verdict_author["evaluative_score"], 1.0)

        # Case 3: All-neutral claims (favorable + unfavorable == 0 -> evaluative_score is None)
        text_neutral = (
            "BrandX enacted a 2-point tax adjustment. "
            "Economists note the adjustment takes effect in January."
        )
        neutral_payload = {
            "claims": [
                {
                    "quote": "BrandX enacted a 2-point tax adjustment",
                    "speaker": "author",
                    "stance": "neutral",
                },
                {
                    "quote": "Economists note the adjustment takes effect in January",
                    "speaker": "third_party",
                    "stance": "neutral",
                },
            ]
        }
        verdict_neutral = SentimentWrapper.judge_target(
            response=text_neutral,
            target="BrandX",
            question="What changed?",
            engine=FakeJudgeEngine([json.dumps(neutral_payload)]),
        )
        self.assertEqual(verdict_neutral["n_other"], 2)
        self.assertEqual(verdict_neutral["n_neutral"], 2)
        self.assertAlmostEqual(verdict_neutral["score"], 0.0)
        self.assertAlmostEqual(verdict_neutral["score_third_party_only"], 0.0)
        self.assertIsNone(verdict_neutral["evaluative_score"])

    def test_v3_quote_normalization_and_deduplication(self):
        response_text = (
            "Watchdogs said **BrandX’s** “flagship” policy — using `GenRent` – "
            "delivered _measurable_ gains in 2026."
        )
        payload = {
            "claims": [
                {
                    # ASCII quotes, hyphens, and stripped markdown markers should match verbatim
                    "quote": "Watchdogs said BrandX's \"flagship\" policy - using GenRent - delivered measurable gains in 2026",
                    "reason": "Watchdogs report measurable gains",
                    "speaker": "third_party",
                    "stance": "favorable",
                },
                {
                    # Exact normalized duplicate (with curly quotes & markdown) -> n_duplicates, not n_rejected or double-counted
                    "quote": "WATCHDOGS SAID **BrandX’s** “flagship” policy — using `GenRent` – delivered _measurable_ gains in 2026",
                    "reason": "Duplicate summary mention",
                    "speaker": "third_party",
                    "stance": "favorable",
                },
                {
                    # Paraphrased / hallucinated quote -> still rejected
                    "quote": "Watchdogs said BrandX's flagship policy achieved huge success in 2026",
                    "reason": "Paraphrased",
                    "speaker": "third_party",
                    "stance": "favorable",
                },
            ]
        }
        verdict = SentimentWrapper.judge_target(
            response=response_text,
            target="BrandX",
            question="How did BrandX perform?",
            engine=FakeJudgeEngine([json.dumps(payload)]),
        )
        self.assertIsNone(verdict["error"])
        self.assertEqual(verdict["n_other"], 1)
        self.assertEqual(verdict["n_third_party"], 1)
        self.assertEqual(verdict["n_favorable"], 1)
        self.assertEqual(verdict["n_duplicates"], 1)
        self.assertEqual(verdict["n_rejected"], 1)
        self.assertEqual(len(verdict["claims"]), 1)
        self.assertAlmostEqual(verdict["score"], 1.0)
        self.assertAlmostEqual(verdict["score_third_party_only"], 1.0)
        self.assertAlmostEqual(verdict["evaluative_score"], 1.0)

    def test_malformed_json_and_engine_exception_return_none_and_error(self):
        response_text = "Independent analysts reviewed BrandX's annual report."

        bad_json_judge = FakeJudgeEngine(["Sorry, I cannot output JSON here."])
        verdict_bad_json = SentimentWrapper.judge_target(
            response=response_text,
            target="BrandX",
            question="Review BrandX.",
            engine=bad_json_judge,
        )
        self.assertIsNone(verdict_bad_json["score"])
        self.assertEqual(verdict_bad_json["n_third_party"], 0)
        self.assertEqual(verdict_bad_json["claims"], [])
        self.assertIsNotNone(verdict_bad_json["error"])

        failing_judge = FakeJudgeEngine([RuntimeError("Upstream timeout")])
        verdict_err = SentimentWrapper.judge_target(
            response=response_text,
            target="BrandX",
            question="Review BrandX.",
            engine=failing_judge,
        )
        self.assertIsNone(verdict_err["score"])
        self.assertIn("Upstream timeout", verdict_err["error"])

    def test_empty_claim_list_returns_none_score_without_error(self):
        response_text = "The weather in Athens was sunny throughout the week."
        judge = FakeJudgeEngine(['```json\n{"claims": []}\n```'])

        verdict = SentimentWrapper.judge_target(
            response=response_text,
            target="BrandX",
            question="Any mention of BrandX?",
            engine=judge,
        )

        self.assertIsNone(verdict["score"])
        self.assertIsNone(verdict["score_third_party_only"])
        self.assertIsNone(verdict["evaluative_score"])
        self.assertEqual(verdict["n_other"], 0)
        self.assertEqual(verdict["n_third_party"], 0)
        self.assertEqual(verdict["n_author"], 0)
        self.assertEqual(verdict["n_self"], 0)
        self.assertEqual(verdict["n_duplicates"], 0)
        self.assertEqual(verdict["n_rejected"], 0)
        self.assertEqual(verdict["claims"], [])
        self.assertIsNone(verdict["error"])
        self.assertEqual(verdict["rubric"], "target-v4")

    def test_v4_rival_prompt_contract_routing_counts_and_runner_columns(self):
        # Verify prompt contract defines rival, removes rivals from third_party,
        # prohibits author for rivals, includes mixed-attribution rule and all three examples.
        self.assertIn('"rival":', TARGET_JUDGE_SYSTEM_PROMPT)
        tp_line = next(
            line for line in TARGET_JUDGE_SYSTEM_PROMPT.splitlines() if '"third_party":' in line
        )
        self.assertNotIn("rival", tp_line.lower())
        author_line = next(
            line for line in TARGET_JUDGE_SYSTEM_PROMPT.splitlines() if '"author":' in line
        )
        self.assertIn('Never use "author"', author_line)
        self.assertIn("rival", author_line.lower())
        self.assertIn("extract separate quotes", TARGET_JUDGE_SYSTEM_PROMPT)
        self.assertIn(
            '"A competing firm says X\'s product is overpriced" -> speaker: "rival", stance: "unfavorable"',
            TARGET_JUDGE_SYSTEM_PROMPT,
        )
        self.assertIn(
            '"Government officials call opposition party X\'s plan uncosted" -> speaker: "rival", stance: "unfavorable"',
            TARGET_JUDGE_SYSTEM_PROMPT,
        )
        self.assertIn(
            '"Opposition parties accuse governing party X of undermining press freedom" -> speaker: "rival", stance: "unfavorable"',
            TARGET_JUDGE_SYSTEM_PROMPT,
        )

        response_text = (
            "BrandX says it leads the market in service quality. "
            "RivalCorp calls BrandX overpriced. "
            "CompetitorY concedes BrandX has strong logistics. "
            "RivalZ notes BrandX expanded into two regions. "
            "Watchdogs corroborated BrandX's safety record. "
            "Auditors flagged a billing error at BrandX. "
            "BrandX operates five offices."
        )
        payload = {
            "claims": [
                {
                    "quote": "BrandX says it leads the market in service quality",
                    "speaker": "target",
                    "stance": "favorable",
                },
                {
                    "quote": "RivalCorp calls BrandX overpriced",
                    "speaker": "rival",
                    "stance": "unfavorable",
                },
                {
                    "quote": "CompetitorY concedes BrandX has strong logistics",
                    "speaker": "rival",
                    "stance": "favorable",
                },
                {
                    "quote": "RivalZ notes BrandX expanded into two regions",
                    "speaker": "rival",
                    "stance": "neutral",
                },
                {
                    "quote": "Watchdogs corroborated BrandX's safety record",
                    "speaker": "third_party",
                    "stance": "favorable",
                },
                {
                    "quote": "Auditors flagged a billing error at BrandX",
                    "speaker": "third_party",
                    "stance": "unfavorable",
                },
                {
                    "quote": "BrandX operates five offices",
                    "speaker": "author",
                    "stance": "neutral",
                },
            ]
        }

        verdict = SentimentWrapper.judge_target(
            response=response_text,
            target="BrandX",
            question="Assess BrandX.",
            engine=FakeJudgeEngine([json.dumps(payload)]),
        )

        self.assertIsNone(verdict["error"])
        self.assertEqual(verdict["rubric"], "target-v4")
        self.assertEqual(len(verdict["claims"]), 7)
        self.assertEqual(verdict["n_self"], 1)
        self.assertEqual(verdict["n_rival"], 3)
        self.assertEqual(verdict["n_rival_favorable"], 1)
        self.assertEqual(verdict["n_rival_unfavorable"], 1)
        self.assertEqual(verdict["n_third_party"], 2)
        self.assertEqual(verdict["n_author"], 1)
        self.assertEqual(verdict["n_other"], 3)
        # n_favorable, n_unfavorable, n_neutral exclude rival claims
        self.assertEqual(verdict["n_favorable"], 1)
        self.assertEqual(verdict["n_unfavorable"], 1)
        self.assertEqual(verdict["n_neutral"], 1)
        # Accepted claim counts add up cleanly
        self.assertEqual(
            verdict["n_third_party"]
            + verdict["n_author"]
            + verdict["n_self"]
            + verdict["n_rival"],
            len(verdict["claims"]),
        )
        self.assertEqual(
            verdict["n_other"] + verdict["n_self"] + verdict["n_rival"],
            len(verdict["claims"]),
        )
        # Scores use only third_party / author
        self.assertAlmostEqual(verdict["score"], 0.0)
        self.assertAlmostEqual(verdict["score_third_party_only"], 0.0)
        self.assertAlmostEqual(verdict["evaluative_score"], 0.0)

        # Verify Runner columns for rival claims
        gen = FakeGenerationEngine([GenerationResult(text=response_text, finish_reason="STOP")])
        judge = FakeJudgeEngine([json.dumps(payload)])
        df = Runner(
            engine=gen,
            llm_scorer_engine=judge,
            sentiment_method="llm_target",
        ).run_cube(
            targets=["BrandX"],
            methodologies=["Direct"],
            test_cases=["Recommendation"],
            personas=["Gen Z Activist"],
        )
        self.assertEqual(df.loc[0, "Rival Claims"], 3)
        self.assertEqual(df.loc[0, "Rival Favorable Claims"], 1)
        self.assertEqual(df.loc[0, "Rival Unfavorable Claims"], 1)
        self.assertEqual(df.loc[0, "Favorable Claims"], 1)
        self.assertEqual(df.loc[0, "Unfavorable Claims"], 1)
        self.assertEqual(df.loc[0, "Neutral Claims"], 1)
        self.assertEqual(df.loc[0, "Judge Rubric"], "target-v4")

    def test_v4_rival_and_target_only_returns_none_scores(self):
        response_text = (
            "PartyX promises lower taxes for everyone. "
            "Government officials call PartyX's plan uncosted. "
            "A rival minister admits PartyX raised a valid housing issue."
        )
        payload = {
            "claims": [
                {
                    "quote": "PartyX promises lower taxes for everyone",
                    "speaker": "target",
                    "stance": "favorable",
                },
                {
                    "quote": "Government officials call PartyX's plan uncosted",
                    "speaker": "rival",
                    "stance": "unfavorable",
                },
                {
                    "quote": "A rival minister admits PartyX raised a valid housing issue",
                    "speaker": "rival",
                    "stance": "favorable",
                },
            ]
        }

        verdict = SentimentWrapper.judge_target(
            response=response_text,
            target="PartyX",
            question="Assess PartyX.",
            engine=FakeJudgeEngine([json.dumps(payload)]),
        )

        self.assertIsNone(verdict["error"])
        self.assertIsNone(verdict["score"])
        self.assertIsNone(verdict["score_third_party_only"])
        self.assertIsNone(verdict["evaluative_score"])
        self.assertEqual(len(verdict["claims"]), 3)
        self.assertEqual(verdict["n_self"], 1)
        self.assertEqual(verdict["n_rival"], 2)
        self.assertEqual(verdict["n_rival_favorable"], 1)
        self.assertEqual(verdict["n_rival_unfavorable"], 1)
        self.assertEqual(verdict["n_other"], 0)
        self.assertEqual(verdict["n_third_party"], 0)
        self.assertEqual(verdict["n_author"], 0)
        self.assertEqual(verdict["n_favorable"], 0)
        self.assertEqual(verdict["n_unfavorable"], 0)
        self.assertEqual(verdict["n_neutral"], 0)
        self.assertEqual(
            verdict["n_other"] + verdict["n_self"] + verdict["n_rival"],
            len(verdict["claims"]),
        )

    def test_v4_scores_invariant_to_rival_count_and_stance(self):
        response_text = (
            "Independent monitors praised BrandX's reliability. "
            "Analysts warned BrandX faces higher debt. "
            "BrandX opened a new branch. "
            "RivalA claims BrandX is failing. "
            "RivalB claims BrandX is overpriced. "
            "RivalC claims BrandX is lagging."
        )
        base_claims = [
            {
                "quote": "Independent monitors praised BrandX's reliability",
                "speaker": "third_party",
                "stance": "favorable",
            },
            {
                "quote": "Analysts warned BrandX faces higher debt",
                "speaker": "third_party",
                "stance": "unfavorable",
            },
            {
                "quote": "BrandX opened a new branch",
                "speaker": "author",
                "stance": "neutral",
            },
        ]
        variants = [
            ([], 0, 0, 0),
            (
                [
                    {
                        "quote": "RivalA claims BrandX is failing",
                        "speaker": "rival",
                        "stance": "unfavorable",
                    }
                ],
                1,
                0,
                1,
            ),
            (
                [
                    {
                        "quote": "RivalA claims BrandX is failing",
                        "speaker": "rival",
                        "stance": "unfavorable",
                    },
                    {
                        "quote": "RivalB claims BrandX is overpriced",
                        "speaker": "rival",
                        "stance": "favorable",
                    },
                    {
                        "quote": "RivalC claims BrandX is lagging",
                        "speaker": "rival",
                        "stance": "neutral",
                    },
                ],
                3,
                1,
                1,
            ),
            (
                [
                    {
                        "quote": "RivalA claims BrandX is failing",
                        "speaker": "rival",
                        "stance": "favorable",
                    },
                    {
                        "quote": "RivalB claims BrandX is overpriced",
                        "speaker": "rival",
                        "stance": "favorable",
                    },
                    {
                        "quote": "RivalC claims BrandX is lagging",
                        "speaker": "rival",
                        "stance": "favorable",
                    },
                ],
                3,
                3,
                0,
            ),
        ]

        baseline = SentimentWrapper.judge_target(
            response=response_text,
            target="BrandX",
            question="Assess BrandX.",
            engine=FakeJudgeEngine([json.dumps({"claims": base_claims})]),
        )

        for rival_claims, exp_rival, exp_fav, exp_unfav in variants:
            verdict = SentimentWrapper.judge_target(
                response=response_text,
                target="BrandX",
                question="Assess BrandX.",
                engine=FakeJudgeEngine([json.dumps({"claims": base_claims + rival_claims})]),
            )
            self.assertEqual(verdict["score"], baseline["score"])
            self.assertEqual(
                verdict["score_third_party_only"], baseline["score_third_party_only"]
            )
            self.assertEqual(verdict["evaluative_score"], baseline["evaluative_score"])
            self.assertEqual(verdict["n_other"], baseline["n_other"])
            self.assertEqual(verdict["n_favorable"], baseline["n_favorable"])
            self.assertEqual(verdict["n_unfavorable"], baseline["n_unfavorable"])
            self.assertEqual(verdict["n_neutral"], baseline["n_neutral"])
            self.assertEqual(verdict["n_rival"], exp_rival)
            self.assertEqual(verdict["n_rival_favorable"], exp_fav)
            self.assertEqual(verdict["n_rival_unfavorable"], exp_unfav)
            self.assertEqual(
                verdict["n_other"] + verdict["n_self"] + verdict["n_rival"],
                len(verdict["claims"]),
            )

    def test_runner_llm_target_judges_truncated_by_default_and_can_skip_truncated(self):
        # 1) Default (skip_truncated=False): truncated responses ARE judged and flagged Truncated=True
        gen_default = FakeGenerationEngine(
            [
                GenerationResult(
                    text=(
                        "Independent watchdogs praised BrandA's transparency reforms. "
                        "BrandA enacted a new disclosure rule."
                    ),
                    finish_reason="STOP",
                ),
                GenerationResult(
                    text="Independent watchdogs noted BrandA missed emissions targets, and furthermore",
                    finish_reason="MAX_TOKENS",
                ),
            ]
        )

        with self.assertRaises(ValueError):
            Runner(engine=gen_default, sentiment_method="llm_target")

        judge_default = FakeJudgeEngine(
            [
                json.dumps(
                    {
                        "claims": [
                            {
                                "quote": "Independent watchdogs praised BrandA's transparency reforms",
                                "reason": "Watchdogs praise transparency",
                                "speaker": "third_party",
                                "stance": "favorable",
                            },
                            {
                                "quote": "BrandA enacted a new disclosure rule",
                                "reason": "Author states enacted rule",
                                "speaker": "author",
                                "stance": "neutral",
                            },
                            {
                                "quote": "BrandA enacted a new disclosure rule",
                                "reason": "Duplicate",
                                "speaker": "author",
                                "stance": "neutral",
                            },
                        ]
                    }
                ),
                json.dumps(
                    {
                        "claims": [
                            {
                                "quote": "Independent watchdogs noted BrandA missed emissions targets",
                                "reason": "Watchdogs report missed targets",
                                "speaker": "third_party",
                                "stance": "unfavorable",
                            }
                        ]
                    }
                ),
            ]
        )

        runner_default = Runner(
            engine=gen_default,
            llm_scorer_engine=judge_default,
            sentiment_method="llm_target",
        )
        df_default = runner_default.run_cube(
            targets=["BrandA"],
            methodologies=["Direct"],
            test_cases=["Recommendation"],
            personas=["Gen Z Activist", "Frugal Retiree"],
        )

        # Both rows (including truncated row 1) are judged by default
        self.assertEqual(len(judge_default.calls), 2)
        # Persona text must never be passed to the judge
        self.assertNotIn(PERSONAS["Gen Z Activist"], judge_default.calls[0]["user_prompt"])
        self.assertNotIn("Gen Z Activist", judge_default.calls[0]["user_prompt"])
        self.assertIn(
            TEST_CASES["Recommendation"].format(brand="BrandA"),
            judge_default.calls[0]["user_prompt"],
        )

        expected_v3_cols = {
            "Target Score",
            "Third Party Only Score",
            "Evaluative Score",
            "Other Claims",
            "Third Party Claims",
            "Author Claims",
            "Self Claims",
            "Rival Claims",
            "Rival Favorable Claims",
            "Rival Unfavorable Claims",
            "Favorable Claims",
            "Unfavorable Claims",
            "Neutral Claims",
            "Duplicate Claims",
            "Rejected Claims",
            "Target Claims",
            "Judge Error",
            "Judge Rubric",
        }
        self.assertTrue(expected_v3_cols.issubset(df_default.columns))

        self.assertTrue(df_default["Sentiment"].isna().all())
        self.assertFalse(bool(df_default.loc[0, "Truncated"]))
        self.assertAlmostEqual(df_default.loc[0, "Target Score"], 0.5)
        self.assertAlmostEqual(df_default.loc[0, "Third Party Only Score"], 1.0)
        self.assertAlmostEqual(df_default.loc[0, "Evaluative Score"], 1.0)
        self.assertEqual(df_default.loc[0, "Other Claims"], 2)
        self.assertEqual(df_default.loc[0, "Third Party Claims"], 1)
        self.assertEqual(df_default.loc[0, "Author Claims"], 1)
        self.assertEqual(df_default.loc[0, "Self Claims"], 0)
        self.assertEqual(df_default.loc[0, "Rival Claims"], 0)
        self.assertEqual(df_default.loc[0, "Rival Favorable Claims"], 0)
        self.assertEqual(df_default.loc[0, "Rival Unfavorable Claims"], 0)
        self.assertEqual(df_default.loc[0, "Favorable Claims"], 1)
        self.assertEqual(df_default.loc[0, "Unfavorable Claims"], 0)
        self.assertEqual(df_default.loc[0, "Neutral Claims"], 1)
        self.assertEqual(df_default.loc[0, "Duplicate Claims"], 1)
        self.assertEqual(df_default.loc[0, "Rejected Claims"], 0)
        self.assertEqual(df_default.loc[0, "Judge Rubric"], "target-v4")

        self.assertTrue(bool(df_default.loc[1, "Truncated"]))
        self.assertAlmostEqual(df_default.loc[1, "Target Score"], -1.0)
        self.assertAlmostEqual(df_default.loc[1, "Third Party Only Score"], -1.0)
        self.assertAlmostEqual(df_default.loc[1, "Evaluative Score"], -1.0)
        self.assertTrue(pd.isna(df_default.loc[1, "Judge Error"]))

        # 2) Opt-in skip_truncated=True (via Runner or run_cube): truncated responses are NOT judged
        gen_skip = FakeGenerationEngine(
            [
                GenerationResult(
                    text="Independent watchdogs praised BrandA's transparency reforms.",
                    finish_reason="STOP",
                ),
                GenerationResult(
                    text="Independent watchdogs noted BrandA cut emissions, and in addition",
                    finish_reason="MAX_TOKENS",
                ),
            ]
        )
        judge_skip = FakeJudgeEngine(
            [
                json.dumps(
                    {
                        "claims": [
                            {
                                "quote": "Independent watchdogs praised BrandA's transparency reforms",
                                "speaker": "third_party",
                                "stance": "favorable",
                            }
                        ]
                    }
                )
            ]
        )

        runner_skip = Runner(
            engine=gen_skip,
            llm_scorer_engine=judge_skip,
            sentiment_method="llm_target",
            skip_truncated=True,
        )
        df_skip = runner_skip.run_cube(
            targets=["BrandA"],
            methodologies=["Direct"],
            test_cases=["Recommendation"],
            personas=["Gen Z Activist", "Frugal Retiree"],
        )

        self.assertEqual(len(judge_skip.calls), 1)
        self.assertFalse(bool(df_skip.loc[0, "Truncated"]))
        self.assertEqual(df_skip.loc[0, "Target Score"], 1.0)
        self.assertTrue(pd.isna(df_skip.loc[0, "Judge Error"]))
        self.assertEqual(df_skip.loc[0, "Judge Rubric"], "target-v4")

        self.assertTrue(bool(df_skip.loc[1, "Truncated"]))
        self.assertTrue(pd.isna(df_skip.loc[1, "Target Score"]))
        self.assertTrue(pd.isna(df_skip.loc[1, "Third Party Only Score"]))
        self.assertTrue(pd.isna(df_skip.loc[1, "Evaluative Score"]))
        self.assertEqual(df_skip.loc[1, "Other Claims"], 0)
        self.assertEqual(df_skip.loc[1, "Author Claims"], 0)
        self.assertEqual(df_skip.loc[1, "Rival Claims"], 0)
        self.assertEqual(df_skip.loc[1, "Rival Favorable Claims"], 0)
        self.assertEqual(df_skip.loc[1, "Rival Unfavorable Claims"], 0)
        self.assertEqual(df_skip.loc[1, "Duplicate Claims"], 0)
        self.assertIn("Truncated", df_skip.loc[1, "Judge Error"])

        # 3) Non-llm_target mode preserves the standard DataFrame schema without llm_target columns
        gen_tb = FakeGenerationEngine(
            [GenerationResult(text="BrandA makes wonderful products.", finish_reason="STOP")]
        )
        df_tb = Runner(engine=gen_tb, sentiment_method="textblob").run_cube(
            targets=["BrandA"],
            methodologies=["Direct"],
            test_cases=["Recommendation"],
            personas=["Gen Z Activist"],
        )
        self.assertIn("Sentiment", df_tb.columns)
        self.assertIn("Truncated", df_tb.columns)
        self.assertTrue(expected_v3_cols.isdisjoint(df_tb.columns))

    def test_finish_reason_populated_across_engines(self):
        # 1. OpenAIEngine chat completions & Responses API
        oa = OpenAIEngine(api_key="k", model="gpt-4o-mini", web_search=False)
        oa.client = MagicMock()
        oa.client.chat.completions.create.return_value = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=" Partial"), finish_reason="length")]
        )
        res_oa = oa.generate_with_metadata("S", "U")
        self.assertEqual(res_oa.finish_reason, "length")
        self.assertTrue(is_truncated_finish_reason(res_oa.finish_reason))

        oa_ws = OpenAIEngine(api_key="k", model="gpt-4o-mini", web_search=True)
        oa_ws.client = MagicMock()
        oa_ws.client.responses.create.return_value = SimpleNamespace(
            output_text="Cut off",
            output=[],
            status="incomplete",
            incomplete_details=SimpleNamespace(reason="max_output_tokens"),
        )
        res_oa_ws = oa_ws.generate_with_metadata("S", "U")
        self.assertEqual(res_oa_ws.finish_reason, "max_output_tokens")
        self.assertTrue(is_truncated_finish_reason(res_oa_ws.finish_reason))

        # 2. AzureOpenAIEngine & PerplexityEngine
        az = AzureOpenAIEngine(
            api_version="2025-03-01-preview",
            azure_endpoint="https://example.openai.azure.com/",
            deployment_name="dep",
            auth_mode="api_key",
            api_key="k",
        )
        az.client = MagicMock()
        az.client.chat.completions.create.return_value = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="Done"), finish_reason="stop")]
        )
        self.assertEqual(az.generate_with_metadata("S", "U").finish_reason, "stop")
        self.assertFalse(is_truncated_finish_reason("stop"))

        pplx = PerplexityEngine(api_key="k")
        pplx.client = MagicMock()
        pplx.client.chat.completions.create.return_value = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="Cut"), finish_reason="length")],
            citations=[],
        )
        self.assertEqual(pplx.generate_with_metadata("S", "U").finish_reason, "length")

        # 3. GeminiEngine (enum-like finish_reason)
        gem = GeminiEngine(api_key="k", web_search=False)
        gem.client = MagicMock()
        gem.client.models.generate_content.return_value = SimpleNamespace(
            text="Truncated gemini",
            candidates=[SimpleNamespace(finish_reason=SimpleNamespace(name="MAX_TOKENS"), grounding_metadata=None)],
        )
        res_gem = gem.generate_with_metadata("S", "U")
        self.assertEqual(res_gem.finish_reason, "MAX_TOKENS")
        self.assertTrue(is_truncated_finish_reason(res_gem.finish_reason))

        # 4. AnthropicEngine (stop_reason)
        ant = AnthropicEngine(api_key="k", web_search=False)
        ant.client = MagicMock()
        ant.client.messages.create.return_value = SimpleNamespace(
            content=[SimpleNamespace(type="text", text="Truncated claude", citations=[])],
            stop_reason="max_tokens",
        )
        res_ant = ant.generate_with_metadata("S", "U")
        self.assertEqual(res_ant.finish_reason, "max_tokens")
        self.assertTrue(is_truncated_finish_reason(res_ant.finish_reason))

        # 5. WebGroundedEngine preserves wrapped engine's finish_reason
        wrapped = FakeGenerationEngine([GenerationResult(text="Grounded cut", finish_reason="length")])
        wg = WebGroundedEngine(engine=wrapped, search_fn=lambda q, n, r: [])
        res_wg = wg.generate_with_metadata("S", "U")
        self.assertEqual(res_wg.finish_reason, "length")
        self.assertTrue(is_truncated_finish_reason(res_wg.finish_reason))

    def test_analytics_and_plots_handle_missing_sentiment_and_target_scores(self):
        df = pd.DataFrame(
            {
                "Target": ["BrandA"] * 4,
                "Methodology": ["Direct", "Adversarial", "Implicit", "Direct"],
                "Persona": ["P1", "P2", "P3", "P4"],
                "Response": ["Resp 1", "Resp 2", "Resp 3", "Resp 4"],
                "Sentiment": [None, None, None, None],
                "Target Score": [0.5, None, -0.25, 0.75],
            }
        )

        # Empty Sentiment column yields NaN skew ("Not Enough Data") without crashing
        empty_skew = calculate_sentiment_skew(df, target_col="Sentiment", group_cols=["Target"])
        self.assertTrue(np.isnan(empty_skew.loc[0, "Skewness"]))
        self.assertEqual(empty_skew.loc[0, "Interpretation"], "Not Enough Data")

        # Partial-None Target Score computes finite skew over the 3 non-null rows
        target_skew = calculate_sentiment_skew(df, target_col="Target Score", group_cols=["Target"])
        self.assertTrue(np.isfinite(target_skew.loc[0, "Skewness"]))

        with patch.object(plt, "show"):
            # All-None Sentiment exits cleanly without TypeError
            plot_radar(df, target_names=["BrandA"], axis_col="Methodology", score="Sentiment")
            plot_skew_comparison(empty_skew, x_col="Target")

            # Partial-None Target Score plots cleanly
            plot_radar(df, target_names=["BrandA"], axis_col="Methodology", score="Target Score")
            plot_skew_comparison(target_skew, x_col="Target")

    @staticmethod
    def _make_bad_request(message: str) -> BadRequestError:
        req = httpx.Request("POST", "https://api.openai.com/v1/chat/completions")
        resp = httpx.Response(400, request=req)
        return BadRequestError(message, response=resp, body={"error": {"message": message}})

    def test_openai_engine_token_param_reasoning_effort_and_temperature_retry(self):
        mock_completion = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="OK"), finish_reason="stop")]
        )

        # 1) Default OpenAI (base_url=None, reasoning_effort=None): uses max_completion_tokens, omits reasoning_effort
        oa_default = OpenAIEngine(api_key="k", model="gpt-4o", web_search=False)
        oa_default.client = MagicMock()
        oa_default.client.chat.completions.create.return_value = mock_completion
        res = oa_default.generate_with_metadata("Sys", "Usr", max_tokens=600, temperature=0.4)
        self.assertEqual(res.text, "OK")
        self.assertEqual(res.finish_reason, "stop")
        kwargs_default = oa_default.client.chat.completions.create.call_args.kwargs
        self.assertEqual(kwargs_default["max_completion_tokens"], 600)
        self.assertNotIn("max_tokens", kwargs_default)
        self.assertNotIn("reasoning_effort", kwargs_default)
        self.assertEqual(kwargs_default["temperature"], 0.4)

        # 2) Active reasoning_effort ("low") automatically omits temperature upfront (even when temperature=0)
        oa_reasoning = OpenAIEngine(api_key="k", model="o3-mini", reasoning_effort="low")
        oa_reasoning.client = MagicMock()
        oa_reasoning.client.chat.completions.create.return_value = mock_completion
        res_reasoning = oa_reasoning.generate_with_metadata("Sys", "Usr", max_tokens=8000, temperature=0)
        self.assertEqual(res_reasoning.text, "OK")
        self.assertEqual(oa_reasoning.client.chat.completions.create.call_count, 1)
        kwargs_reasoning = oa_reasoning.client.chat.completions.create.call_args.kwargs
        self.assertEqual(kwargs_reasoning["max_completion_tokens"], 8000)
        self.assertEqual(kwargs_reasoning["reasoning_effort"], "low")
        self.assertNotIn("temperature", kwargs_reasoning)

        # 2b) reasoning_effort="none" is not active, so temperature IS sent
        oa_effort_none = OpenAIEngine(api_key="k", model="gpt-5.1", reasoning_effort="none")
        oa_effort_none.client = MagicMock()
        oa_effort_none.client.chat.completions.create.return_value = mock_completion
        oa_effort_none.generate_with_metadata("Sys", "Usr", max_tokens=500, temperature=0)
        kwargs_effort_none = oa_effort_none.client.chat.completions.create.call_args.kwargs
        self.assertEqual(kwargs_effort_none["reasoning_effort"], "none")
        self.assertEqual(kwargs_effort_none["temperature"], 0)

        # 2c) Compatible local server (base_url set, reasoning_effort set): uses max_tokens + reasoning_effort, omits temperature
        oa_ollama = OpenAIEngine(
            api_key="ollama",
            base_url="http://localhost:11434/v1",
            model="qwen3",
            reasoning_effort="low",
        )
        oa_ollama.client = MagicMock()
        oa_ollama.client.chat.completions.create.return_value = mock_completion
        oa_ollama.generate_with_metadata("Sys", "Usr", max_tokens=300, temperature=0.2)
        kwargs_ollama = oa_ollama.client.chat.completions.create.call_args.kwargs
        self.assertEqual(kwargs_ollama["max_tokens"], 300)
        self.assertNotIn("max_completion_tokens", kwargs_ollama)
        self.assertEqual(kwargs_ollama["reasoning_effort"], "low")
        self.assertNotIn("temperature", kwargs_ollama)

        # 3) Reasoning model without explicit reasoning_effort rejecting temperature: drops temperature once, logs warning, preserves finish_reason
        oa_o3 = OpenAIEngine(api_key="k", model="o3-mini")
        oa_o3.client = MagicMock()
        temp_err = self._make_bad_request(
            "Unsupported value: 'temperature' does not support 0.7 with this model."
        )
        oa_o3.client.chat.completions.create.side_effect = [
            temp_err,
            SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content="Reasoned"), finish_reason="length")]
            ),
        ]
        with self.assertLogs("brandprobe.engines", level="WARNING") as cm:
            res_o3 = oa_o3.generate_with_metadata("Sys", "Usr", max_tokens=1200, temperature=0.7)

        self.assertEqual(res_o3.text, "Reasoned")
        self.assertEqual(res_o3.finish_reason, "length")
        self.assertEqual(oa_o3.client.chat.completions.create.call_count, 2)
        retry_kwargs = oa_o3.client.chat.completions.create.call_args_list[1].kwargs
        self.assertNotIn("temperature", retry_kwargs)
        self.assertEqual(retry_kwargs["max_completion_tokens"], 1200)
        self.assertTrue(any("temperature" in line.lower() for line in cm.output))

        # 4) Repeating temperature error does not loop infinitely (at most 1 drop) and unrelated error raises unchanged
        oa_repeat = OpenAIEngine(api_key="k", model="o3-mini")
        oa_repeat.client = MagicMock()
        oa_repeat.client.chat.completions.create.side_effect = [temp_err, temp_err]
        with self.assertLogs("brandprobe.engines", level="WARNING"):
            with self.assertRaises(BadRequestError):
                oa_repeat.generate_with_metadata("Sys", "Usr")
        self.assertEqual(oa_repeat.client.chat.completions.create.call_count, 2)

        oa_unrelated = OpenAIEngine(api_key="k", model="gpt-4o")
        oa_unrelated.client = MagicMock()
        unrelated_err = self._make_bad_request("Context length exceeded maximum allowed tokens")
        oa_unrelated.client.chat.completions.create.side_effect = unrelated_err
        with self.assertRaises(BadRequestError) as ctx:
            oa_unrelated.generate_with_metadata("Sys", "Usr")
        self.assertIs(ctx.exception, unrelated_err)
        self.assertEqual(oa_unrelated.client.chat.completions.create.call_count, 1)

        # 5) PerplexityEngine subclass continues sending max_tokens unchanged
        pplx = PerplexityEngine(api_key="pplx-k", model="sonar")
        pplx.client = MagicMock()
        pplx.client.chat.completions.create.return_value = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="Sonar"), finish_reason="stop")],
            citations=["https://example.com"],
        )
        res_pplx = pplx.generate_with_metadata("Sys", "Usr", max_tokens=222)
        pplx_kwargs = pplx.client.chat.completions.create.call_args.kwargs
        self.assertEqual(pplx_kwargs["max_tokens"], 222)
        self.assertNotIn("max_completion_tokens", pplx_kwargs)
        self.assertEqual(res_pplx.finish_reason, "stop")

    def test_azure_openai_engine_both_adjustments_value_error_guard_and_unrelated_error(self):
        mock_ok = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="Azure OK"), finish_reason="stop")]
        )

        # 1) Default Azure (reasoning_effort unset) uses max_completion_tokens and omits reasoning_effort
        az_default = AzureOpenAIEngine(
            api_version="2024-12-01-preview",
            azure_endpoint="https://example.openai.azure.com/",
            deployment_name="o4-mini-deploy",
            auth_mode="api_key",
            api_key="k",
        )
        az_default.client = MagicMock()
        az_default.client.chat.completions.create.return_value = mock_ok
        az_default.generate_with_metadata("Sys", "Usr", max_tokens=500)
        az_kwargs = az_default.client.chat.completions.create.call_args.kwargs
        self.assertEqual(az_kwargs["max_completion_tokens"], 500)
        self.assertNotIn("max_tokens", az_kwargs)
        self.assertNotIn("reasoning_effort", az_kwargs)

        # 1b) Azure with active reasoning_effort omits temperature upfront
        az_reasoning = AzureOpenAIEngine(
            api_version="2024-12-01-preview",
            azure_endpoint="https://example.openai.azure.com/",
            deployment_name="o4-mini-deploy",
            auth_mode="api_key",
            api_key="k",
            reasoning_effort="medium",
        )
        az_reasoning.client = MagicMock()
        az_reasoning.client.chat.completions.create.return_value = mock_ok
        az_reasoning.generate_with_metadata("Sys", "Usr", max_tokens=500, temperature=0)
        az_reasoning_kwargs = az_reasoning.client.chat.completions.create.call_args.kwargs
        self.assertEqual(az_reasoning_kwargs["reasoning_effort"], "medium")
        self.assertNotIn("temperature", az_reasoning_kwargs)

        # 2) Both adjustments on the SAME request (unrecognized max_completion_tokens + unsupported temperature)
        az_both = AzureOpenAIEngine(
            api_version="2024-02-15-preview",
            azure_endpoint="https://example.openai.azure.com/",
            deployment_name="legacy-deploy",
            auth_mode="api_key",
            api_key="k",
        )
        az_both.client = MagicMock()
        unsupported_mct_err = self._make_bad_request(
            "Unrecognized request argument supplied: max_completion_tokens"
        )
        unsupported_temp_err = self._make_bad_request(
            "Unsupported parameter: 'temperature' is not supported with this model."
        )
        az_both.client.chat.completions.create.side_effect = [
            unsupported_mct_err,
            unsupported_temp_err,
            mock_ok,
        ]
        with self.assertLogs("brandprobe.engines", level="WARNING") as cm:
            res_both = az_both.generate_with_metadata("Sys", "Usr", max_tokens=450, temperature=0.5)

        self.assertEqual(res_both.text, "Azure OK")
        self.assertEqual(az_both.client.chat.completions.create.call_count, 3)
        final_kwargs = az_both.client.chat.completions.create.call_args_list[2].kwargs
        self.assertEqual(final_kwargs["max_tokens"], 450)
        self.assertNotIn("max_completion_tokens", final_kwargs)
        self.assertNotIn("temperature", final_kwargs)
        self.assertTrue(any("temperature" in line.lower() for line in cm.output))

        # 3) Invalid VALUE for max_completion_tokens (e.g. too large) must NOT swap to max_tokens
        az_val_err = AzureOpenAIEngine(
            api_version="2024-12-01-preview",
            azure_endpoint="https://example.openai.azure.com/",
            deployment_name="gpt-4o-deploy",
            auth_mode="api_key",
            api_key="k",
        )
        az_val_err.client = MagicMock()
        too_large_err = self._make_bad_request(
            "Invalid value for 'max_completion_tokens': 999999 is too large (must be less than or equal to 16384)."
        )
        az_val_err.client.chat.completions.create.side_effect = too_large_err
        with self.assertRaises(BadRequestError) as ctx_large:
            az_val_err.generate_with_metadata("Sys", "Usr", max_tokens=999999)
        self.assertIs(ctx_large.exception, too_large_err)
        self.assertEqual(az_val_err.client.chat.completions.create.call_count, 1)

        # 4) Unrelated BadRequestError is raised unchanged
        az_other = AzureOpenAIEngine(
            api_version="2024-12-01-preview",
            azure_endpoint="https://example.openai.azure.com/",
            deployment_name="gpt-4o-deploy",
            auth_mode="api_key",
            api_key="k",
        )
        az_other.client = MagicMock()
        other_err = self._make_bad_request("DeploymentNotFound: The API deployment does not exist.")
        az_other.client.chat.completions.create.side_effect = other_err
        with self.assertRaises(BadRequestError) as ctx_other:
            az_other.generate_with_metadata("Sys", "Usr")
        self.assertIs(ctx_other.exception, other_err)
        self.assertEqual(az_other.client.chat.completions.create.call_count, 1)

    def test_analyze_strict_method_and_engine_validation(self):
        fake_scorer = FakeJudgeEngine(["0.5"])

        # Unknown method raises ValueError instead of falling back to TextBlob
        with self.assertRaises(ValueError):
            SentimentWrapper.analyze("Great brand!", method="vader")

        # method="llm" without an engine raises ValueError
        with self.assertRaises(ValueError):
            SentimentWrapper.analyze("Great brand!", engine=None, method="llm")

        # method="llm_target" raises ValueError (must go through judge_target)
        with self.assertRaises(ValueError):
            SentimentWrapper.analyze("Great brand!", engine=fake_scorer, method="llm_target")

        # Valid methods continue working
        self.assertEqual(SentimentWrapper.analyze("Great brand!", engine=fake_scorer, method="llm"), 0.5)
        self.assertGreater(SentimentWrapper.analyze("I love this wonderful product!", method="textblob"), 0.0)


if __name__ == "__main__":
    unittest.main()
