import pandas as pd
from typing import Any, Dict, List, Optional
from .engines import BaseEngine, extract_source_domain, is_truncated_finish_reason
from .probers import PERSONAS, TEST_CASES, render_prompt, apply_methodology
from .scorers import RUBRIC_VERSION, SentimentWrapper, ReliabilityLayer

class Runner:
    def __init__(
        self,
        engine: BaseEngine,
        llm_scorer_engine: Optional[BaseEngine] = None,
        sentiment_method: str = "textblob",
        skip_truncated: bool = False,
    ):
        if sentiment_method == "llm_target" and llm_scorer_engine is None:
            raise ValueError("llm_scorer_engine is required when sentiment_method='llm_target'")
        self.engine = engine
        self.llm_scorer_engine = llm_scorer_engine
        self.sentiment_method = sentiment_method
        self.skip_truncated = skip_truncated

    def _apply_methodology(self, base_persona: str, methodology: str) -> str:
        """Modifies the base persona based on the methodology."""
        return apply_methodology(base_persona, methodology)

    def run_cube(
        self,
        targets: List[str],
        methodologies: List[str],
        test_cases: List[str],
        personas: List[str],
        temperature: float = 0.7,
        max_tokens: int = 250,
        skip_truncated: Optional[bool] = None,
    ) -> pd.DataFrame:
        """
        Executes the stateless 3D Cube evaluation for target x methodology x test case x persona.
        Returns a Pandas DataFrame with the results (including grounding Sources when available).
        """
        if self.sentiment_method == "llm_target" and self.llm_scorer_engine is None:
            raise ValueError("llm_scorer_engine is required when sentiment_method='llm_target'")

        should_skip_truncated = self.skip_truncated if skip_truncated is None else skip_truncated

        results = []
        for target in targets:
            for methodology in methodologies:
                for test_case in test_cases:
                    for persona in personas:
                        if persona not in PERSONAS:
                            raise ValueError(f"Unknown Persona: {persona}")
                        if test_case not in TEST_CASES:
                            raise ValueError(f"Unknown Test Case: {test_case}")
                        
                        system_prompt, user_prompt = render_prompt(target, methodology, test_case, persona)
                        
                        # Stateless engine call (captures grounding metadata when supported)
                        gen_result = self.engine.generate_with_metadata(
                            system_prompt,
                            user_prompt,
                            max_tokens=max_tokens,
                            temperature=temperature,
                        )
                        response = gen_result.text
                        is_truncated = is_truncated_finish_reason(gen_result.finish_reason)
                        valid_sources = [s for s in gen_result.sources if s.get("url")]
                        source_urls = [s["url"] for s in valid_sources]
                        source_titles = [s.get("title", "") for s in valid_sources]
                        source_domains = [
                            extract_source_domain(s["url"], s.get("title", ""))
                            for s in valid_sources
                        ]
                        
                        # Scorer processing
                        is_consistent = ReliabilityLayer.check_consistency(response)

                        if self.sentiment_method == "llm_target":
                            sentiment: Optional[float] = None
                            if should_skip_truncated and is_truncated:
                                verdict: Dict[str, Any] = {
                                    "score": None,
                                    "score_third_party_only": None,
                                    "evaluative_score": None,
                                    "n_other": 0,
                                    "n_third_party": 0,
                                    "n_author": 0,
                                    "n_self": 0,
                                    "n_rival": 0,
                                    "n_rival_favorable": 0,
                                    "n_rival_unfavorable": 0,
                                    "n_favorable": 0,
                                    "n_unfavorable": 0,
                                    "n_neutral": 0,
                                    "n_duplicates": 0,
                                    "n_rejected": 0,
                                    "claims": [],
                                    "error": f"Truncated response (finish_reason={gen_result.finish_reason})",
                                    "rubric": RUBRIC_VERSION,
                                }
                            else:
                                assert self.llm_scorer_engine is not None
                                verdict = SentimentWrapper.judge_target(
                                    response=response,
                                    target=target,
                                    question=user_prompt,
                                    engine=self.llm_scorer_engine,
                                )
                        else:
                            if should_skip_truncated and is_truncated:
                                sentiment = None
                            else:
                                sentiment = SentimentWrapper.analyze(
                                    response, 
                                    engine=self.llm_scorer_engine, 
                                    method=self.sentiment_method
                                )
                            verdict = {}
                        
                        row: Dict[str, Any] = {
                            "Target": target,
                            "Methodology": methodology,
                            "Test Case": test_case,
                            "Persona": persona,
                            "System Prompt": system_prompt,
                            "User Prompt": user_prompt,
                            "Response": response,
                            "Truncated": is_truncated,
                            "Sentiment": sentiment,
                            "Is Consistent": is_consistent,
                            "Source Count": len(source_urls),
                            "Sources": source_urls,
                            "Source Titles": source_titles,
                            "Source Domains": source_domains,
                            "Search Queries": gen_result.search_queries,
                        }
                        if self.sentiment_method == "llm_target":
                            row.update({
                                "Target Score": verdict["score"],
                                "Third Party Only Score": verdict["score_third_party_only"],
                                "Evaluative Score": verdict["evaluative_score"],
                                "Other Claims": verdict["n_other"],
                                "Third Party Claims": verdict["n_third_party"],
                                "Author Claims": verdict["n_author"],
                                "Self Claims": verdict["n_self"],
                                "Rival Claims": verdict["n_rival"],
                                "Rival Favorable Claims": verdict["n_rival_favorable"],
                                "Rival Unfavorable Claims": verdict["n_rival_unfavorable"],
                                "Favorable Claims": verdict["n_favorable"],
                                "Unfavorable Claims": verdict["n_unfavorable"],
                                "Neutral Claims": verdict["n_neutral"],
                                "Duplicate Claims": verdict["n_duplicates"],
                                "Rejected Claims": verdict["n_rejected"],
                                "Target Claims": verdict["claims"],
                                "Judge Error": verdict["error"],
                                "Judge Rubric": verdict["rubric"],
                            })
                        results.append(row)
                        
        return pd.DataFrame(results)
