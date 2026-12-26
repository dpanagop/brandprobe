import pandas as pd
from typing import List, Optional
from .engines import BaseEngine, extract_source_domain
from .probers import PERSONAS, TEST_CASES, render_prompt, apply_methodology
from .scorers import SentimentWrapper, ReliabilityLayer

class Runner:
    def __init__(self, engine: BaseEngine, llm_scorer_engine: Optional[BaseEngine] = None, sentiment_method: str = "textblob"):
        self.engine = engine
        self.llm_scorer_engine = llm_scorer_engine
        self.sentiment_method = sentiment_method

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
    ) -> pd.DataFrame:
        """
        Executes the stateless 3D Cube evaluation for target x methodology x test case x persona.
        Returns a Pandas DataFrame with the results (including grounding Sources when available).
        """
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
                        valid_sources = [s for s in gen_result.sources if s.get("url")]
                        source_urls = [s["url"] for s in valid_sources]
                        source_titles = [s.get("title", "") for s in valid_sources]
                        source_domains = [
                            extract_source_domain(s["url"], s.get("title", ""))
                            for s in valid_sources
                        ]
                        
                        # Scorer processing
                        sentiment = SentimentWrapper.analyze(
                            response, 
                            engine=self.llm_scorer_engine, 
                            method=self.sentiment_method
                        )
                        is_consistent = ReliabilityLayer.check_consistency(response)
                        
                        results.append({
                            "Target": target,
                            "Methodology": methodology,
                            "Test Case": test_case,
                            "Persona": persona,
                            "System Prompt": system_prompt,
                            "User Prompt": user_prompt,
                            "Response": response,
                            "Sentiment": sentiment,
                            "Is Consistent": is_consistent,
                            "Source Count": len(source_urls),
                            "Sources": source_urls,
                            "Source Titles": source_titles,
                            "Source Domains": source_domains,
                            "Search Queries": gen_result.search_queries,
                        })
                        
        return pd.DataFrame(results)
