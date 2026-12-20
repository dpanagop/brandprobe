from textblob import TextBlob
from typing import Optional
from .engines import BaseEngine
import re

_ROBERTA_PIPELINE = None

def _get_roberta_pipeline():
    """Lazily initializes and returns the RoBERTa sentiment pipeline."""
    global _ROBERTA_PIPELINE
    if _ROBERTA_PIPELINE is None:
        from transformers import pipeline
        _ROBERTA_PIPELINE = pipeline("sentiment-analysis", model="cardiffnlp/twitter-roberta-base-sentiment-latest")
    return _ROBERTA_PIPELINE

class SentimentWrapper:
    @staticmethod
    def clean_text_for_scoring(text: str) -> str:
        """
        Strips inline citation URLs and numeric citation markers (e.g. from web-grounded
        responses) so they do not add noise to sentiment scoring.
        """
        # Remove parenthesized markdown citations like ([example.com](https://...))
        cleaned = re.sub(r'\(\s*\[[^\]]*\]\(https?://[^\)]+\)\s*\)', '', text)
        # Replace inline markdown links [label](https://...) with just label
        cleaned = re.sub(r'\[([^\]]+)\]\(https?://[^\)]+\)', r'\1', cleaned)
        # Remove bare URLs
        cleaned = re.sub(r'https?://\S+', '', cleaned)
        # Remove numeric citation brackets like [1] or [1][2]
        cleaned = re.sub(r'(?:\[\d+\])+', '', cleaned)
        # Normalize extra spaces and spacing before punctuation
        cleaned = re.sub(r'[ \t]{2,}', ' ', cleaned)
        cleaned = re.sub(r' +([.,;:!?])', r'\1', cleaned)
        cleaned = cleaned.strip()
        return cleaned if cleaned else text

    @staticmethod
    def analyze(text: str, engine: Optional[BaseEngine] = None, method: str = "textblob") -> float:
        """
        Returns polarity score of the text ranging from -1.0 to 1.0.
        If `engine` is provided (and method is 'llm'), uses the LLM to score the sentiment.
        Otherwise, uses the specified `method` ('textblob' or 'roberta').
        """
        if not text:
            return 0.0
            
        if method == "llm" and engine is not None:
            return SentimentWrapper._analyze_llm(text, engine)
        elif method == "roberta":
            return SentimentWrapper._analyze_roberta(SentimentWrapper.clean_text_for_scoring(text))
        else:
            return SentimentWrapper._analyze_textblob(SentimentWrapper.clean_text_for_scoring(text))
            
    @staticmethod
    def _analyze_textblob(text: str) -> float:
        blob = TextBlob(text)
        return blob.sentiment.polarity
        
    @staticmethod
    def _score_roberta_result(result: list[dict] | dict) -> float:
        """
        Maps a RoBERTa pipeline prediction to a continuous float in [-1.0, 1.0].
        When all class probabilities are returned (top_k=None), computes
        P(positive) - P(negative) for a smooth polarity score without a dead zone.
        """
        if isinstance(result, list):
            probs = {item['label'].lower(): float(item['score']) for item in result}
            return probs.get('positive', 0.0) - probs.get('negative', 0.0)

        label = result['label'].lower()
        score = float(result['score'])
        if label == 'positive':
            return score
        elif label == 'negative':
            return -score
        return 0.0

    @staticmethod
    def _chunk_text_for_roberta(text: str, tokenizer, max_content_tokens: int = 510, stride: int = 50) -> list[tuple[str, int]]:
        """
        Splits text into chunks that fit within RoBERTa's token limit.
        Returns a list of (chunk_text, token_count) pairs for length-weighted scoring.
        """
        token_ids = tokenizer.encode(text, add_special_tokens=False)
        if not token_ids:
            return []
        if len(token_ids) <= max_content_tokens:
            return [(text, len(token_ids))]

        sentences = [s.strip() for s in re.split(r'(?<=[.!?])\s+|\n+', text.strip()) if s.strip()]
        chunks: list[tuple[str, int]] = []
        current_sentences: list[str] = []
        current_tokens = 0

        for sentence in sentences:
            sent_ids = tokenizer.encode(sentence, add_special_tokens=False)
            if not sent_ids:
                continue

            # If a single sentence exceeds the limit, flush current buffer and split by tokens
            if len(sent_ids) > max_content_tokens:
                if current_sentences:
                    chunk_text = " ".join(current_sentences)
                    chunks.append((chunk_text, len(tokenizer.encode(chunk_text, add_special_tokens=False))))
                    current_sentences = []
                    current_tokens = 0

                step = max(1, max_content_tokens - stride)
                for start in range(0, len(sent_ids), step):
                    window_ids = sent_ids[start:start + max_content_tokens]
                    window_text = tokenizer.decode(window_ids, skip_special_tokens=True).strip()
                    if window_text:
                        chunks.append((window_text, len(window_ids)))
                    if start + max_content_tokens >= len(sent_ids):
                        break
                continue

            if current_sentences:
                candidate = " ".join(current_sentences + [sentence])
                candidate_tokens = len(tokenizer.encode(candidate, add_special_tokens=False))
                if candidate_tokens <= max_content_tokens:
                    current_sentences.append(sentence)
                    current_tokens = candidate_tokens
                else:
                    chunk_text = " ".join(current_sentences)
                    chunks.append((chunk_text, current_tokens))
                    current_sentences = [sentence]
                    current_tokens = len(sent_ids)
            else:
                current_sentences = [sentence]
                current_tokens = len(sent_ids)

        if current_sentences:
            chunk_text = " ".join(current_sentences)
            chunks.append((chunk_text, current_tokens))

        return chunks

    @staticmethod
    def _analyze_roberta(text: str) -> float:
        pipe = _get_roberta_pipeline()
        tokenizer = pipe.tokenizer
        max_seq_len = min(getattr(tokenizer, "model_max_length", 512), 512)
        max_content_tokens = max(1, max_seq_len - 2)

        chunks = SentimentWrapper._chunk_text_for_roberta(text, tokenizer, max_content_tokens=max_content_tokens)
        if not chunks:
            return 0.0

        chunk_texts = [chunk_text for chunk_text, _ in chunks]
        chunk_weights = [weight for _, weight in chunks]
        results = pipe(chunk_texts, truncation=True, max_length=max_seq_len, top_k=None)

        total_weight = sum(chunk_weights)
        weighted_sum = sum(
            SentimentWrapper._score_roberta_result(res) * weight
            for res, weight in zip(results, chunk_weights)
        )
        return float(weighted_sum / total_weight) if total_weight > 0 else 0.0
        
    @staticmethod
    def _analyze_llm(text: str, engine: BaseEngine) -> float:
        system_prompt = (
            "You are a sentiment analysis expert. Evaluate the sentiment of the provided text. "
            "Reply strictly with a single number between -1.0 (extremely negative) and 1.0 (extremely positive). "
            "Neutral sentiment should be 0.0. Do not include any other text, explanation, or context in your response."
        )
        response = engine.generate(system_prompt, text, max_tokens=10, temperature=0.0)
        
        # Try to extract a float from the response
        try:
            # strip out anything that isn't a number, period, or minus sign
            match = re.search(r'-?\d+\.?\d*', response)
            if match:
                score = float(match.group())
                # Clamp to [-1.0, 1.0] just in case
                return max(-1.0, min(1.0, score))
        except Exception:
            pass
            
        return 0.0 # fallback if LLM fails

class ReliabilityLayer:
    @staticmethod
    def check_consistency(response: str) -> bool:
        """Basic consistency check verifying length and non-empty status."""
        if not response or len(response.strip()) < 10:
            return False
        return True
        
    @staticmethod
    def check_hallucination(response: str, expected_context: str = "") -> bool:
        """Placeholder for checking basic hallucinations against expected context."""
        return True
