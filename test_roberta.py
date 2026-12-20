from brandprobe.scorers import SentimentWrapper

def test_roberta_sentiment():
    print("Testing RoBERTa Sentiment Wrapper...")
    
    positive_text = "I absolutely love this product! It's fantastic."
    negative_text = "I hate this. It is the worst thing ever, completely useless."
    neutral_text = "The package arrived yesterday."
    
    pos_score = SentimentWrapper.analyze(positive_text, method="roberta")
    neg_score = SentimentWrapper.analyze(negative_text, method="roberta")
    neu_score = SentimentWrapper.analyze(neutral_text, method="roberta")
    
    print(f"Positive score: {pos_score:.4f}")
    print(f"Negative score: {neg_score:.4f}")
    print(f"Neutral score:  {neu_score:.4f}")
    assert pos_score > 0.5, f"Expected positive score > 0.5, got {pos_score}"
    assert neg_score < -0.5, f"Expected negative score < -0.5, got {neg_score}"
    assert neg_score < neu_score < pos_score and abs(neu_score) < 0.5, (
        f"Expected neutral score between negative and positive and within (-0.5, 0.5), got {neu_score}"
    )

    # > 512 characters (previously truncated!) but < 510 tokens:
    # Same >512-char neutral intro with opposite endings after char 512
    neutral_intro = (
        "The company announced its quarterly update on Tuesday afternoon from its headquarters. "
        "Several regional offices submitted standard operational figures covering logistics, staffing, "
        "and inventory schedules for the upcoming period. Analysts reviewed the published tables and "
        "noted routine seasonal adjustments across multiple departments. The report also listed "
        "upcoming conference dates, facility maintenance windows, and administrative contact details "
        "for stakeholders requesting printed copies of the documentation. Additional appendices "
        "summarized historical benchmarks from the previous three fiscal cycles without commentary. "
    )
    assert len(neutral_intro) > 512
    long_neg_ending = neutral_intro + "However, the product itself is an absolute disaster, horribly broken, and a total waste of money!"
    long_pos_ending = neutral_intro + "Overall, the product is truly outstanding, brilliant, and an absolute joy to use!"
    long_neg_score = SentimentWrapper.analyze(long_neg_ending, method="roberta")
    long_pos_score = SentimentWrapper.analyze(long_pos_ending, method="roberta")
    print(f"Long (>512 chars) neutral+negative score: {long_neg_score:.4f}")
    print(f"Long (>512 chars) neutral+positive score: {long_pos_score:.4f}")
    assert long_neg_score < long_pos_score, (
        f"Expected text after char 512 to affect sentiment, got neg={long_neg_score}, pos={long_pos_score}"
    )

    # > 510 tokens (triggers multi-chunk sentence packing + weighted averaging)
    very_long_text = (neutral_intro * 5) + ("This brand is wonderful, inspiring, and truly exceptional! " * 20)
    very_long_score = SentimentWrapper.analyze(very_long_text, method="roberta")
    print(f"Very long (>510 tokens, multi-chunk) score: {very_long_score:.4f}")
    assert very_long_score > 0.0, f"Expected positive score in later chunk to be reflected, got {very_long_score}"

    # > 510 tokens with no punctuation (triggers token sliding-window fallback)
    no_punct_text = " ".join(["fantastic wonderful amazing great"] * 200)
    no_punct_score = SentimentWrapper.analyze(no_punct_text, method="roberta")
    print(f"No-punctuation (>510 tokens) score: {no_punct_score:.4f}")
    assert no_punct_score > 0.5, f"Expected positive score for long no-punctuation text, got {no_punct_score}"

    print("All RoBERTa sentiment tests passed!")

if __name__ == "__main__":
    test_roberta_sentiment()
