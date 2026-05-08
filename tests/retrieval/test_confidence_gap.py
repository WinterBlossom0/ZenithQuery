from src.diagnostic_rag.retrieval.confidence_gap import compute_confidence_gap


def test_confidence_gap_detects_competing_guidelines():
    results = [
        {"score": 0.81},
        {"score": 0.80},
        {"score": 0.79},
        {"score": 0.78},
        {"score": 0.77},
    ]
    gap = compute_confidence_gap(results)
    assert gap.competing_guidelines is True
    assert gap.confidence_level == "low"
