from src.diagnostic_rag.session.llm_extractor import _clean_json_response


def test_clean_json_response_removes_code_fence():
    raw = """```json
{"age": 32, "symptoms": ["fever"]}
```"""
    cleaned = _clean_json_response(raw)
    assert cleaned.startswith("{")
    assert cleaned.endswith("}")
