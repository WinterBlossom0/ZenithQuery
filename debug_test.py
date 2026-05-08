from backend.main import _run_query_pipeline
from pydantic import BaseModel

class QueryRequest(BaseModel):
    query: str
    top_k: int = 5
    use_working_memory: bool = True
    max_new_tokens: int = 100

req = QueryRequest(query="test", top_k=3, max_new_tokens=50)
try:
    result = _run_query_pipeline(req, persist=False)
    print("Pipeline result keys:", result.keys())
except Exception as e:
    import traceback
    traceback.print_exc()