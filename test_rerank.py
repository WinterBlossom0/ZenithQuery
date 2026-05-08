from backend.main import components, _rerank_medical

retriever, _, _ = components()
chunks = retriever.search('treatment for diabetes', top_k=20)
print('=== BEFORE RERANKING ===')
for i, c in enumerate(chunks[:5]):
    title = c.get("title", "?")[:60]
    score = c.get("score", 0)
    print(f"{i+1}. {title} (score: {score:.3f})")

print()
reranked = _rerank_medical(chunks, 'treatment for diabetes', retriever.embedder)
print('=== AFTER RERANKING (top 5) ===')
for i, c in enumerate(reranked[:5]):
    title = c.get("title", "?")[:60]
    rerank = c.get("rerank_score", 0)
    final = c.get("final_score", 0)
    print(f"{i+1}. {title} (rerank: {rerank:.3f}, final: {final:.3f})")