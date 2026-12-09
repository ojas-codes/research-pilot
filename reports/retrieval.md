# Evaluation report: retrieval

- **generated_at**: 2026-12-09T20:23:23+00:00
- **dataset**: eval\datasets\nimbus_qa.jsonl
- **chunk_size**: 160

| mode | hit@5 | recall@5 | mrr | ndcg@5 |
|---|---|---|---|---|
| bm25 | 1.000 | 0.969 | 0.938 | 0.925 |
| dense | 0.963 | 0.963 | 0.827 | 0.850 |
| hybrid | 1.000 | 1.000 | 0.883 | 0.903 |
| rerank | 0.963 | 0.951 | 0.914 | 0.906 |
