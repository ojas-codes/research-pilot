# Evaluation report: retrieval

- **generated_at**: 2026-12-10T11:37:22+00:00
- **dataset**: eval/datasets/nimbus_qa.jsonl
- **chunk_size**: 160

| mode | hit@5 | recall@5 | mrr | ndcg@5 | p50_ms | p95_ms |
|---|---|---|---|---|---|---|
| bm25 | 0.991 | 0.978 | 0.913 | 0.913 | 0.350 | 0.710 |
| dense | 0.991 | 0.974 | 0.878 | 0.889 | 14.9 | 21.4 |
| hybrid | 1.000 | 0.986 | 0.930 | 0.928 | 16.7 | 32.9 |
| rerank | 0.991 | 0.969 | 0.940 | 0.927 | 624.7 | 1,073.5 |
