# Experiment report: fixed versus adaptive retrieval

- Run: `2026-12-25T12:36:51.040871+00:00`
- Chat model: `deepseek-flash` at temperature 0.0
- Local retrieval: `BAAI/bge-small-en-v1.5` embeddings + `cross-encoder/ms-marco-MiniLM-L-6-v2` cross-encoder
- Evaluation set: 12 HotpotQA validation questions in a pooled, closed corpus of 120 documents
- Retrieval depth: top-4; adaptive agents limited to 3 retrieval rounds

This is a small diagnostic benchmark built from public HotpotQA distractor rows. It is not the official full-wiki split and must not be compared with leaderboard scores.

## Main results

| Method | n | Success | EM | Answer F1 | Gold-title coverage | First-round recall@k | Citation recall | LLM calls | Tool calls | Input tokens | Output tokens | Mean latency (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Direct LLM | 12 | 100% | 50.0% | 70.1% | — | — | — | 1.00 | 0.00 | 96 | 411 | 3570 |
| Dense RAG | 12 | 100% | 66.7% | 77.0% | 87.5% | 87.5% | 87.5% | 1.00 | 1.00 | 594 | 130 | 2789 |
| Hybrid RAG (RRF) | 12 | 100% | 66.7% | 71.4% | 83.3% | 83.3% | 83.3% | 1.00 | 1.00 | 588 | 152 | 2622 |
| Hybrid + rerank RAG | 12 | 100% | 66.7% | 77.0% | 91.7% | 91.7% | 91.7% | 1.00 | 1.00 | 582 | 136 | 2826 |
| Tool-calling agent | 12 | 100% | 75.0% | 87.8% | 100.0% | 87.5% | 100.0% | 2.33 | 2.00 | 3925 | 370 | 5184 |
| Adaptive RAG graph | 12 | 100% | 66.7% | 88.8% | 100.0% | 87.5% | 100.0% | 4.25 | 1.25 | 3408 | 913 | 8298 |

`Gold-title coverage` counts the fraction of HotpotQA supporting titles retrieved at least once across the whole run. `First-round recall@k` uses only the first search result. `Citation recall` measures how many supporting titles appear in valid cited titles; it is not a full semantic faithfulness judgment.

## Per-question outcomes

| Method | Question type | n | EM | F1 |
|---|---|---:|---:|---:|
| Adaptive RAG graph | bridge | 9 | 55.6% | 85.1% |
| Adaptive RAG graph | comparison | 3 | 100.0% | 100.0% |
| Dense RAG | bridge | 9 | 55.6% | 69.3% |
| Dense RAG | comparison | 3 | 100.0% | 100.0% |
| Direct LLM | bridge | 9 | 33.3% | 60.2% |
| Direct LLM | comparison | 3 | 100.0% | 100.0% |
| Hybrid RAG (RRF) | bridge | 9 | 55.6% | 61.9% |
| Hybrid RAG (RRF) | comparison | 3 | 100.0% | 100.0% |
| Hybrid + rerank RAG | bridge | 9 | 55.6% | 69.3% |
| Hybrid + rerank RAG | comparison | 3 | 100.0% | 100.0% |
| Tool-calling agent | bridge | 9 | 66.7% | 83.8% |
| Tool-calling agent | comparison | 3 | 100.0% | 100.0% |

## Low-scoring cases for inspection

| Method | Question | Gold answer | Predicted answer | F1 | Notes |
|---|---|---|---|---:|---|
| Direct LLM | Who was known by his stage name Aladin and helped organizations improve their performance as a consultant? | Eenasul Fateh | Aladin | 0.00 |  |
| Direct LLM | What is the name of the fight song of the university whose main campus is in Lawrence, Kansas and whose branch campuses are in the Kansas Ci | Kansas Song | “I’m a Jayhawk” | 0.00 |  |
| Dense RAG | What government position was held by the woman who portrayed Corliss Archer in the film Kiss and Tell? | Chief of Protocol | Not stated in the evidence. | 0.00 |  |
| Dense RAG | The director of the romantic comedy "Big Stone Gap" is based in what New York city? | Greenwich Village, New York City | Not stated in the evidence. | 0.00 |  |
| Hybrid RAG (RRF) | What government position was held by the woman who portrayed Corliss Archer in the film Kiss and Tell? | Chief of Protocol | Not stated in the evidence | 0.00 |  |
| Hybrid RAG (RRF) | The director of the romantic comedy "Big Stone Gap" is based in what New York city? | Greenwich Village, New York City | Not stated in the retrieved evidence. | 0.00 |  |
| Hybrid RAG (RRF) | The arena where the Lewiston Maineiacs played their home games can seat how many people? | 3,677 seated | Not stated in the evidence | 0.00 |  |
| Hybrid + rerank RAG | What government position was held by the woman who portrayed Corliss Archer in the film Kiss and Tell? | Chief of Protocol | Not stated in the evidence. | 0.00 |  |
| Hybrid + rerank RAG | The director of the romantic comedy "Big Stone Gap" is based in what New York city? | Greenwich Village, New York City | Not stated in the evidence | 0.00 |  |
| Tool-calling agent | What government position was held by the woman who portrayed Corliss Archer in the film Kiss and Tell? | Chief of Protocol | United States ambassador to Ghana, United States ambassador to Czechoslovakia, and Chief of Protocol | 0.30 |  |

## Interpretation guide

- Compare answer quality and resource use together: iterative retrieval can improve evidence coverage while adding latency, tokens, and tool calls.
- The closed corpus changes retrieval difficulty compared with full Wikipedia; use these results to study relative behavior on this controlled snapshot.
- With a small question count and one run per configuration, report absolute differences cautiously and inspect individual traces before drawing broad conclusions.
