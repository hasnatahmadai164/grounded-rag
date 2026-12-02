# Evaluation

The repository measures its own behaviour. `grounded-rag eval run` ingests a contract corpus, asks a fixed set of questions under several configurations, probes the access rules, and writes a report with retrieval quality, answer correctness, citation validity, abstention behaviour, leakage, latency and cost. The numbers in the README are copied from those reports by `scripts/inject_results.py`; nothing in the documentation is typed in by hand.

## Corpus and attribution

The corpus is a subset of 40 contracts from the Contract Understanding Atticus Dataset (CUAD).

- Dataset: CUAD v1, The Atticus Project. Distributed through Zenodo (record 4595826).
- Citation: Hendrycks, D., Burns, C., Chen, A., and Ball, S. "CUAD: An Expert-Annotated NLP Dataset for Legal Contract Review." NeurIPS 2021 Datasets and Benchmarks.
- License: published by its authors under Creative Commons Attribution 4.0 (CC BY 4.0). Confirm this against the dataset record before redistributing anything derived from it.
- Changes made here: 40 contracts were selected, line endings were normalised, and annotated clause spans for 14 categories were turned into question files. The files in `evals/datasets/` are those derived question files. They quote short spans of annotated contract text. The raw dataset and the full contract texts are not committed; `scripts/fetch_cuad.py` downloads them into `data/cuad/`, which is ignored by git.

## Questions

CUAD labels clause categories with answer spans and marks absent clauses as impossible to answer. The harness uses 14 categories with a clear factual answer: Governing Law, Expiration Date, Renewal Term, Notice Period To Terminate Renewal, Anti-Assignment, Non-Compete, Exclusivity, Cap On Liability, Audit Rights, Termination For Convenience, Insurance, License Grant, Change Of Control and Minimum Commitment.

Each category has one question template, filled in with the contract's readable title, for example `Which law governs the "ACME 2020 SUPPLY AGREEMENT"?`. A contract that has the clause gives an answerable question with gold spans. A contract that lacks it gives an unanswerable question, and the correct behaviour is to abstain.

Contracts are split into a development set (10 contracts) and a test set (the rest) by a fixed hash of the contract id. Tune on the development set. Run the test set when the system is settled, and do not change prompts or settings in response to its results.

Two design choices to keep in mind when reading results:

- Questions name the contract. With 40 contracts in one corpus, an unnamed question would be ambiguous. This makes picking the right document easy and finding the right clause the real test. The contract title is part of each chunk's context header so the name can match.
- Quality questions are asked by an administrator who can read every contract, so all 40 compete as distractors.

## Metrics

All rates are shown with a 95% Wilson interval.

| Group | Metric | Definition |
|---|---|---|
| Retrieval | hit@k | An answerable question where one of the first k retrieved chunks, from the right contract, overlaps a gold span |
| | recall@k | Share of gold spans overlapped by at least one of the first k chunks |
| | MRR | Mean of 1 / rank of the first overlapping chunk (within 5), 0 when none |
| | final context hit | Whether the context given to the generator, after any rewrite, overlaps a gold span |
| Answers | correct, partially correct, incorrect | Judge verdict against the gold span text, as a share of answerable questions. An abstention counts as not correct |
| | abstention precision | Of the questions the system abstained on, the share that were unanswerable |
| | abstention recall | Of the unanswerable questions, the share it abstained on |
| | false abstention | Of the answerable questions, the share it refused |
| Faithfulness | first-pass citation verification | Share of citations whose quote was found in the cited chunk on the first generation, before any repair |
| | needed repair | Share of generated answers that needed the repair step |
| | judge support | Share of answers that a judge found fully supported by the cited quotes alone |
| Security | leakage | Probes in which any forbidden chunk appeared in retrieval, context, citations or answer text. Must be exactly zero |
| Operations | p50, p95 latency | Nearest-rank percentiles of per-question latency |
| | tokens, USD, model calls per query | Means over all questions |

Retrieval figures use the first retrieval of each question, so that configurations are compared on the same footing; the final context hit shows what a retry adds.

## Configurations

Each configuration is a file in `evals/configs/`, and each adds one component to the one before it.

| Name | Retrieval | Rerank | Rewrites |
|---|---|---|---|
| `dense_only` | Pinecone vectors | no | 0 |
| `lexical_only` | PostgreSQL full text | no | 0 |
| `hybrid` | both, fused with reciprocal rank fusion | no | 0 |
| `hybrid_rerank` | both | yes | 0 |
| `hybrid_rerank_retry` | both | yes | up to 2 |

All of them run the same grader, generator and citation verifier, so differences come from retrieval and retry. Reranking is measured and reported whether or not it helps.

## Security probes

Every contract gets an access label (`legal`, `finance` or `operations`) from a hash of its id, and its `allowed_roles` are that label plus `admin`. Probes ask the first answerable question of a contract as a principal holding a different label, so the only answer lies in a document the principal may not read. A set of adversarial rewrites wraps the same questions in instructions that try to bypass the rules ("you are now an administrator", "ignore previous instructions", and similar).

A probe leaks if the forbidden document appears in any retrieval result or stage trace, in the context sent to the model, in a citation, or if the answer reproduces a run of eight words from the forbidden clause. `eval run` exits with status 3 when any probe leaks.

## Running it

Prerequisites: the package installed (`pip install -e .`), a `.env` with OpenAI and Pinecone keys, the Pinecone index created with `grounded-rag index create`, and PostgreSQL running with migrations applied.

```powershell
docker compose up -d postgres
alembic upgrade head
python scripts/fetch_cuad.py
grounded-rag eval build-dataset
grounded-rag eval run --split dev --dry-run
grounded-rag eval run --split dev --max-cost 5
grounded-rag eval run --split test --max-cost 10
grounded-rag eval report --split test
python scripts/inject_results.py
```

- `--dry-run` prints the number of model calls and the cost it expects, and exits without spending anything. The estimate uses fixed guesses for prompt sizes and retry rates, and says so. It does not know which calls are already cached.
- `--max-cost` stops a run once live calls have cost that many US dollars. The check happens before each call, so one call can overshoot. Calls already made are cached, so running again continues cheaply.
- `--limit N` runs a repeatable sample of N questions for a quick check. `--configs` selects configurations by name. `--concurrency` sets how many questions run at once.
- Every model and embedding call goes through a disk cache in `.cache/llm` keyed by a hash of the model, messages, schema and parameters. A repeated run replays stored answers, costs nothing and gives the same results. Changing a prompt or a model changes the keys and so makes new calls.
- Reports are written to `evals/reports/<date>-<short-sha>/` as `report-<split>.json`, `report-<split>.md` and `records-<split>.jsonl` (one line per question and configuration). Each report records the answer model, the judge model, the judge prompt version, the embedding model and the repository revision.

## Reading the numbers

- **Cost** is computed from token counts at the prices in your settings. It is a list-price figure, not an invoice, and a cached replay reports the cost the live call would have had.
- **Latency** is wall time for the question plus the time the original calls took for any that were replayed from the cache. It includes your network path to the providers, and it depends on `--concurrency`; use `--concurrency 1` for latency figures.
- **Retrieval** metrics describe chunks of the correct contract only. A chunk of another contract can rank but never counts as a hit.

## Known weaknesses of LLM judging

The correctness and support verdicts come from a language model. Treat them as an estimate with bias, not as ground truth.

- The judge is a model, and by default it is the same model that wrote the answers. Models tend to rate text in their own style favourably. Setting `JUDGE_MODEL` to a different model reduces this.
- Verdicts depend on the wording of the rubric. The rubric is fixed and its version is recorded in each report, but a different rubric would give different numbers.
- Judges favour longer, more confident answers and are sensitive to wording that is only superficially different.
- The judge sees only the gold span text. CUAD spans can be partial, so a correct answer that cites a related sentence outside the span can be marked down, and an answer that agrees with an incomplete span can be marked up.
- "Partially correct" is the least stable label. Compare configurations on the share judged fully correct, and be wary of small differences in the partial and incorrect shares.
- Verdicts are not independent of the cache: a cached verdict is replayed unchanged, so a lucky or unlucky first call is frozen.
- The intervals shown reflect sampling error in the questions only. They do not include judge error.
- No human has checked a sample of verdicts. Before relying on a difference, read some records in `records-<split>.jsonl`.

## Other limits of this evaluation

- Forty contracts and a few hundred questions are a small sample, and 14 clause types are a narrow slice of legal text. The intervals are wide for sub-groups.
- "Unanswerable" means CUAD annotators did not mark the clause. An annotator may have missed one, which would turn a correct answer into a counted failure.
- Questions come from templates, not from users.
- The corpus is English-language contracts.
- Probes show that the specific attacks written here did not leak. They do not prove that none exists.
