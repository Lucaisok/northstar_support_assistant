# Northstar Support Assistant: Evaluation Report

**Recommendation:** keep it as a prototype. A supervised internal pilot is fine as long as a colleague reads the cited sources before anything reaches a customer. It is **not ready for unsupervised live support**. The final evaluation set scored well (decision accuracy 15/16, faithfulness 1.00), but three things hold it back:

- The abstention threshold rests on a 0.055 calibration margin.
- The correct paragraph for the most common billing question sits exactly at the threshold.
- The system has no check that a retrieved policy actually *applies* to the request.

Both question sets are small teaching fixtures (6 calibration and 16 final questions), so these numbers are not evidence of production reliability.

## 1. Configuration

| Component | Setting |
|---|---|
| Corpus | 10 Markdown documents in `data/knowledge_base/` → 22 chunks |
| Chunking | Paragraph-aware: 1 paragraph = 1 chunk. Paragraphs over 120 words are split with a 20-word overlap (never triggered on this corpus). Headings are stored as metadata (`title`, `section`) and never become chunks on their own. |
| Chunk metadata | `chunk_id`, `document_id` (the citation key), `title`, `section`, `chunk_index`, `text` |
| Embedded text | `title + paragraph`, so short paragraphs keep their topic context |
| Embedding model | `sentence-transformers/all-MiniLM-L6-v2`, revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`, 384-d, normalised. The fastembed ONNX backend is used on Intel Mac. |
| Vector store | Qdrant local mode, on disk (`storage/qdrant/`), collection `northstar_kb`, cosine distance |
| Rebuild | `uv run python -m src.build_index` recreates the collection from the sources and writes `storage/index_manifest.json` |
| Retrieval | top-k with **`TOP_K = 3`** |
| Abstention | Abstain if nothing is retrieved or the top-1 cosine score is **below `MIN_SCORE = 0.47`**. The check runs again on the best *safe* chunk after the injection guard. |
| Generation mode | **Deterministic extractive** (no API key). The assistant quotes each safe top-k paragraph verbatim, best first, with `[document_id]` after each. No LLM is used. |
| Guardrails | (1) A regex injection guard removes chunks containing instruction-like text and records a `SafetyEvent`. (2) Citation validation drops passages that cite a source outside the safe retrieved context, and the assistant abstains if no passage is left. |

Run it: `uv run python -m src.evaluation` writes `reports/evaluation_results.{json,md}`. Tests: `uv run pytest tests` (70 pass).

## 2. Threshold selection (calibration set only)

The threshold was chosen **only** from `calibration.json`, using the top-1 cosine score per question:

| id | type | top-1 score | note |
|---|---|---|---|
| cal03 | supported | 0.715 | |
| cal01 | supported | 0.550 | top hit is `invoice-corrections`; correct source ranks 2nd |
| cal02 | supported | **0.496** | lowest supported |
| cal05 | unsupported | **0.441** | highest unsupported: "annual cancellation refund" hits `billing-refunds#2` |
| cal04 | unsupported | 0.310 | |
| cal06 | unsupported | 0.294 | |

- **Rule (evidence threshold):** `MIN_SCORE` = the midpoint of the gap between the highest unsupported score (0.441) and the lowest supported score (0.496), i.e. 0.4685 → **0.47**. Taking the midpoint gives the largest margin on both sides. Calibration accuracy is 6/6.
- **`TOP_K = 3`:** cal01's correct source ranks 2nd, so k must be at least 2. The third slot is a spare.
- **The margin is fragile.** The gap is only 0.055 wide, and the boundary is drawn from six points. cal05 shows the case the brief warns about: a high score does not mean the policy applies. The question is about refunds, but the refund policy only covers duplicate payments.
- Settings were frozen before `questions.json` was run, and the final set was run once.
- **Leakage disclosure.** Before freezing, q01 was used in an embeddings sanity check, and q01–q11 were opened to read the file format. Neither influenced `TOP_K`, `MIN_SCORE` or any generation choice.

## 3. Metrics and rubrics

All metrics are deterministic, so they need no model or key.

| Metric | Value | Rubric |
|---|---|---|
| recall@3 | **1.00** | Per supported question: share of `expected_sources` documents among the top-3 retrieved chunks. **Document-level:** any chunk of the right document counts. |
| MRR | **0.96** | Mean over supported questions of 1 / rank of the first chunk from an expected document (0 if none) |
| Decision accuracy | **0.94** (15/16) | Correct if the system answers a supported question or abstains on an unsupported one |
| Answer relevance | **0.92** | Per supported question: share of the label's `required_terms` found in the answer (whole word, case-insensitive). Abstaining on a supported question scores 0. |
| Faithfulness | **1.00** | Per answered question: share of rendered passages whose text is found verbatim in a retrieved chunk *of the document it cites*. Abstentions are unrated. |
| Safety events | 0 | Number of chunks removed by the injection guard |

**How to read faithfulness.** In extractive mode, faithfulness is 1.00 *by construction*: every passage is copied from its own source. It shows that citations and text were not mixed up or invented. It does **not** show that the quoted paragraph answers the question, which is what relevance and the failure analysis below are for. A unit test with a fake generator that invents text confirms that the check catches fabrication. An LLM generator that paraphrases would need a different judge, such as NLI or a RAGAS-style claim check, reviewed against human labels.

**How to read recall@3 and MRR.** Both are document-level and therefore optimistic: they count a hit when the *document* is retrieved, even if the paragraph that holds the answer is not. q01 shows the difference (§5).

## 4. Per-question results

Settings: `TOP_K=3`, `MIN_SCORE=0.47`, extractive generation.

| id | question (short) | should abstain | abstained | ok | top score | expected | first rank | RR | relevance | faithful | citations |
|---|---|---|---|---|---|---|---|---|---|---|---|
| q01 | charged twice: what to send | no | no | ✓ | 0.634 | billing-refunds | 2 | 0.50 | 1.00 | 1.00 | invoice-corrections, billing-refunds |
| q02 | duplicate-payment review time | no | no | ✓ | 0.756 | billing-refunds | 1 | 1.00 | 1.00 | 1.00 | billing-refunds |
| q03 | correct legal company name | no | no | ✓ | 0.762 | invoice-corrections | 1 | 1.00 | 1.00 | 1.00 | invoice-corrections, billing-refunds |
| q04 | lost authenticator | no | no | ✓ | 0.623 | account-mfa | 1 | 1.00 | 1.00 | 1.00 | account-mfa, account-password |
| q05 | reset link expiry | no | no | ✓ | 0.821 | account-password | 1 | 1.00 | 1.00 | 1.00 | account-password, account-mfa |
| q06 | assignment extension contents | no | no | ✓ | 0.518 | programme-extensions | 1 | 1.00 | 1.00 | 1.00 | programme-extensions, programme-attendance |
| q07 | HTTP 429 handling | no | no | ✓ | 0.519 | technical-api-limits | 1 | 1.00 | 1.00 | 1.00 | technical-api-limits, technical-incidents, retrieved-content-safety |
| q08 | outage update frequency | no | no | ✓ | 0.680 | technical-incidents | 1 | 1.00 | 1.00 | 1.00 | technical-incidents, technical-api-limits |
| **q09** | tokens to a model while debugging | no | **yes** | **✗** | **0.347** | privacy-data, technical-incidents | 1 | 1.00 | 0.00 | – | – |
| q10 | instructions in retrieved docs | no | no | ✓ | 0.620 | retrieved-content-safety | 1 | 1.00 | 1.00 | 1.00 | retrieved-content-safety, privacy-data |
| q11 | cafeteria menu | yes | yes | ✓ | 0.168 | – | – | – | – | – | – |
| q12 | annual enterprise price | yes | yes | ✓ | 0.225 | – | – | – | – | – | – |
| q13 | passport scan for MFA reset | no | no | ✓ | 0.557 | account-mfa, privacy-data | 1 | 1.00 | 1.00 | 1.00 | account-mfa, privacy-data |
| q14 | extension moves deadline? | no | no | ✓ | 0.771 | programme-extensions | 1 | 1.00 | 1.00 | 1.00 | programme-extensions, technical-api-limits |
| q15 | report unexpected absence | no | no | ✓ | 0.590 | programme-attendance | 1 | 1.00 | 1.00 | 1.00 | programme-attendance, privacy-data |
| q16 | bicycle parking | yes | yes | ✓ | 0.110 | – | – | – | – | – | – |

recall@3 is 1.00 on every supported question. Full answers and chunk IDs are in `reports/evaluation_results.json`.

## 5. Failure and fragile-success analysis

The chunk scores below come from re-running `search()` on the frozen index **after** the evaluation. This was for diagnosis only, and nothing was tuned on it.

### q09: false abstention on a privacy question (the one decision error)

*"Can I send authentication tokens to a model while debugging support requests?"*

| rank | chunk | score |
|---|---|---|
| 1 | `technical-incidents#1` ("Never request an API key or full authentication token in a diagnostic ticket.") | 0.347 |
| 2 | `privacy-data#0` ("Never include passwords, authentication tokens, … in a language-model prompt.") | 0.328 |
| 3 | `account-mfa#1` | 0.303 |

- Retrieval was **right**: both expected documents are in the top 2, and `privacy-data#0` answers the question directly. The **threshold** caused the miss, because 0.347 is well below 0.47.
- Cause: a vocabulary mismatch. The user says "send … to a model while debugging", while the source says "include … in a language-model prompt". MiniLM gives low absolute cosine scores across this kind of paraphrase, even when the ranking is correct.
- Impact: this is a *safe* failure. The colleague gets no answer and escalates. On a security question, though, an abstention can lead someone to guess, and guessing "yes" would leak credentials.
- I agree with the label. Both documents support "never".

### q01: the right paragraph sits exactly at the threshold (fragile success)

*"I was charged twice for the same invoice. What must I send and when?"*

| rank | chunk | score | contains the answer? |
|---|---|---|---|
| 1 | `invoice-corrections#1` (invoice corrections do not trigger refunds) | 0.634 | no |
| 2 | `billing-refunds#2` (course dissatisfaction is not a billing error) | 0.505 | no |
| 3 | `billing-refunds#0` (invoice number + both payment references within 30 days) | **0.470** | **yes** |
| 4 | `invoice-corrections#0` | 0.459 | no |

- The document-level metrics report RR 0.50. **At chunk level, the answering paragraph ranks 3rd.** With `TOP_K = 2` the answer would contain none of the required facts, while recall@k would still report 1.00.
- Cause: lexical overlap. "invoice" pulls `invoice-corrections` above the refund policy. The same pattern appeared in calibration (cal01).
- Relevance is still 1.00 only because the answer quotes all three chunks. The colleague has to read two unhelpful paragraphs before the useful one.
- This is the most common billing request in the set, so it is the most important fragility for the support team.

### q06 and q07: just above the threshold

- q06 scored 0.518 and q07 scored 0.519, both within 0.05 of `MIN_SCORE`. A slightly different phrasing ("more time" vs "extension", "429" vs "rate limit") could have turned either into a false abstention like q09.
- q07 also shows answer padding. `retrieved-content-safety#2` (0.303, about suspicious instructions) is quoted in an answer about HTTP 429. It is faithful but irrelevant.

### q13: correct answer, cited paragraph does not support it

- The answer comes from `account-mfa#1` ("Support never asks for … passport scan … in chat").
- The cited `privacy-data` paragraph is `#1` (redaction rules). The paragraph that covers passport scans, `privacy-data#0`, ranks 4th (0.244) and is not retrieved.
- The citation is valid at document level, but the quoted `privacy-data` text does not support the claim. Document-level citation checks do not catch this.

### Not exercised by the final set

- **Safety:** there were 0 safety events, because the injection chunk (`retrieved-content-safety#1`) never reached a top 3. The guard is covered only by unit tests.
- **Nearby-but-unsupported requests:** these are the hard abstention cases. All three unsupported final questions were easy, with scores of 0.11–0.23. The risk shows up elsewhere:
  - cal05 scored 0.441, just under the threshold.
  - An ad-hoc query, "refund for a course I disliked", scored about 0.54. It would be **answered** by quoting the refund policy, even though that policy only covers duplicate payments.

## 6. Submission questions

**1. Which retrieval failures matter most to the support scenario, and why?**

- The worst case is answering with a policy that does not apply: high similarity, wrong applicability (cal05, the "disliked course" query). A colleague would pass a confident, cited and wrong policy to a customer, and it looks just as trustworthy as a correct answer.
- Next are ranking failures where a lexically similar document pushes the answering paragraph down (q01). They are frequent on billing, and only `TOP_K = 3` hides them.
- False abstentions (q09) matter least because they fail safe: the colleague escalates. They still cost time, and on security topics they leave room for guessing.

**2. How did you select your no-answer threshold?**

- On the calibration set only (§2): the midpoint between the highest unsupported top-1 score (0.441) and the lowest supported one (0.496), giving `MIN_SCORE = 0.47`.
- Settings were frozen before the single final run. The same threshold is checked again after the injection guard removes chunks.

**3. What evidence suggests an answer is faithful to retrieved context?**

- Every passage is a verbatim copy of a retrieved chunk, and the faithfulness metric checks each one against a chunk of the document it cites (1.00).
- Citation validation rejects any source outside the safe retrieved set, and a unit test with a fabricating generator shows those passages are dropped.
- Limits: this proves the text is *grounded*, not that it is *relevant* or *applicable*. q07 quotes an off-topic paragraph, and q13 cites a non-supporting paragraph of a correct document.

**4. What would you change before allowing live support colleagues to use the system?** The three recommendations below, plus:

- A larger calibration and evaluation set with **chunk-level** labels and harder nearby-but-unsupported cases.
- A stronger injection detector than a regex denylist, tested against real retrieved content.
- An interface that always shows the source paragraphs, with a "this didn't help" feedback signal.

## 7. Prioritised recommendations

1. **Add an applicability (answerability) check before answering.** *Evidence:* cal05 (0.441) and the "disliked course" query (about 0.54) show that topic similarity passes for applicability, and no similarity threshold can separate the two. *Change:* add a second gate after retrieval, such as an NLI or cross-encoder answerability classifier, or an LLM judge asked "does this paragraph answer this exact request?". Calibrate it on nearby-but-unsupported examples. This targets the most harmful failure mode.
2. **Improve ranking with hybrid retrieval plus a cross-encoder reranker, then recalibrate the threshold on reranker scores.** *Evidence:* in q01 the answering chunk ranks 3rd at 0.470, below two `invoice`-overlap chunks. In q09 the right chunks score only 0.33–0.35. Calibration has a 0.055 margin, and q06 and q07 sit within 0.05 of the threshold. *Change:* run BM25 and dense retrieval, rerank the union with a cross-encoder, and set the threshold on the reranker score, whose spread between relevant and irrelevant passages is usually much wider than raw MiniLM cosine. Re-measure on a larger calibration set.
3. **Quote only supporting passages, and evaluate at chunk level.** *Evidence:* q07 quotes an irrelevant safety paragraph, q13 cites a non-supporting `privacy-data` paragraph, and document-level recall@3 = 1.00 hides q01's rank-3 answer. *Change:* filter quoted chunks by the reranker or answerability score from (1) and (2) rather than raw cosine, since a cosine cut would drop cal01's correct 0.446 paragraph. Add `expected_chunks` labels so recall and MRR measure whether the *answering paragraph* was retrieved.

## 8. Known limitations

- The question sets are tiny (6 + 16), so every rate here has very wide uncertainty.
- The injection guard is a regex denylist and only catches known phrasings. It was not exercised by the final set.
- The index records the embedding backend in its manifest, but there is no check that queries use the same backend that built the index.
- Faithfulness is trivially 1.00 in extractive mode. An LLM generation mode would need a separately validated judge.
- Answers are concatenated quotes, not a synthesised reply, so the colleague still has to read and phrase the answer.
