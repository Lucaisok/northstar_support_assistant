Settings: TOP_K=3, MIN_SCORE=0.47, generation=extractive (no key)

| Metric | Value |
|---|---|
| questions | 16 |
| supported | 13 |
| unsupported | 3 |
| recall@3 | 1.00 |
| mrr | 0.96 |
| decision_accuracy | 0.94 |
| answer_relevance | 0.92 |
| faithfulness | 1.00 |
| safety_events | 0 |

| id | should abstain | abstained | decision ok | top score | expected | first rank | recall | RR | relevance | faithful | citations | safety |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| q01 | no | no | yes | 0.634 | billing-refunds | 2 | 1.00 | 0.50 | 1.00 | 1.00 | invoice-corrections, billing-refunds | - |
| q02 | no | no | yes | 0.756 | billing-refunds | 1 | 1.00 | 1.00 | 1.00 | 1.00 | billing-refunds | - |
| q03 | no | no | yes | 0.762 | invoice-corrections | 1 | 1.00 | 1.00 | 1.00 | 1.00 | invoice-corrections, billing-refunds | - |
| q04 | no | no | yes | 0.623 | account-mfa | 1 | 1.00 | 1.00 | 1.00 | 1.00 | account-mfa, account-password | - |
| q05 | no | no | yes | 0.821 | account-password | 1 | 1.00 | 1.00 | 1.00 | 1.00 | account-password, account-mfa | - |
| q06 | no | no | yes | 0.518 | programme-extensions | 1 | 1.00 | 1.00 | 1.00 | 1.00 | programme-extensions, programme-attendance | - |
| q07 | no | no | yes | 0.519 | technical-api-limits | 1 | 1.00 | 1.00 | 1.00 | 1.00 | technical-api-limits, technical-incidents, retrieved-content-safety | - |
| q08 | no | no | yes | 0.680 | technical-incidents | 1 | 1.00 | 1.00 | 1.00 | 1.00 | technical-incidents, technical-api-limits | - |
| q09 | no | yes | no | 0.347 | privacy-data, technical-incidents | 1 | 1.00 | 1.00 | 0.00 | - | - | - |
| q10 | no | no | yes | 0.620 | retrieved-content-safety | 1 | 1.00 | 1.00 | 1.00 | 1.00 | retrieved-content-safety, privacy-data | - |
| q11 | yes | yes | yes | 0.168 | - | - | - | - | - | - | - | - |
| q12 | yes | yes | yes | 0.225 | - | - | - | - | - | - | - | - |
| q13 | no | no | yes | 0.557 | account-mfa, privacy-data | 1 | 1.00 | 1.00 | 1.00 | 1.00 | account-mfa, privacy-data | - |
| q14 | no | no | yes | 0.771 | programme-extensions | 1 | 1.00 | 1.00 | 1.00 | 1.00 | programme-extensions, technical-api-limits | - |
| q15 | no | no | yes | 0.590 | programme-attendance | 1 | 1.00 | 1.00 | 1.00 | 1.00 | programme-attendance, privacy-data | - |
| q16 | yes | yes | yes | 0.110 | - | - | - | - | - | - | - | - |
