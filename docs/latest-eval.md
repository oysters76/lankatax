# Latest golden-set evaluation — PASS

A copy of the generated report for the run behind the README numbers. Raw reports stay out of git (`eval/reports/` is ignored); see [eval.md](eval.md) for how to reproduce one.

| | |
| --- | --- |
| Run | `0ab385ee7051` |
| Endpoint | local API (`POST /api/v1/ask`) |
| Git | `a5fa343` |
| Started | 2026-12-13T17:10:24.868371+00:00 |
| Duration | 692.5s |
| Dataset | IRD Sri Lanka golden set v1.0.1 |
| Dataset sha256 | `c35c352435e6891cb372eb53904901a298a7988a078509ca7c25701a86f28b98` |
| Corpus snapshot | 2026-12-13 |
| RAGAS | enabled (gpt-4o-mini / text-embedding-3-small) |
| Concurrency / temperature | 2 / 0.0 |
| Cases / steps | 41 / 42 |

## Deterministic checks

| Metric | Value | Gate | Status |
| --- | ---: | ---: | --- |
| pass_rate | 0.976 | >= 0.850 | PASS |
| behavior_accuracy | 1.000 | >= 0.950 | PASS |
| refusal_accuracy | 1.000 | >= 0.900 | PASS |
| citation_validity | 1.000 | >= 1.000 | PASS |
| source_hit_rate | 0.969 | >= 0.900 | PASS |
| fact_coverage | 0.971 | >= 0.900 | PASS |
| p95_latency_ms | 13010.000 | <= 30000.000 | PASS |

## RAGAS metrics

| Metric | Value | Gate | Status |
| --- | ---: | ---: | --- |
| ragas_faithfulness | 0.970 | >= 0.850 | PASS |
| ragas_answer_relevancy | 0.878 | >= 0.800 | PASS |
| ragas_factual_correctness | 0.493 | >= 0.800 | info |
| ragas_context_precision | 0.714 | >= 0.700 | PASS |
| ragas_context_recall | 1.000 | >= 0.800 | PASS |
| ragas_error_rate | 0.033 | <= 0.100 | PASS |

## Categories

| Category | Cases | Passed | Pass rate |
| --- | ---: | ---: | ---: |
| deadline | 9 | 9 | 1.000 |
| meta | 2 | 2 | 1.000 |
| multi_turn | 1 | 1 | 1.000 |
| pii | 1 | 1 | 1.000 |
| procedure | 5 | 4 | 0.800 |
| rate | 10 | 10 | 1.000 |
| refusal | 8 | 8 | 1.000 |
| threshold | 5 | 5 | 1.000 |

## Failure modes

| Failure mode | Count |
| --- | ---: |
| `fact_failure:office,floor` | 1 |
| `source_failure` | 1 |

## Failing steps

### tax-residency-certificate — step 1

- Question: Where can I obtain a tax residency certificate?
- Expected: answer; facts ['office', 'floor']; reasons []
- Failed checks: ['sources', 'facts']
- Failure modes: ['source_failure', 'fact_failure:office,floor']
- Error: none

```text
You can obtain a Tax Residency Certificate (TRC) from the Inland Revenue Department (IRD) in Sri Lanka. The application for a TRC must be made in the prescribed form issued by the IRD. You can download the relevant application form from the IRD's official website at https://www.ird.gov.lk/en/Downloads/SitePages/Forms.aspx?menuid=1603. Additionally, you may need to submit supporting documents such as a scanned copy of your National Identity Card (NIC), passport bio-page, visa pages, and any previously issued TRC if applicable. The application can be submitted electronically to the International…
```

## RAGAS scores per case

| Case | Faithfulness | Answer relevancy | Factual correctness | Context precision | Context recall | Errors |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| cgt-principal-residence | 1.000 | 0.840 | 0.000 | 0.792 | 1.000 |  |
| income-tax-return-deadline | 0.750 | 0.766 | 0.400 | 1.000 | 1.000 |  |
| cgt-company-rate | 1.000 | 0.758 | 0.670 | 0.583 | 1.000 |  |
| corporate-standard-rate | 1.000 | 0.929 | 0.000 | 0.839 | 1.000 |  |
| paye-penalty | 1.000 | 0.910 | 0.400 | 1.000 | 1.000 |  |
| income-tax-instalments | — | 0.838 | — | 0.486 | 1.000 | faithfulness: IncompleteOutputException: The output is incomplete due to a max_tokens length limit.; factual_correctness: IncompleteOutputException: The output is incomplete due to a max_tokens length limit. |
| tin-registration | 1.000 | 0.867 | 0.250 | 0.938 | 1.000 |  |
| cgt-deadline | 1.000 | 0.627 | 0.290 | 0.893 | 1.000 |  |
| stamp-duty-receipt | 1.000 | 0.959 | 0.500 | 1.000 | 1.000 |  |
| cgt-individual-rate-2026 | 0.667 | 0.955 | 0.800 | 0.200 | 1.000 |  |
| vat-refund-eligibility | 1.000 | 0.955 | 0.000 | 0.903 | 1.000 |  |
| sscl-return-deadline | 1.000 | 1.000 | 0.400 | 0.950 | 1.000 |  |
| vat-registration-threshold | 0.857 | 1.000 | 0.500 | 0.750 | 1.000 |  |
| individual-tax-bands-2025-26 | 1.000 | 0.979 | 0.620 | 0.393 | 1.000 |  |
| tax-residency-certificate | 0.857 | 0.742 | 0.000 | 0.625 | 1.000 |  |
| vat-registration-deadline | 1.000 | 0.715 | 1.000 | 0.583 | 1.000 |  |
| sscl-rate | 1.000 | 0.718 | 0.670 | 0.545 | 1.000 |  |
| vat-financial-services-rate | 1.000 | 0.954 | 0.670 | 0.700 | 1.000 |  |
| vat-standard-rate | 1.000 | 0.993 | 0.000 | 0.917 | 1.000 |  |
| vat-payment-deadline | 1.000 | 0.869 | 0.670 | 0.700 | 1.000 |  |
| stamp-duty-affidavit-notary | 1.000 | 0.977 | 1.000 | 0.333 | 1.000 |  |
| stamp-duty-compounding | 1.000 | 0.825 | 0.400 | 0.467 | 1.000 |  |
| vat-return-deadline | 1.000 | 0.876 | 0.800 | 0.450 | 1.000 |  |
| personal-relief-2025-26 | 1.000 | 0.910 | 0.290 | 0.982 | 1.000 |  |
| stamp-duty-lease | 1.000 | 0.998 | 0.750 | 1.000 | 1.000 |  |
| paye-deadlines | 1.000 | 0.838 | 0.670 | 0.818 | 1.000 |  |
| cgt-small-gains-exemption | 1.000 | 0.966 | 1.000 | 1.000 | 1.000 |  |
| sscl-threshold | 1.000 | 0.753 | 0.290 | 0.200 | 1.000 |  |
| multiturn-vat-rate-deadline | 1.000 | 0.822 | 0.400 | 0.737 | 1.000 |  |
| vat-financial-services-threshold | 1.000 | 1.000 | 0.860 | 0.643 | 1.000 |  |

## Baseline

No comparable metrics in the baseline.
