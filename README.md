# MedicalLLM

**Quantization-Aware Configuration Selection for On-Premise Medical Large Language Models: Performance, GPU Resources and the Decision Trade-Off**

Which combination of model and weight precision performs best within a given GPU, memory, and response time budget? This repository compares two ways to rank the **same feasible configurations**. One uses each model’s score at reference precision. The other uses the score measured at the precision intended for deployment.

## Reproduce the results offline

From the repository root, run these commands with Python 3.10 or newer. The analysis uses the standard library and reads the compressed scores directly. It requires no GPUs, model downloads, credentials, or external requests.

```bash
python reproduce.py --verify-scores --json
python verify_resources.py
python -m unittest discover -s tests -v
```

- [reproduce.py](reproduce.py) reconstructs 200 benchmark scores from 260,960 item records when `--verify-scores` is set. It then recomputes model choices for 50 budgets and 250 task–budget pairs. Run `python reproduce.py` for a faster check using the aggregate tables.
- [verify_resources.py](verify_resources.py) recalculates mean latency and completion throughput from 400 timed requests. It excludes 60 warmups recorded in the supplied files.
- [Tests](tests/test_study.py) check file integrity, model selection, resource trade-offs, and scoring helpers. The Med-HALT parser test requires NumPy and is skipped when it is unavailable.

## Study at a glance

Ten open-weight models were evaluated at reference precision (BF16 or F16) and at 8, 4, and 2 bits. Each configuration covers 6,524 items from HealthBench-Hard, MedCalc-Bench, Med-HALT, MedXpertQA-Text, and the Script Concordance Test.

| Comparison | Result |
| --- | ---: |
| Budget scenarios with a different top configuration | 38 / 50 |
| Budget scenarios with a different model family | 11 / 50 |
| Budget scenarios with a different precision | 34 / 50 |
| Scenarios with no common winner across all five tasks, including ties | 45 / 50 |
| Task–budget pairs with a strictly higher score under task-specific selection | 110 / 250 |
| Mean difference in attained macro score between ranking rules | +3.25 percentage points |

The 50 scenarios yield 26 distinct feasible sets. Family and precision changes can overlap. The score differences describe the benchmark comparisons used for selection.

### Example · One GPU, 16 GiB, five seconds

In [scenario S13](06_Analysis/data/frozen/3D/DEPLOYMENT_MAIN_RESULTS_50.csv), 13 configurations met the three limits. Ranking by reference scores selected ClinSeek at 2 bits. Ranking by deployed scores selected MedResearcher at 2 bits. Their measured mean benchmark scores were 16.61% and 23.88%. The difference from unrounded scores was 7.26 percentage points.

## Repository map

| Folder | Contents |
| --- | --- |
| [01_Models](01_Models/) | Model identities, configurations, weight preparation and evidence |
| [02_Inference](02_Inference/) | Historical five-benchmark inference client |
| [03_Scoring](03_Scoring/) | Medical calculation, hallucination, expert question, and script concordance scoring |
| [04_HealthBench](04_HealthBench/) | Grader and historical batch orchestration |
| [05_Resources](05_Resources/) | Request records, index, measurement helpers, and KV cache code |
| [06_Analysis](06_Analysis/) | Per-item scores, frozen tables, policy snapshots, and historical analysis scripts |
| [07_Quantization](07_Quantization/) | Quantization evidence, settings, and C/C++ source excerpts |
| [08_Conversion](08_Conversion/) | GGUF utilities, conversion code, and artifact records |
| [09_Backends](09_Backends/) | Runtime settings and selected llama.cpp and vLLM sources |

## Reproduction scope

The root scripts reproduce the main selection results from stored measurements. Generating new responses requires the original benchmark inputs, model files, runtime environments, and separate judge access. The historical scripts retain paths and dependencies from the study environment. See [Reproduction notes](docs/REPRODUCIBILITY.md) for the data layout, scoring rules, and remaining gaps.

[Source inventory](SOURCE_FILES.csv) lists all 427 supplied files and their SHA-256 digests. The item scores are stored as gzip, with the original digest checked after decompression. See [Third-party notices](THIRD_PARTY_NOTICES.md) for upstream attribution and licenses.
