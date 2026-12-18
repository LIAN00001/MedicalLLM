# Reproduction notes

## Supported offline checks

Run from a fresh checkout using Python 3.10+ (tested with Python 3.12). The root scripts resolve inputs relative to their own location. Each exits with a nonzero status on a discrepancy.

```bash
python reproduce.py --verify-scores --json
python verify_resources.py
python -m unittest discover -s tests -v
```

To use a separate copy of the analysis inputs, pass `--data-dir PATH` to the first command. That directory must contain the frozen subdirectory and, for the full check, either final_scores.jsonl.gz or final_scores.jsonl. The reader prefers gzip. It never rewrites the score archive.

## Input to result

1. **Item scores.** [The compressed JSONL](../06_Analysis/data/final_scores.jsonl.gz) contains 260,960 records keyed by configuration, benchmark, and question ID. The checker compares the primary score against the recovery-inclusive variant, rejects duplicate IDs and checks matched item sets across configurations. A configuration has 1,000 HealthBench-Hard, 1,100 MedCalc-Bench, 1,800 Med-HALT, 2,450 MedXpertQA-Text, and 174 script concordance scores. Signed HealthBench item scores are retained until the cell mean is clipped to the range from zero to one.
2. **Benchmark aggregation.** Compare the 200 cell means with [3A](../06_Analysis/data/frozen/3A/BENCHMARK_SCORES_200.csv). The macro score gives each of the five benchmarks equal weight. It is reported on a 0–100 scale.
3. **Timing.** [The request index](../05_Resources/request_index.csv) links 40 configurations to 220 files. Each configuration has ten timed requests. Mean latency uses the timed durations. Completion throughput divides total completion tokens by total elapsed time. The verifier respects four-decimal rounding in the REMEASURE summaries. GPU time per request is the number of allocated GPUs multiplied by mean latency. The per-device memory statistic is the largest sampled device peak in [3C](../06_Analysis/data/frozen/3C/RESOURCE_CONFIGS_40.csv). The timing records alone cannot reconstruct GPU memory traces.
4. **Feasibility and ranking.** [The 50 budgets](../06_Analysis/data/frozen/3D/DEPLOYMENT_SCENARIO_BUDGETS_50.csv) combine one or two GPUs, 4/8/16/24/40 GiB per GPU, and 1/2/5/10/20 seconds per request. Apply all three ceilings before ranking. Under the reference rule each candidate inherits its model’s reference score. Under the deployment rule each candidate uses its own score. Break ties by lower GPU time, lower peak memory, lower latency, then configuration ID. Evaluate both choices using their attained scores. Compare against [the stored decisions](../06_Analysis/data/frozen/3D/DEPLOYMENT_MAIN_RESULTS_50.csv).
5. **Task-specific results.** Evaluate each task on the same feasible set. The common-winner test intersects all tied maxima before tie-breaking. Compare the choices and score changes to [250 task-specific records](../06_Analysis/data/frozen/Manuscript_Update/TASK_SELECTION_FINAL_250.csv) and [50 shared-optimum records](../06_Analysis/data/frozen/Manuscript_Update/TASK_SHARED_OPTIMA_FINAL_50.csv).

## Archive and integrity

The [source inventory](../SOURCE_FILES.csv) records the original paths relative to the project root, uncompressed byte counts, and SHA-256 values. All 427 files are covered. The gzip member expands to 168,313,863 bytes with SHA-256 `5ae2f36edb6e6e9b89aebeb4aa16dd01f304f61483506566db33f961bd682567`. The integrity test streams these bytes without extracting a second copy.

The historical [NR4 policy record](../06_Analysis/data/frozen/NR4/FINAL_POLICY_CANDIDATE.json), branch variants and approval flags remain as recorded. Some manifest entries refer to intermediate artifacts on the original host. The tests verify the included results and their arithmetic. They do not change those historical flags or recreate missing inputs.

## Historical pipelines

The optional [requirements](../requirements.txt) cover Python imports for the study scripts. These are compatibility ranges, not the original server environment. Use an isolated environment if you need the optional parser tests or the inference client.

```bash
python -m venv .venv
# Activate the environment in your shell, then run the following commands.
python -m pip install -r requirements.txt
python 02_Inference/evaluate.py --help
python 04_HealthBench/judge.py --self-test
```

The historical inference client expects a local OpenAI-compatible server and separately obtained benchmark inputs under [02_Inference](../02_Inference/). The paths below are relative to that directory.

| Input | Location used by the client |
| --- | --- |
| HealthBench-Hard | healthbench-hard/HealthbenchHard.jsonl |
| MedCalc-Bench | MedCalc-Bench-main/datasets/test_data.csv |
| Med-HALT | medhalt-main/medhalt/datasets/ and medhalt-main/medhalt/prompts/ |
| MedXpertQA-Text | MedXpertQA-main/eval/data/medxpertqa/input/medxpertqa_text_input.jsonl |
| Script Concordance Test | sctpublic-main/data/sct_cleaned_full.csv and sctpublic-main/data/templates/ |

- **Inference and grading.** Supply your own model weights, serving endpoint, benchmark data, and generation settings. A live HealthBench run uses API credentials from the environment and may incur charges. The self-test uses synthetic examples offline. Full model responses, original judge queues, and all raw prompts needed to regenerate the study are outside this archive.
- **Scoring.** The local Med-HALT adapter extracts selected parsing functions and uses NumPy. Running the upstream evaluation file on its own also requires the upstream Med-HALT package. Some historical entry points depend on prior run directories and execute immediately upon import.
- **Resources and statistics.** The original scripts in 05_Resources and 06_Analysis reference earlier server-side files, environment variables, and output directories. Use the root scripts for offline verification. The historical files preserve these paths, including local host directories. Review them and the saved request payloads before public redistribution.
- **Backends.** The measurements cover 28 llama.cpp CUDA and 12 vLLM configurations. See [timing settings](../09_Backends/timing_settings.csv) and [build evidence](../09_Backends/llama_cpp/builds.csv). The recorded vLLM version is 0.22.1. Obtain a full upstream installation for inference. Sections 07–09 contain selected sources and evidence, not a complete build tree. The original GPTQ calibration procedure, the producer of every converted checkpoint, and the mapping from llama.cpp binaries to source revisions cannot be reconstructed from these files alone.

Consult the [third-party notices](../THIRD_PARTY_NOTICES.md) before redistributing source excerpts or data.
