# Third-party sources

| Included material | Upstream source and attribution |
| --- | --- |
| C and C++ quantization files in 07_Quantization, converter and conversion modules in 08_Conversion, and server code in 09_Backends/llama_cpp | [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) · [MIT license](09_Backends/llama_cpp/LICENSE) · The ggml authors |
| Python GGUF utilities under 08_Conversion/gguf | [gguf-py](https://github.com/ggml-org/llama.cpp/tree/master/gguf-py) · [MIT license](08_Conversion/gguf/LICENSE) · Georgi Gerganov. The license file was added from the upstream gguf-py project. |
| Python files in 09_Backends/vllm | [vLLM v0.22.1](https://github.com/vllm-project/vllm/tree/v0.22.1) · [Apache License 2.0](09_Backends/vllm/LICENSE). The source excerpts retain their upstream SPDX notices. |
| [Med-HALT evaluation code](03_Scoring/medhalt_support/official.py) | [MedHALT/medhalt](https://github.com/MedHALT/medhalt/blob/main/evaluate.py) · The snapshot matches upstream Git blob `6ee78c9ac9301b3d1e0cedb9c0c4e4f9ddbcae74`. No separate license for this file was confirmed. |
| HealthBench grading protocol | [OpenAI HealthBench](https://github.com/openai/simple-evals/blob/main/healthbench_eval.py) · [MIT license](licenses/OpenAI-simple-evals.txt) · see the local [judge](04_HealthBench/judge.py) for the grading procedure. |

The original source commit for the archived llama.cpp binaries remains unverified. Launcher labels in the study inventory identify the recorded launch environment. They do not establish a Git revision.

The study includes measurements and identifiers for third-party models and benchmarks. Their providers govern access to model weights and benchmark inputs. Check the individual terms before sharing these materials. This repository does not grant a blanket license over third-party material or a new license over the authors’ code.
