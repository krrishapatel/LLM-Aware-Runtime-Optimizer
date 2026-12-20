# LLM Runtime Optimizer

Quantize a PyTorch transformer, then measure whether it actually got faster.

It reports the size drop, the latency change and the accuracy cost, and tells
you when a latency difference is inside the run-to-run noise.

[![CI](https://github.com/krrishapatel/LLM-Aware-Runtime-Optimizer/actions/workflows/ci.yml/badge.svg)](https://github.com/krrishapatel/LLM-Aware-Runtime-Optimizer/actions/workflows/ci.yml)

## What it does

- Counts a model's layers and reports how much of it is quantizable
- Applies `torch.ao.quantization` dynamic int8, static int8, or fp16
- Measures size from the serialized `state_dict`, not from `parameters()`
- Times both models with warmup and device sync, and reports a significance flag
- Exports to ONNX and reports what onnxruntime's graph optimizer changed
- Writes a SageMaker deployment package and prints the AWS CLI commands to use it

## Install

```bash
pip install -e .
pip install -r requirements-dev.txt   # tests, onnx, onnxruntime
```

Python 3.9+ and PyTorch 2.0+. No CUDA required.

## Use

```bash
llm-optimize info
llm-optimize analyze distilbert-base-uncased
llm-optimize optimize distilbert-base-uncased --seq-len 32 --runs 100
```

```python
from llm_optimizer import LLMOptimizer
import torch

opt = LLMOptimizer(model_name="distilbert-base-uncased", quantization="dynamic")
opt.load_model()
opt.optimize()

print(opt.quantization_report["size_reduction"])

result = opt.benchmark(torch.randint(0, 30522, (1, 32)), num_runs=100)
print(result["speedup"], result["significant"])
```

`significant` is True when the median gap is larger than the two standard
deviations added together.

## Measured results

`distilbert-base-uncased`, dynamic int8, batch 1. Apple Silicon (arm64), torch
2.13.0, Python 3.12.13, qnnpack backend. 100 timed runs after 5 warmup runs.

| Measurement | Before | After | Change |
|---|---|---|---|
| Serialized size | 253.19 MB | 131.71 MB | **48.0% smaller** |
| Median latency, 32 tokens | 10.87 ms | 9.79 ms | 1.11x, not significant |
| Median latency, 128 tokens | 20.20 ms | 30.23 ms | **0.67x, significantly slower** |

36 of 91 modules were converted, covering 64% of the parameters.

The size drop holds at both lengths. Latency depends on sequence length and
backend: qnnpack runs on Apple Silicon and fbgemm on x86, and the tool reports
which engine it used.

Two more measured results worth knowing, both covered by tests:

- **int8 can make a small model bigger.** Static int8 on a 544-parameter MLP
  grows it 6.6%; dynamic int8 on a 144-parameter one grows it 30%. Per-tensor
  scales, zero points and packing metadata cost more than the weights save. The
  familiar ~75% figure only arrives above roughly 100k parameters.
- **fp16 is not exactly 50%.** It measures 24% on a 4.5KB model, 46.7% on a 35KB
  one, and 49.8% at 500KB, because `torch.save`'s zip container is a fixed ~1KB
  that does not halve along with the weights.

## Measured decode latency (ONNX Runtime int8)

Greedy decode of 64 tokens with a KV cache, batch 1, Apple M4 CPU, 4 threads,
60 timed runs after 5 warmups, int8 dynamic quantization (`--quant int8`).
torch 2.6.0, onnxruntime 1.32.0. Script and raw numbers: [`benchmarks/`](benchmarks/).

### Results

| Model | Runtime | Median ms/token | vs PyTorch | ONNX size | Perplexity | Greedy tokens matching PyTorch |
|---|---|---|---|---|---|---|
| `distilgpt2` (82M) | PyTorch fp32 | 11.06 | baseline | | 93.7 | |
| | ONNX Runtime fp32 | 11.43 | not significant (p = 0.47) | 482.3 MB | 93.7 | 100% |
| | ONNX Runtime int8 | **4.07** | **63% lower** (95% CI 60-66%, p < 1e-20) | 121.1 MB | 118.9 (+27%) | 80% |
| `EleutherAI/pythia-70m` (70M) | PyTorch fp32 | 14.32 | baseline | | 103.4 | |
| | ONNX Runtime fp32 | 17.18 | 20% higher (95% CI 4-34%, p = 0.0001) | 281.9 MB | 103.4 | no, see below |
| | ONNX Runtime int8 | **9.65** | **33% lower** (95% CI 24-42%, p < 1e-9) | 70.9 MB | 148.7 (+44%) | 3% |

![Median ms per token and perplexity by runtime](docs/runtimes.png)

The chart shows the `distilgpt2` rows.

On both models int8 cuts the ONNX file to a quarter and is clearly faster per
token: 63% lower latency on `distilgpt2` and 33% lower on Pythia. The table shows
the perplexity cost next to each speedup.

Pythia's fp32 ONNX export differs from PyTorch by up to 0.024 in the logits, so
its greedy tokens diverge while perplexity matches to two decimals. The Pythia
run shared the machine with other jobs, so its confidence interval is wider.

## Tests

```bash
python -m pytest
```

131 tests covering quantization, size and latency measurement, ONNX export,
packaging and the CLI. CI runs them on Python 3.9 and 3.12, which also covers two
onnxruntime versions that fuse the same graph in different ways.

## SageMaker packaging

`SageMakerPackageBuilder` traces the model to TorchScript and writes the files
the SageMaker PyTorch container expects: `model.pt`, `config.json`, an
`inference.py` with the four handler functions, `requirements.txt`, `Dockerfile`,
and a `model.tar.gz`.

Everything is written to local disk. `next_steps()` returns the `aws s3 cp`,
`aws sagemaker create-*` and `delete-endpoint` commands to run, and
`cost_estimate()` prices the instance from a table dated 2026-08-17.

## License

MIT
