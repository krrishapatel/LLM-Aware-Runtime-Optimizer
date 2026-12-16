# Decode latency benchmark

`decode_latency.py` greedy-decodes 64 tokens with a KV cache, batch 1, and times only the decode steps (prefill excluded). It compares three runtimes on the same loop:

- PyTorch fp32 (eager)
- ONNX Runtime fp32 with all graph optimizations (`ORT_ENABLE_ALL`)
- ONNX Runtime dynamic int8 (`onnxruntime.quantization.quantize_dynamic`, QInt8 weights)

Each runtime gets 5 warmup runs and N timed runs (default 40, `RUNS=60` used for the committed result), 4 intra-op threads. Significance: Mann-Whitney U against PyTorch plus a bootstrap 95% CI on the ratio of medians. Quality: greedy-token agreement with PyTorch over the 64 generated tokens, and perplexity on a fixed paragraph.

```bash
pip install torch==2.6.0 transformers==4.48.3 "optimum[onnxruntime]" onnxscript scipy
RUNS=60 python benchmarks/decode_latency.py distilgpt2
```

Results are written to `benchmarks/results/`. `decode_gpt2_noisy_first_run.json` is kept for honesty: it was measured while the machine was busy and shows int8 breaking gpt2's output (5% token agreement), so it is not a result to quote.
