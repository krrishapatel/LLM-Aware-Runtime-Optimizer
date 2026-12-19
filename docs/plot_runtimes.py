"""Chart the DistilGPT-2 runtime table in the README (median ms per generated token, perplexity).

    python docs/plot_runtimes.py   # needs matplotlib; writes docs/runtimes.png
"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

rows = [("PyTorch fp32", 11.06, 93.7), ("ONNX Runtime fp32", 11.43, 93.7), ("ONNX Runtime int8", 4.07, 118.9)]
fig, ax = plt.subplots(figsize=(7, 3.4), dpi=150)
names, ms, ppl = zip(*rows)
bars = ax.bar(names, ms, color=["#8a8f98", "#9db8e8", "#2f6fdb"])
ax.bar_label(bars, labels=[f"{m:.2f} ms\nperplexity {p}" for m, p in zip(ms, ppl)], padding=3, fontsize=8)
ax.set_ylabel("median ms per token")
ax.set_ylim(0, 15)
ax.set_title("int8 is 63% faster per token, at +27% perplexity")
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(Path(__file__).with_name("runtimes.png"))
