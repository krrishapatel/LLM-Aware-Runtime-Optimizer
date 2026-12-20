"""Per-token decode latency and quality: PyTorch fp32 vs ONNX Runtime fp32 (ORT_ENABLE_ALL) vs ONNX Runtime dynamic int8.
PyTorch fp32 eager vs ONNX Runtime fp32 (ORT_ENABLE_ALL) vs ONNX Runtime dynamic int8. CPU, batch 1."""
import os, sys, time, json, statistics, shutil
import numpy as np, torch
from scipy.stats import mannwhitneyu
from transformers import AutoTokenizer, AutoModelForCausalLM
import onnxruntime as ort
from onnxruntime.quantization import quantize_dynamic, QuantType

THREADS = 4
torch.set_num_threads(THREADS)
HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "artifacts")
os.makedirs(HERE, exist_ok=True)
PROMPT = "The race strategist looked at the tire data and decided that the best plan was to"
NEW = int(os.environ.get("NEW_TOKENS", "64"))
RUNS = int(os.environ.get("RUNS", "40"))
WARM = 5


def ort_session(path):
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    so.intra_op_num_threads = THREADS
    so.inter_op_num_threads = 1
    return ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])


def decode_ort(sess, ids, n_layers, heads, hdim):
    names = [i.name for i in sess.get_inputs()]
    past = {f"past_key_values.{l}.{kv}": np.zeros((1, heads, 0, hdim), np.float32)
            for l in range(n_layers) for kv in ("key", "value")}
    cur = ids
    total = ids.shape[1]
    toks = []
    t0 = None
    for step in range(NEW + 1):
        feed = {"input_ids": cur}
        if "attention_mask" in names:
            feed["attention_mask"] = np.ones((1, total), np.int64)
        if "position_ids" in names:
            start = total - cur.shape[1]
            feed["position_ids"] = np.arange(start, total, dtype=np.int64)[None, :]
        feed.update(past)
        outs = sess.run(None, feed)
        logits = outs[0]
        nxt = int(logits[0, -1].argmax())
        for l in range(n_layers):
            past[f"past_key_values.{l}.key"] = outs[1 + 2 * l]
            past[f"past_key_values.{l}.value"] = outs[2 + 2 * l]
        if step == 0:
            t0 = time.perf_counter()  # time only the decode steps after prefill
        else:
            toks.append(nxt)
        cur = np.array([[nxt]], np.int64)
        total += 1
    return (time.perf_counter() - t0) * 1000 / NEW, toks


@torch.inference_mode()
def decode_pt(model, ids):
    out = model(input_ids=ids, use_cache=True)
    past = out.past_key_values
    nxt = int(out.logits[0, -1].argmax())
    toks = []
    t0 = time.perf_counter()
    for _ in range(NEW):
        out = model(input_ids=torch.tensor([[nxt]]), past_key_values=past, use_cache=True)
        past = out.past_key_values
        nxt = int(out.logits[0, -1].argmax())
        toks.append(nxt)
    return (time.perf_counter() - t0) * 1000 / NEW, toks


TEXT = ("The race strategist studied the tire wear data from the first stint and noticed that the right front "
        "was degrading faster than expected. With forty laps remaining and a caution likely, the team had to decide "
        "whether to pit early for fresh tires or stay out and gain track position. Fuel was not a concern, but the gap "
        "to the leader had been shrinking every lap, and the car was clearly faster on new rubber.")


def ppl_ort(sess, ids, L, H, D):
    names = [i.name for i in sess.get_inputs()]
    feed = {"input_ids": ids}
    if "attention_mask" in names: feed["attention_mask"] = np.ones_like(ids)
    if "position_ids" in names: feed["position_ids"] = np.arange(ids.shape[1], dtype=np.int64)[None]
    for l in range(L):
        for kv in ("key", "value"):
            feed[f"past_key_values.{l}.{kv}"] = np.zeros((1, H, 0, D), np.float32)
    logits = torch.from_numpy(sess.run(None, feed)[0])
    return float(torch.exp(torch.nn.functional.cross_entropy(logits[0, :-1], torch.from_numpy(ids[0, 1:]))))


@torch.inference_mode()
def ppl_pt(model, ids_t):
    return float(torch.exp(model(input_ids=ids_t, labels=ids_t).loss))


def repeat(fn):
    for _ in range(WARM):
        fn()
    xs, toks = [], None
    for _ in range(RUNS):
        ms, toks = fn()
        xs.append(ms)
    return xs, toks


def boot_ci(a, b, n=4000):
    rng = np.random.default_rng(0)
    a, b = np.array(a), np.array(b)
    r = [np.median(rng.choice(a, a.size)) / np.median(rng.choice(b, b.size)) for _ in range(n)]
    return [float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))]


def main(name):
    tag = name.replace("/", "_")
    d32 = os.path.join(HERE, tag + "_onnx_fp32")
    if not os.path.exists(os.path.join(d32, "model.onnx")):
        from optimum.exporters.onnx import main_export
        main_export(name, output=d32, task="text-generation-with-past", opset=14)
    q = os.path.join(HERE, tag + "_int8.onnx")
    if not os.path.exists(q):
        quantize_dynamic(os.path.join(d32, "model.onnx"), q, weight_type=QuantType.QInt8)

    tok = AutoTokenizer.from_pretrained(name)
    ids_t = tok(PROMPT, return_tensors="pt").input_ids
    ids = ids_t.numpy().astype(np.int64)
    pt = AutoModelForCausalLM.from_pretrained(name).eval()
    cfg = pt.config
    # The generic config names, so GPT-2 (n_layer/n_head) and GPT-NeoX style
    # models (num_hidden_layers/num_attention_heads) both work.
    L, H = cfg.num_hidden_layers, cfg.num_attention_heads
    D = cfg.hidden_size // H

    s32, s8 = ort_session(os.path.join(d32, "model.onnx")), ort_session(q)
    res = {"model": name, "new_tokens": NEW, "runs": RUNS, "threads": THREADS, "cpu": "Apple M4",
           "torch": torch.__version__, "onnxruntime": ort.__version__}
    r_pt, t_pt = repeat(lambda: decode_pt(pt, ids_t))
    r_32, t_32 = repeat(lambda: decode_ort(s32, ids, L, H, D))
    r_8, t_8 = repeat(lambda: decode_ort(s8, ids, L, H, D))
    data = {"pytorch_fp32": r_pt, "ort_fp32": r_32, "ort_int8": r_8}
    summ = {}
    for k, xs in data.items():
        summ[k] = {"median_ms_per_token": round(statistics.median(xs), 3),
                   "p90": round(float(np.percentile(xs, 90)), 3), "stdev": round(statistics.pstdev(xs), 3)}
        if k != "pytorch_fp32":
            summ[k]["latency_reduction_vs_pytorch_pct"] = round(100 * (1 - statistics.median(xs) / statistics.median(r_pt)), 1)
            summ[k]["ratio_95ci"] = [round(x, 3) for x in boot_ci(xs, r_pt)]
            summ[k]["mannwhitney_p"] = float(mannwhitneyu(xs, r_pt).pvalue)
    summ["ort_int8_vs_ort_fp32_reduction_pct"] = round(100 * (1 - statistics.median(r_8) / statistics.median(r_32)), 1)
    res["summary"] = summ
    res["tokens_match_fp32_vs_pt"] = t_32 == t_pt
    res["int8_token_agreement"] = round(sum(a == b for a, b in zip(t_8, t_pt)) / NEW, 3)
    res["size_mb"] = {"onnx_fp32": round(os.path.getsize(os.path.join(d32, "model.onnx")) / 1e6, 1),
                      "onnx_int8": round(os.path.getsize(q) / 1e6, 1)}
    tid = tok(TEXT, return_tensors="pt").input_ids
    res["perplexity"] = {"pytorch_fp32": round(ppl_pt(pt, tid), 2),
                         "ort_fp32": round(ppl_ort(s32, tid.numpy().astype(np.int64), L, H, D), 2),
                         "ort_int8": round(ppl_ort(s8, tid.numpy().astype(np.int64), L, H, D), 2)}
    res["raw"] = data
    json.dump(res, open(os.path.join(os.path.dirname(HERE), "results", f"decode_{tag}.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "raw"}, indent=1))


if __name__ == "__main__":
    for n in sys.argv[1:]:
        main(n)
