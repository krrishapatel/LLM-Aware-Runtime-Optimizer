"""The --quant flag on benchmarks/decode_latency.py.

Only the argument handling is tested here. The benchmark itself exports and
times real checkpoints, which is too slow and too large for CI.
"""

import importlib.util
from pathlib import Path

import pytest
import torch

SCRIPT = Path(__file__).resolve().parents[1] / "benchmarks" / "decode_latency.py"


@pytest.fixture(scope="module")
def decode():
    # The script pins torch to 4 threads on import. Put it back afterwards so
    # the other tests' timings are not affected.
    threads = torch.get_num_threads()
    spec = importlib.util.spec_from_file_location("decode_latency", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    torch.set_num_threads(threads)
    return module


def test_int8_is_the_default(decode):
    args = decode.parse_args(["distilgpt2"])
    assert args.quant == "int8"
    assert args.models == ["distilgpt2"]


def test_each_choice_maps_to_an_onnxruntime_weight_type(decode):
    quantization = pytest.importorskip("onnxruntime.quantization")
    for choice, name in decode.QUANT_TYPES.items():
        assert decode.parse_args(["distilgpt2", "--quant", choice]).quant == choice
        assert hasattr(quantization.QuantType, name)


def test_an_unknown_type_is_rejected(decode):
    with pytest.raises(SystemExit):
        decode.parse_args(["distilgpt2", "--quant", "int4"])


def test_runs_must_be_positive(decode):
    with pytest.raises(SystemExit):
        decode.parse_args(["distilgpt2", "--runs", "0"])
    assert decode.parse_args(["distilgpt2", "--runs", "5"]).runs == 5


def test_int8_keeps_the_committed_result_names(decode):
    # The committed results were written before the flag existed.
    assert decode.result_name("distilgpt2", "int8") == "decode_distilgpt2.json"
    assert (
        decode.result_name("EleutherAI/pythia-70m", "int8")
        == "decode_EleutherAI_pythia-70m.json"
    )
    for name in ("decode_distilgpt2.json", "decode_EleutherAI_pythia-70m.json"):
        assert (SCRIPT.parent / "results" / name).exists()


def test_other_types_get_their_own_result_file(decode):
    assert decode.result_name("distilgpt2", "uint8") == "decode_distilgpt2_uint8.json"
