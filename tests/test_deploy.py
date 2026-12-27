import numpy as np
import pytest

from forceres.fusion.reference import read_reference, write_reference
from forceres.policies.residual import ResidualPolicy


def random_policy(rng, size=53) -> ResidualPolicy:
    arrays = {"mean": rng.normal(size=size), "std": rng.uniform(0.01, 5, size)}
    arrays["clip"] = np.array(10.0)
    sizes = [size, 32, 32, 6]
    for i, (n, m) in enumerate(zip(sizes, sizes[1:], strict=False)):
        arrays[f"weight{i}"] = rng.normal(0, 0.3, (m, n)).astype(np.float32)
        arrays[f"bias{i}"] = rng.normal(0, 0.3, m).astype(np.float32)
    return ResidualPolicy(arrays)


def test_onnx_graph_matches_the_policy(tmp_path):
    ort = pytest.importorskip("onnxruntime")
    pytest.importorskip("onnx")
    from forceres.policies.onnx_export import save_onnx

    rng = np.random.default_rng(0)
    policy = random_policy(rng)
    save_onnx(policy, tmp_path / "policy.onnx")
    session = ort.InferenceSession(tmp_path / "policy.onnx", providers=["CPUExecutionProvider"])
    obs = (policy.arrays["mean"] + rng.normal(0, 8, (200, 53))).astype(np.float32)
    # Some inputs lie far outside the training range, so the clipping is exercised too.
    assert (np.abs((obs - policy.arrays["mean"]) / policy.arrays["std"]) > 10).any()
    out = session.run(None, {"observation": obs})[0]
    np.testing.assert_allclose(out, policy(obs), rtol=0, atol=1e-5)  # float32 rounding


def test_reference_log_round_trip(tmp_path):
    rng = np.random.default_rng(1)
    rows = [{"a": rng.normal(size=1), "b": rng.normal(size=3)} for _ in range(5)]
    write_reference(tmp_path / "log.bin", rows)
    log = read_reference(tmp_path / "log.bin")
    for name in ("a", "b"):
        np.testing.assert_array_equal(log[name], [r[name] for r in rows])
