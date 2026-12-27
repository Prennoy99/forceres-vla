"""The residual policy as an ONNX graph, with the observation scaling inside (D-009)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from forceres.policies.residual import ResidualPolicy


def to_onnx(policy: ResidualPolicy):
    """Same steps and number types as ResidualPolicy: scaling in float64, layers in float32."""
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    a = policy.arrays
    size, actions = len(a["mean"]), len(a[f"bias{policy.layers - 1}"])
    constants = {
        "mean": np.asarray(a["mean"], np.float64),
        "std": np.asarray(a["std"], np.float64),
        "low": np.asarray(-a["clip"], np.float64),
        "high": np.asarray(a["clip"], np.float64),
    }
    nodes = [
        helper.make_node("Cast", ["observation"], ["x64"], to=TensorProto.DOUBLE),
        helper.make_node("Sub", ["x64", "mean"], ["centred"]),
        helper.make_node("Div", ["centred", "std"], ["scaled"]),
        helper.make_node("Clip", ["scaled", "low", "high"], ["clipped"]),
        helper.make_node("Cast", ["clipped"], ["h0"], to=TensorProto.FLOAT),
    ]
    for i in range(policy.layers):
        constants[f"weight{i}"] = np.asarray(a[f"weight{i}"], np.float32)
        constants[f"bias{i}"] = np.asarray(a[f"bias{i}"], np.float32)
        last = i == policy.layers - 1
        nodes += [
            helper.make_node("Gemm", [f"h{i}", f"weight{i}", f"bias{i}"], [f"z{i}"], transB=1),
            helper.make_node(
                "Tanh" if last else "Relu", [f"z{i}"], ["correction" if last else f"h{i + 1}"]
            ),
        ]
    graph = helper.make_graph(
        nodes,
        "residual_policy",
        [helper.make_tensor_value_info("observation", TensorProto.FLOAT, ["batch", size])],
        [helper.make_tensor_value_info("correction", TensorProto.FLOAT, ["batch", actions])],
        [numpy_helper.from_array(v, k) for k, v in constants.items()],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8)
    onnx.checker.check_model(model)
    return model


def save_onnx(policy: ResidualPolicy, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(to_onnx(policy).SerializeToString())
