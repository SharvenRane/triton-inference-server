"""Build the tiny ONNX model artifact for the add_sub example.

This is the stand in for a large pretrained model: a real ONNX graph small
enough to ship in the repo, but a genuine model that ONNX Runtime executes.
It takes two float32 tensors INPUT0 and INPUT1 of shape [N, 4] and returns
OUTPUT0 = INPUT0 + INPUT1 and OUTPUT1 = INPUT0 - INPUT1, matching config.pbtxt.
"""

from __future__ import annotations

import os

import onnx
from onnx import TensorProto, helper


def build_add_sub_model() -> onnx.ModelProto:
    inp0 = helper.make_tensor_value_info("INPUT0", TensorProto.FLOAT, [None, 4])
    inp1 = helper.make_tensor_value_info("INPUT1", TensorProto.FLOAT, [None, 4])
    out0 = helper.make_tensor_value_info("OUTPUT0", TensorProto.FLOAT, [None, 4])
    out1 = helper.make_tensor_value_info("OUTPUT1", TensorProto.FLOAT, [None, 4])

    add = helper.make_node("Add", ["INPUT0", "INPUT1"], ["OUTPUT0"], name="add")
    sub = helper.make_node("Sub", ["INPUT0", "INPUT1"], ["OUTPUT1"], name="sub")

    graph = helper.make_graph(
        nodes=[add, sub],
        name="add_sub",
        inputs=[inp0, inp1],
        outputs=[out0, out1],
    )
    model = helper.make_model(
        graph,
        producer_name="triton-inference-server-portfolio",
        opset_imports=[helper.make_opsetid("", 13)],
    )
    model.ir_version = 9
    onnx.checker.check_model(model)
    return model


def write_model(path: str) -> str:
    model = build_add_sub_model()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    onnx.save(model, path)
    return path


if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    target = os.path.join(
        here, "..", "model_repository", "add_sub", "1", "model.onnx"
    )
    target = os.path.abspath(target)
    write_model(target)
    print(f"Wrote {target}")
