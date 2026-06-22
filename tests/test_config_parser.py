import os

import pytest

from conftest import CONFIG_PATH, MODEL_REPOSITORY
from config_parser import (
    ConfigParseError,
    ModelConfig,
    TensorSpec,
    parse_pbtxt,
)


def _load_config_text():
    with open(CONFIG_PATH, "r", encoding="utf-8") as fh:
        return fh.read()


def test_repository_layout_is_valid():
    # A Triton repo needs <model>/config.pbtxt and <model>/<version>/model.onnx
    model_dir = os.path.join(MODEL_REPOSITORY, "add_sub")
    assert os.path.isfile(os.path.join(model_dir, "config.pbtxt"))
    assert os.path.isfile(os.path.join(model_dir, "1", "model.onnx"))


def test_parse_scalars_strings_and_enums():
    parsed = parse_pbtxt(_load_config_text())
    assert parsed["name"] == "add_sub"
    assert parsed["platform"] == "onnxruntime_onnx"
    # max_batch_size is an int, not a string.
    assert parsed["max_batch_size"] == 8
    assert isinstance(parsed["max_batch_size"], int)


def test_repeated_input_output_become_lists():
    parsed = parse_pbtxt(_load_config_text())
    assert isinstance(parsed["input"], list)
    assert len(parsed["input"]) == 2
    assert isinstance(parsed["output"], list)
    assert len(parsed["output"]) == 2


def test_model_config_typed_view():
    cfg = ModelConfig.from_pbtxt(_load_config_text())
    assert cfg.name == "add_sub"
    assert cfg.platform == "onnxruntime_onnx"
    assert cfg.max_batch_size == 8
    assert [i.name for i in cfg.inputs] == ["INPUT0", "INPUT1"]
    assert [o.name for o in cfg.outputs] == ["OUTPUT0", "OUTPUT1"]


def test_dims_and_dtype_mapping():
    cfg = ModelConfig.from_pbtxt(_load_config_text())
    for spec in cfg.inputs + cfg.outputs:
        assert spec.dims == [4]
        assert spec.data_type == "TYPE_FP32"
        assert spec.numpy_dtype == "float32"


def test_config_matches_onnx_model_io():
    # The whole point: config inputs/outputs must match the real model graph.
    import onnxruntime as ort

    cfg = ModelConfig.from_pbtxt(_load_config_text())
    onnx_path = os.path.join(MODEL_REPOSITORY, "add_sub", "1", "model.onnx")
    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])

    model_inputs = {i.name for i in sess.get_inputs()}
    model_outputs = {o.name for o in sess.get_outputs()}
    assert {i.name for i in cfg.inputs} == model_inputs
    assert {o.name for o in cfg.outputs} == model_outputs


def test_input_lookup_helpers():
    cfg = ModelConfig.from_pbtxt(_load_config_text())
    assert cfg.input("INPUT0").data_type == "TYPE_FP32"
    with pytest.raises(KeyError):
        cfg.input("NOPE")


def test_tensorspec_unknown_dtype_raises():
    spec = TensorSpec(name="x", data_type="TYPE_BOGUS", dims=[1])
    with pytest.raises(ConfigParseError):
        _ = spec.numpy_dtype


def test_missing_name_raises():
    with pytest.raises(ConfigParseError):
        ModelConfig.from_dict({"platform": "onnxruntime_onnx"})


def test_parser_handles_comments_and_nested_braces():
    text = """
    # a comment line
    name: "demo"
    platform: "pytorch_libtorch"
    max_batch_size: 0
    input [
      {
        name: "X"   # inline comment
        data_type: TYPE_INT64
        dims: [ 3, 224, 224 ]
      }
    ]
    optimization {
      execution_accelerators {
        cpu_execution_accelerator: []
      }
    }
    """
    cfg = ModelConfig.from_pbtxt(text)
    assert cfg.name == "demo"
    assert cfg.max_batch_size == 0
    assert cfg.input("X").dims == [3, 224, 224]
    assert cfg.input("X").numpy_dtype == "int64"


def test_single_input_not_in_list_still_works():
    text = """
    name: "single"
    platform: "onnxruntime_onnx"
    max_batch_size: 4
    input {
      name: "ONLY"
      data_type: TYPE_FP32
      dims: [ 2 ]
    }
    output {
      name: "OUT"
      data_type: TYPE_FP32
      dims: [ 2 ]
    }
    """
    cfg = ModelConfig.from_pbtxt(text)
    assert len(cfg.inputs) == 1
    assert cfg.input("ONLY").dims == [2]


def test_unterminated_string_raises():
    with pytest.raises(ConfigParseError):
        parse_pbtxt('name: "oops')
