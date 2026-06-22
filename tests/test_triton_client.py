import numpy as np
import pytest

from conftest import CONFIG_PATH, MODEL_REPOSITORY
from config_parser import ModelConfig
from triton_client import (
    InferInput,
    InferenceError,
    InferResult,
    TritonClient,
)
from local_transport import LocalOnnxTransport


def _config():
    with open(CONFIG_PATH, "r", encoding="utf-8") as fh:
        return ModelConfig.from_pbtxt(fh.read())


class RecordingTransport:
    """Captures the request body and returns a canned valid response."""

    def __init__(self, response):
        self.response = response
        self.last_body = None
        self.last_model = None

    def infer(self, model_name, body, headers):
        self.last_model = model_name
        self.last_body = body
        self.last_headers = headers
        return self.response


def _canned_response():
    return {
        "model_name": "add_sub",
        "model_version": "1",
        "outputs": [
            {"name": "OUTPUT0", "datatype": "FP32", "shape": [1, 4],
             "data": [2.0, 4.0, 6.0, 8.0]},
            {"name": "OUTPUT1", "datatype": "FP32", "shape": [1, 4],
             "data": [0.0, 0.0, 0.0, 0.0]},
        ],
    }


def test_build_request_shape_and_datatype():
    cfg = _config()
    transport = RecordingTransport(_canned_response())
    client = TritonClient(cfg, transport)

    a = np.array([[1.0, 2.0, 3.0, 4.0]], dtype=np.float32)
    b = np.array([[1.0, 2.0, 3.0, 4.0]], dtype=np.float32)
    body = client.build_request([InferInput("INPUT0", a), InferInput("INPUT1", b)])

    assert {i["name"] for i in body["inputs"]} == {"INPUT0", "INPUT1"}
    for i in body["inputs"]:
        assert i["datatype"] == "FP32"
        assert i["shape"] == [1, 4]
        assert len(i["data"]) == 4
    assert {o["name"] for o in body["outputs"]} == {"OUTPUT0", "OUTPUT1"}


def test_request_data_is_flattened_row_major():
    cfg = _config()
    client = TritonClient(cfg, RecordingTransport(_canned_response()))
    a = np.array([[1.0, 2.0, 3.0, 4.0]], dtype=np.float32)
    b = np.zeros((1, 4), dtype=np.float32)
    body = client.build_request([InferInput("INPUT0", a), InferInput("INPUT1", b)])
    in0 = next(i for i in body["inputs"] if i["name"] == "INPUT0")
    assert in0["data"] == [1.0, 2.0, 3.0, 4.0]


def test_parse_response_to_numpy():
    cfg = _config()
    client = TritonClient(cfg, RecordingTransport(_canned_response()))
    result = client.parse_response(_canned_response())
    assert isinstance(result, InferResult)
    out0 = result.as_numpy("OUTPUT0")
    assert out0.shape == (1, 4)
    assert out0.dtype == np.float32
    np.testing.assert_array_equal(out0, np.array([[2.0, 4.0, 6.0, 8.0]], dtype=np.float32))


def test_missing_input_raises():
    cfg = _config()
    client = TritonClient(cfg, RecordingTransport(_canned_response()))
    a = np.zeros((1, 4), dtype=np.float32)
    with pytest.raises(InferenceError, match="Missing required inputs"):
        client.build_request([InferInput("INPUT0", a)])


def test_unknown_input_raises():
    cfg = _config()
    client = TritonClient(cfg, RecordingTransport(_canned_response()))
    a = np.zeros((1, 4), dtype=np.float32)
    b = np.zeros((1, 4), dtype=np.float32)
    c = np.zeros((1, 4), dtype=np.float32)
    with pytest.raises(InferenceError, match="Unknown inputs"):
        client.build_request(
            [InferInput("INPUT0", a), InferInput("INPUT1", b), InferInput("EXTRA", c)]
        )


def test_dtype_mismatch_raises():
    cfg = _config()
    client = TritonClient(cfg, RecordingTransport(_canned_response()))
    a = np.zeros((1, 4), dtype=np.int64)  # config wants float32
    b = np.zeros((1, 4), dtype=np.float32)
    with pytest.raises(InferenceError, match="dtype mismatch"):
        client.build_request([InferInput("INPUT0", a), InferInput("INPUT1", b)])


def test_shape_mismatch_raises():
    cfg = _config()
    client = TritonClient(cfg, RecordingTransport(_canned_response()))
    a = np.zeros((1, 5), dtype=np.float32)  # non-batch dim should be 4
    b = np.zeros((1, 4), dtype=np.float32)
    with pytest.raises(InferenceError, match="shape mismatch"):
        client.build_request([InferInput("INPUT0", a), InferInput("INPUT1", b)])


def test_parse_response_missing_outputs_raises():
    cfg = _config()
    client = TritonClient(cfg, RecordingTransport(_canned_response()))
    with pytest.raises(InferenceError, match="missing 'outputs'"):
        client.parse_response({"model_name": "add_sub"})


def test_end_to_end_with_local_transport():
    # Full path: build request -> local ONNX backend -> parse response,
    # checking the arithmetic the model actually computes.
    cfg = _config()
    transport = LocalOnnxTransport(MODEL_REPOSITORY)
    client = TritonClient(cfg, transport)

    rng = np.random.default_rng(0)
    a = rng.standard_normal((3, 4)).astype(np.float32)
    b = rng.standard_normal((3, 4)).astype(np.float32)

    result = client.infer([InferInput("INPUT0", a), InferInput("INPUT1", b)])
    np.testing.assert_allclose(result.as_numpy("OUTPUT0"), a + b, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(result.as_numpy("OUTPUT1"), a - b, rtol=1e-5, atol=1e-6)


def test_local_transport_receives_correct_request():
    cfg = _config()
    transport = LocalOnnxTransport(MODEL_REPOSITORY)
    client = TritonClient(cfg, transport)
    a = np.ones((2, 4), dtype=np.float32)
    b = np.ones((2, 4), dtype=np.float32) * 2
    result = client.infer([InferInput("INPUT0", a), InferInput("INPUT1", b)])
    # 1 + 2 = 3 elementwise, 1 - 2 = -1 elementwise.
    assert np.all(result.as_numpy("OUTPUT0") == 3.0)
    assert np.all(result.as_numpy("OUTPUT1") == -1.0)


def test_requested_outputs_subset():
    cfg = _config()
    transport = LocalOnnxTransport(MODEL_REPOSITORY)
    client = TritonClient(cfg, transport)
    a = np.ones((1, 4), dtype=np.float32)
    b = np.ones((1, 4), dtype=np.float32)
    result = client.infer(
        [InferInput("INPUT0", a), InferInput("INPUT1", b)], outputs=["OUTPUT0"]
    )
    assert "OUTPUT0" in result.outputs
    assert "OUTPUT1" not in result.outputs
