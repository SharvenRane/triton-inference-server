"""A lightweight Triton Inference Server client.

Triton's HTTP/gRPC inference protocol (KServe v2) is well specified. The real
tritonclient wheel wraps it, but we deliberately do not import it so this code
runs offline. Instead we implement the request and response shapes ourselves
and talk to a pluggable transport.

The transport is any object with a single method::

    infer(model_name: str, body: dict, headers: dict) -> dict

In production that transport would POST JSON to
``/v2/models/<name>/infer`` over HTTP. For offline tests we swap in a stub
transport that runs the model locally (here an ONNX Runtime session), so the
client logic (request building, dtype validation, response parsing) is what is
actually under test.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Protocol, Sequence

import numpy as np

from config_parser import ModelConfig, TRITON_TO_NUMPY


# Map numpy dtype to the Triton datatype string used in the v2 inference JSON.
NUMPY_TO_TRITON_DATATYPE = {
    "bool": "BOOL",
    "uint8": "UINT8",
    "uint16": "UINT16",
    "uint32": "UINT32",
    "uint64": "UINT64",
    "int8": "INT8",
    "int16": "INT16",
    "int32": "INT32",
    "int64": "INT64",
    "float16": "FP16",
    "float32": "FP32",
    "float64": "FP64",
}

TRITON_DATATYPE_TO_NUMPY = {v: k for k, v in NUMPY_TO_TRITON_DATATYPE.items()}


class InferenceError(RuntimeError):
    """Raised when an inference request is invalid or the server errors."""


class Transport(Protocol):
    def infer(
        self, model_name: str, body: Dict[str, Any], headers: Dict[str, str]
    ) -> Dict[str, Any]:
        ...


@dataclass
class InferInput:
    name: str
    data: np.ndarray

    def to_v2(self) -> Dict[str, Any]:
        dtype = self.data.dtype.name
        if dtype not in NUMPY_TO_TRITON_DATATYPE:
            raise InferenceError(f"Unsupported numpy dtype for input {self.name!r}: {dtype}")
        return {
            "name": self.name,
            "shape": list(self.data.shape),
            "datatype": NUMPY_TO_TRITON_DATATYPE[dtype],
            "data": self.data.reshape(-1).tolist(),
        }


@dataclass
class InferResult:
    """Parsed response. Holds outputs keyed by name as numpy arrays."""

    model_name: str
    outputs: Dict[str, np.ndarray]

    def as_numpy(self, name: str) -> np.ndarray:
        if name not in self.outputs:
            raise KeyError(f"No output named {name!r} in result; have {list(self.outputs)}")
        return self.outputs[name]


class TritonClient:
    """Builds v2 inference requests for a model and parses the responses.

    The client validates inputs against the model's config (names, dtypes)
    before sending, which is exactly the kind of mistake that otherwise only
    surfaces as an opaque 400 from a running server.
    """

    def __init__(self, config: ModelConfig, transport: Transport):
        self.config = config
        self.transport = transport

    def _validate_inputs(self, inputs: Sequence[InferInput]) -> None:
        expected = {spec.name: spec for spec in self.config.inputs}
        given = {inp.name for inp in inputs}
        missing = set(expected) - given
        if missing:
            raise InferenceError(
                f"Missing required inputs for model {self.config.name!r}: {sorted(missing)}"
            )
        unexpected = given - set(expected)
        if unexpected:
            raise InferenceError(
                f"Unknown inputs for model {self.config.name!r}: {sorted(unexpected)}"
            )
        for inp in inputs:
            spec = expected[inp.name]
            want = spec.numpy_dtype
            got = inp.data.dtype.name
            if want != got:
                raise InferenceError(
                    f"Input {inp.name!r} dtype mismatch: config wants {want}, got {got}"
                )
            # Validate the non-batch dims match the config dims. Triton folds a
            # leading batch dim when max_batch_size > 0.
            data_dims = list(inp.data.shape)
            if self.config.max_batch_size > 0:
                if len(data_dims) < 1:
                    raise InferenceError(
                        f"Input {inp.name!r} needs a leading batch dim"
                    )
                data_dims = data_dims[1:]
            if [int(x) for x in data_dims] != [int(x) for x in spec.dims]:
                raise InferenceError(
                    f"Input {inp.name!r} shape mismatch: config dims {spec.dims}, "
                    f"got non-batch dims {data_dims}"
                )

    def build_request(
        self, inputs: Sequence[InferInput], outputs: Sequence[str] | None = None
    ) -> Dict[str, Any]:
        """Build the KServe v2 inference request body."""
        self._validate_inputs(inputs)
        body: Dict[str, Any] = {
            "inputs": [inp.to_v2() for inp in inputs],
        }
        requested = list(outputs) if outputs is not None else [o.name for o in self.config.outputs]
        body["outputs"] = [{"name": name} for name in requested]
        return body

    def parse_response(self, body: Dict[str, Any]) -> InferResult:
        """Parse a KServe v2 inference response into numpy arrays."""
        if "outputs" not in body:
            raise InferenceError("Response missing 'outputs' field")
        model_name = body.get("model_name", self.config.name)
        outputs: Dict[str, np.ndarray] = {}
        for out in body["outputs"]:
            name = out["name"]
            datatype = out["datatype"]
            shape = out["shape"]
            if datatype not in TRITON_DATATYPE_TO_NUMPY:
                raise InferenceError(f"Unknown output datatype {datatype!r}")
            np_dtype = TRITON_DATATYPE_TO_NUMPY[datatype]
            flat = np.asarray(out["data"], dtype=np_dtype)
            outputs[name] = flat.reshape(shape)
        return InferResult(model_name=model_name, outputs=outputs)

    def infer(
        self,
        inputs: Sequence[InferInput],
        outputs: Sequence[str] | None = None,
        headers: Dict[str, str] | None = None,
    ) -> InferResult:
        body = self.build_request(inputs, outputs)
        response = self.transport.infer(
            self.config.name, body, headers or {"Content-Type": "application/json"}
        )
        return self.parse_response(response)
