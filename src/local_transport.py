"""An offline transport that executes a model repository locally.

This stands in for a running Triton server. It loads the ONNX model version
artifact from the model repository and runs ONNX Runtime, then shapes the
result into a KServe v2 inference response. The TritonClient cannot tell the
difference between this and a real HTTP transport, because both honour the same
``infer(model_name, body, headers) -> dict`` contract. That is what lets the
client logic be tested end to end with no server and no network.
"""

from __future__ import annotations

import glob
import os
from typing import Any, Dict

import numpy as np
import onnxruntime as ort

from triton_client import NUMPY_TO_TRITON_DATATYPE, TRITON_DATATYPE_TO_NUMPY


def _latest_version_dir(model_dir: str) -> str:
    versions = [
        d for d in glob.glob(os.path.join(model_dir, "*")) if os.path.isdir(d)
    ]
    numeric = [d for d in versions if os.path.basename(d).isdigit()]
    if not numeric:
        raise FileNotFoundError(f"No numeric version directory under {model_dir}")
    return max(numeric, key=lambda d: int(os.path.basename(d)))


class LocalOnnxTransport:
    """Runs the repository's ONNX model in-process as a fake Triton backend."""

    def __init__(self, repository_root: str):
        self.repository_root = repository_root
        self._sessions: Dict[str, ort.InferenceSession] = {}

    def _session(self, model_name: str) -> ort.InferenceSession:
        if model_name not in self._sessions:
            model_dir = os.path.join(self.repository_root, model_name)
            version_dir = _latest_version_dir(model_dir)
            onnx_path = os.path.join(version_dir, "model.onnx")
            if not os.path.exists(onnx_path):
                raise FileNotFoundError(f"Missing model artifact: {onnx_path}")
            self._sessions[model_name] = ort.InferenceSession(
                onnx_path, providers=["CPUExecutionProvider"]
            )
        return self._sessions[model_name]

    def infer(
        self, model_name: str, body: Dict[str, Any], headers: Dict[str, str]
    ) -> Dict[str, Any]:
        session = self._session(model_name)

        feeds: Dict[str, np.ndarray] = {}
        for inp in body["inputs"]:
            np_dtype = TRITON_DATATYPE_TO_NUMPY[inp["datatype"]]
            arr = np.asarray(inp["data"], dtype=np_dtype).reshape(inp["shape"])
            feeds[inp["name"]] = arr

        requested = [o["name"] for o in body.get("outputs", [])]
        output_names = requested or [o.name for o in session.get_outputs()]

        results = session.run(output_names, feeds)

        out_payload = []
        for name, arr in zip(output_names, results):
            arr = np.asarray(arr)
            dtype_name = arr.dtype.name
            out_payload.append(
                {
                    "name": name,
                    "shape": list(arr.shape),
                    "datatype": NUMPY_TO_TRITON_DATATYPE[dtype_name],
                    "data": arr.reshape(-1).tolist(),
                }
            )

        return {
            "model_name": model_name,
            "model_version": os.path.basename(
                _latest_version_dir(os.path.join(self.repository_root, model_name))
            ),
            "outputs": out_payload,
        }
