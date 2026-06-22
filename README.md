# triton-inference-server

A small, working example of a Triton Inference Server model repository together
with a Python client. The repository layout, the `config.pbtxt`, and the client
request and response handling are all real. The only thing faked is the server
itself, so the whole project runs offline with no GPU, no network, and no large
downloads.

## Why this exists

Triton serves models behind a standard protocol (KServe v2). In a real
deployment you point the server at a model repository on disk, it reads each
model's `config.pbtxt`, loads the version artifact, and answers inference
requests over HTTP or gRPC. The two places people get wrong are the repository
layout and the request shape. This project makes both of those concrete and
puts them under test.

## Repository layout

Triton expects a fixed directory shape. Here is the one in this repo:

```
model_repository/
  add_sub/
    config.pbtxt
    1/
      model.onnx
```

The model directory name (`add_sub`) is the model name. Numeric subdirectories
are versions. Triton picks the highest version by default. The `config.pbtxt`
declares the platform, the batch behaviour, and the input and output tensors.

The example model takes two float32 tensors `INPUT0` and `INPUT1` of shape
`[4]` and returns `OUTPUT0 = INPUT0 + INPUT1` and `OUTPUT1 = INPUT0 - INPUT1`.
It is a genuine ONNX graph that ONNX Runtime executes, just small enough to
ship. Think of it as the stand in for a large pretrained model: the surrounding
architecture is exactly what you would use for something real.

## What the code does

`src/config_parser.py` parses the protobuf text format that `config.pbtxt`
uses, without depending on the generated protobuf classes. It handles quoted
strings, numbers, enums, nested messages, comments, and repeated fields. On top
of the raw parse it gives you typed views (`ModelConfig`, `TensorSpec`) and a
mapping from Triton data types to numpy dtypes.

`src/triton_client.py` builds KServe v2 inference requests and parses the
responses. Before it sends anything it validates the inputs against the model
config: the input names must match, the dtypes must match, and the non batch
dimensions must match the declared dims. Those are the mistakes that otherwise
show up only as an opaque error from a running server. The client talks to a
pluggable transport, so the same client works against a real HTTP server or
against a local stand in.

`src/local_transport.py` is that stand in. It loads the ONNX artifact from the
model repository, runs ONNX Runtime in process, and shapes the result into the
same v2 response a real server would return. Because it honours the same
`infer(model_name, body, headers)` contract as an HTTP transport, the client
cannot tell the difference, which is what lets the client be exercised end to
end with no server.

`src/build_model.py` writes the ONNX artifact. It is already built and checked
into `model_repository/add_sub/1/model.onnx`, but you can regenerate it.

## Running it

Build the model artifact (optional, it is already present):

```
python src/build_model.py
```

A minimal client call looks like this:

```python
import numpy as np
from config_parser import ModelConfig
from triton_client import TritonClient, InferInput
from local_transport import LocalOnnxTransport

cfg = ModelConfig.from_pbtxt(open("model_repository/add_sub/config.pbtxt").read())
client = TritonClient(cfg, LocalOnnxTransport("model_repository"))

a = np.ones((2, 4), dtype=np.float32)
b = np.ones((2, 4), dtype=np.float32) * 2
result = client.infer([InferInput("INPUT0", a), InferInput("INPUT1", b)])
print(result.as_numpy("OUTPUT0"))  # all 3.0
print(result.as_numpy("OUTPUT1"))  # all -1.0
```

To talk to a real Triton server instead, write a transport whose `infer` method
POSTs the body to `/v2/models/<name>/infer` and returns the parsed JSON. Nothing
else changes.

## Tests

```
python -m pytest tests/ -q
```

The tests cover two areas. First the config: that the repository layout is
valid, that the `config.pbtxt` parses, and that its declared inputs and outputs
match the actual ONNX graph. Second the client: that it builds a valid request
with the right shapes and datatypes, that it rejects missing inputs, unknown
inputs, dtype mismatches, and shape mismatches, and that it parses a stubbed
response back into numpy arrays. One end to end test runs the full path through
the local backend and checks the arithmetic the model computes.

## Notes

The local transport is the only stand in. The repository layout, the config
format, the v2 request and response shapes, and the validation logic are all
real and would carry over unchanged to a deployment against an actual Triton
server.
