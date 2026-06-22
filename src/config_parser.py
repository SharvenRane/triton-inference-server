"""Parser for Triton model configuration files (config.pbtxt).

Triton stores model configs in protobuf text format. We do not depend on the
generated protobuf classes here, because we want this to run offline without
the tritonclient or tensorflow protobuf wheels. Instead this module implements
a small recursive descent parser for the subset of the text format that real
Triton config.pbtxt files use: scalars, quoted strings, enums (bare
identifiers), nested messages with braces, and repeated fields (a field name
appearing more than once becomes a list).

The result is a plain nested dict / list structure, plus a few typed wrapper
classes (ModelConfig, TensorSpec) that give convenient, validated access to the
parts a client actually needs: name, platform, max_batch_size, inputs and
outputs.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Union


# Triton data type names (the data_type enum values in model_config.proto).
# We map them to numpy-style dtype strings so the client can build buffers.
TRITON_TO_NUMPY = {
    "TYPE_BOOL": "bool",
    "TYPE_UINT8": "uint8",
    "TYPE_UINT16": "uint16",
    "TYPE_UINT32": "uint32",
    "TYPE_UINT64": "uint64",
    "TYPE_INT8": "int8",
    "TYPE_INT16": "int16",
    "TYPE_INT32": "int32",
    "TYPE_INT64": "int64",
    "TYPE_FP16": "float16",
    "TYPE_FP32": "float32",
    "TYPE_FP64": "float64",
    "TYPE_STRING": "object",
}


class ConfigParseError(ValueError):
    """Raised when a config.pbtxt cannot be parsed."""


# ---------------------------------------------------------------------------
# Tokenizer
# ---------------------------------------------------------------------------

class _Token:
    __slots__ = ("kind", "value", "pos")

    def __init__(self, kind: str, value: str, pos: int):
        self.kind = kind
        self.value = value
        self.pos = pos

    def __repr__(self) -> str:  # pragma: no cover - debug helper
        return f"Token({self.kind!r}, {self.value!r})"


def _tokenize(text: str) -> List[_Token]:
    tokens: List[_Token] = []
    i = 0
    n = len(text)
    while i < n:
        c = text[i]
        # Whitespace
        if c in " \t\r\n":
            i += 1
            continue
        # Comments run to end of line.
        if c == "#":
            while i < n and text[i] != "\n":
                i += 1
            continue
        # Structural punctuation.
        if c in "{}[]:,":
            tokens.append(_Token("punct", c, i))
            i += 1
            continue
        # Quoted string (double quotes, with backslash escapes).
        if c == '"':
            j = i + 1
            buf = []
            while j < n and text[j] != '"':
                if text[j] == "\\" and j + 1 < n:
                    nxt = text[j + 1]
                    escape = {"n": "\n", "t": "\t", "r": "\r", '"': '"', "\\": "\\"}
                    buf.append(escape.get(nxt, nxt))
                    j += 2
                    continue
                buf.append(text[j])
                j += 1
            if j >= n:
                raise ConfigParseError(f"Unterminated string starting at {i}")
            tokens.append(_Token("string", "".join(buf), i))
            i = j + 1
            continue
        # Bare token: identifier, number, enum, bool. Read until a delimiter.
        j = i
        while j < n and text[j] not in " \t\r\n{}[]:,#\"":
            j += 1
        tokens.append(_Token("ident", text[i:j], i))
        i = j
    return tokens


# ---------------------------------------------------------------------------
# Parser
# ---------------------------------------------------------------------------

def _coerce_scalar(raw: str) -> Union[bool, int, float, str]:
    """Turn a bare token into a Python scalar, falling back to str (enum)."""
    if raw == "true":
        return True
    if raw == "false":
        return False
    # Integer
    try:
        return int(raw)
    except ValueError:
        pass
    # Float
    try:
        return float(raw)
    except ValueError:
        pass
    # Enum / identifier stays a string.
    return raw


class _Parser:
    def __init__(self, tokens: List[_Token]):
        self.tokens = tokens
        self.idx = 0

    def _peek(self) -> _Token | None:
        if self.idx < len(self.tokens):
            return self.tokens[self.idx]
        return None

    def _next(self) -> _Token:
        tok = self._peek()
        if tok is None:
            raise ConfigParseError("Unexpected end of input")
        self.idx += 1
        return tok

    def parse_message(self, top_level: bool = False) -> Dict[str, Any]:
        """Parse a sequence of `field: value` / `field { ... }` pairs."""
        result: Dict[str, Any] = {}
        while True:
            tok = self._peek()
            if tok is None:
                if top_level:
                    break
                raise ConfigParseError("Unexpected end of input inside message")
            if tok.kind == "punct" and tok.value == "}":
                break
            if tok.kind != "ident":
                raise ConfigParseError(
                    f"Expected field name, got {tok.kind} {tok.value!r} at {tok.pos}"
                )
            field_name = self._next().value
            value = self._parse_field_value()
            self._assign(result, field_name, value)
        return result

    def _parse_field_value(self) -> Any:
        tok = self._peek()
        if tok is None:
            raise ConfigParseError("Expected value, got end of input")
        # Nested message without a colon:  name { ... }
        if tok.kind == "punct" and tok.value == "{":
            self._next()
            msg = self.parse_message()
            close = self._next()
            if not (close.kind == "punct" and close.value == "}"):
                raise ConfigParseError("Expected '}' to close message")
            return msg
        # Colon then a value.
        if tok.kind == "punct" and tok.value == ":":
            self._next()
            return self._parse_scalar_or_list()
        # Some pbtxt allow `field { ... }` and `field: { ... }`; also handle
        # the case where after a field name we directly see a list.
        if tok.kind == "punct" and tok.value == "[":
            return self._parse_list()
        raise ConfigParseError(
            f"Expected ':' or '{{' after field name, got {tok.value!r} at {tok.pos}"
        )

    def _parse_scalar_or_list(self) -> Any:
        tok = self._peek()
        if tok is None:
            raise ConfigParseError("Expected scalar, got end of input")
        if tok.kind == "punct" and tok.value == "[":
            return self._parse_list()
        if tok.kind == "punct" and tok.value == "{":
            self._next()
            msg = self.parse_message()
            close = self._next()
            if not (close.kind == "punct" and close.value == "}"):
                raise ConfigParseError("Expected '}' to close message")
            return msg
        if tok.kind == "string":
            return self._next().value
        if tok.kind == "ident":
            return _coerce_scalar(self._next().value)
        raise ConfigParseError(f"Unexpected token {tok.value!r} at {tok.pos}")

    def _parse_list(self) -> List[Any]:
        opening = self._next()
        assert opening.value == "["
        items: List[Any] = []
        while True:
            tok = self._peek()
            if tok is None:
                raise ConfigParseError("Unterminated list")
            if tok.kind == "punct" and tok.value == "]":
                self._next()
                break
            if tok.kind == "punct" and tok.value == ",":
                self._next()
                continue
            items.append(self._parse_scalar_or_list())
        return items

    @staticmethod
    def _assign(result: Dict[str, Any], name: str, value: Any) -> None:
        """Repeated fields collapse to a list as Triton's text format does."""
        if name in result:
            existing = result[name]
            if isinstance(existing, list) and not _looks_like_dims(value):
                existing.append(value)
            else:
                result[name] = [existing, value]
        else:
            result[name] = value


def _looks_like_dims(value: Any) -> bool:
    # A list value that is itself the field value (e.g. dims: [3, 224, 224])
    # should not be merged element by element with a prior occurrence.
    return isinstance(value, list)


def parse_pbtxt(text: str) -> Dict[str, Any]:
    """Parse config.pbtxt text into a nested dict."""
    tokens = _tokenize(text)
    parser = _Parser(tokens)
    return parser.parse_message(top_level=True)


# ---------------------------------------------------------------------------
# Typed wrappers
# ---------------------------------------------------------------------------

@dataclass
class TensorSpec:
    name: str
    data_type: str
    dims: List[int]

    @property
    def numpy_dtype(self) -> str:
        if self.data_type not in TRITON_TO_NUMPY:
            raise ConfigParseError(f"Unknown Triton data_type: {self.data_type}")
        return TRITON_TO_NUMPY[self.data_type]

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "TensorSpec":
        if "name" not in d:
            raise ConfigParseError("Tensor spec missing 'name'")
        if "data_type" not in d:
            raise ConfigParseError(f"Tensor {d.get('name')!r} missing 'data_type'")
        dims = d.get("dims", [])
        if isinstance(dims, int):
            dims = [dims]
        dims = [int(x) for x in dims]
        return cls(name=str(d["name"]), data_type=str(d["data_type"]), dims=dims)


@dataclass
class ModelConfig:
    name: str
    platform: str
    max_batch_size: int
    inputs: List[TensorSpec] = field(default_factory=list)
    outputs: List[TensorSpec] = field(default_factory=list)
    raw: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "ModelConfig":
        if "name" not in d:
            raise ConfigParseError("Model config missing 'name'")
        platform = str(d.get("platform", d.get("backend", "")))
        max_batch = int(d.get("max_batch_size", 0))

        def _as_list(v: Any) -> List[Dict[str, Any]]:
            if v is None:
                return []
            if isinstance(v, list):
                return v
            return [v]

        inputs = [TensorSpec.from_dict(x) for x in _as_list(d.get("input"))]
        outputs = [TensorSpec.from_dict(x) for x in _as_list(d.get("output"))]
        return cls(
            name=str(d["name"]),
            platform=platform,
            max_batch_size=max_batch,
            inputs=inputs,
            outputs=outputs,
            raw=d,
        )

    @classmethod
    def from_pbtxt(cls, text: str) -> "ModelConfig":
        return cls.from_dict(parse_pbtxt(text))

    def input(self, name: str) -> TensorSpec:
        for spec in self.inputs:
            if spec.name == name:
                return spec
        raise KeyError(f"No input named {name!r} in model {self.name!r}")

    def output(self, name: str) -> TensorSpec:
        for spec in self.outputs:
            if spec.name == name:
                return spec
        raise KeyError(f"No output named {name!r} in model {self.name!r}")
