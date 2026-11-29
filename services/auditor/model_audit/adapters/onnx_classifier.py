"""Validation and CPU inference for the supported ONNX classifier profile."""

import math

import numpy as np
import onnx
import onnxruntime as ort
from google.protobuf.message import DecodeError
from onnx import AttributeProto, TensorProto
from onnx.onnx_cpp2py_export.checker import ValidationError

from ..domain import MAX_FEATURES, InvalidInput

MAX_MODEL_BYTES = 10 * 1024 * 1024
BATCH_ROWS = 512
OPERATORS = {
    "": {
        "Abs", "Add", "ArgMax", "Cast", "Clip", "Concat", "Div", "Exp", "Gather",
        "Gemm", "Greater", "GreaterOrEqual", "Identity", "Less", "Log", "MatMul",
        "Max", "Min", "Mul", "Neg", "Relu", "Sigmoid", "Softmax", "Squeeze",
        "Sub", "Tanh", "Transpose", "Unsqueeze", "Where",
    },
    "ai.onnx.ml": {"LinearClassifier", "TreeEnsembleClassifier"},
}
LABEL_TYPES = {"tensor(int64)", "tensor(int32)", "tensor(string)", "tensor(bool)"}


def validate_tensor(tensor):
    if tensor.external_data or tensor.data_location != TensorProto.DEFAULT:
        raise InvalidInput("ONNX tensors must embed their data in the model.")
    if len(tensor.dims) > 4 or math.prod(tensor.dims) > 1_000_000:
        raise InvalidInput("An ONNX tensor exceeds the supported size or rank.")


def load_session(model_bytes):
    if not model_bytes or len(model_bytes) > MAX_MODEL_BYTES:
        raise InvalidInput("The ONNX model is empty or exceeds the model size limit.")
    try:
        model = onnx.load_model_from_string(model_bytes)
    except (DecodeError, ValueError) as error:
        raise InvalidInput("The model is not a valid ONNX file.") from error
    if not model.HasField("graph") or not 3 <= model.ir_version <= 10:
        raise InvalidInput("The model needs an ONNX graph with IR version 3–10.")
    if model.functions or model.training_info:
        raise InvalidInput("ONNX functions and training graphs are outside the supported profile.")
    if len(model.graph.node) > 256 or model.graph.sparse_initializer:
        raise InvalidInput("The ONNX graph exceeds the supported size or uses sparse data.")
    opsets = {"": (9, 21), "ai.onnx.ml": (1, 3)}
    domains = set()
    for opset in model.opset_import:
        limits = opsets.get(opset.domain)
        if limits is None or not limits[0] <= opset.version <= limits[1] or opset.domain in domains:
            raise InvalidInput("Use ONNX opset 9–21 and optional ONNX-ML opset 1–3.")
        domains.add(opset.domain)
    if "" not in domains:
        raise InvalidInput("The default ONNX opset is required.")
    for initializer in model.graph.initializer:
        validate_tensor(initializer)
    for node in model.graph.node:
        if node.domain not in domains or node.op_type not in OPERATORS[node.domain]:
            raise InvalidInput("The model uses an operator outside the supported ONNX profile.")
        for attribute in node.attribute:
            if attribute.type == AttributeProto.TENSOR:
                validate_tensor(attribute.t)
            elif attribute.type == AttributeProto.TENSORS:
                for tensor in attribute.tensors:
                    validate_tensor(tensor)
            elif attribute.type in {
                AttributeProto.GRAPH, AttributeProto.GRAPHS, AttributeProto.SPARSE_TENSOR,
                AttributeProto.SPARSE_TENSORS, AttributeProto.TYPE_PROTO, AttributeProto.TYPE_PROTOS,
            }:
                raise InvalidInput("The model uses an unsupported ONNX attribute.")

    options = ort.SessionOptions()
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    options.enable_cpu_mem_arena = False
    options.enable_mem_pattern = False
    options.log_severity_level = 4
    try:
        onnx.checker.check_model(model)
        session = ort.InferenceSession(model_bytes, options, providers=["CPUExecutionProvider"])
    except (ValidationError, RuntimeError, ValueError, ort.capi.onnxruntime_pybind11_state.Fail,
            ort.capi.onnxruntime_pybind11_state.InvalidArgument,
            ort.capi.onnxruntime_pybind11_state.InvalidGraph,
            ort.capi.onnxruntime_pybind11_state.InvalidProtobuf,
            ort.capi.onnxruntime_pybind11_state.NotImplemented) as error:
        raise InvalidInput("The ONNX graph could not be validated or loaded.") from error

    inputs = session.get_inputs()
    if len(inputs) != 1:
        raise InvalidInput("The model needs one float32 input shaped [rows, features].")
    item = inputs[0]
    if (item.type != "tensor(float)" or len(item.shape) != 2
            or isinstance(item.shape[0], int) or not isinstance(item.shape[1], int)
            or not 1 <= item.shape[1] <= MAX_FEATURES):
        raise InvalidInput(f"Use a dynamic batch dimension and 1–{MAX_FEATURES} float32 features.")
    if not any(is_label_output(output) for output in session.get_outputs()):
        raise InvalidInput("The graph needs a class label output shaped [rows].")
    return session


def is_label_output(output):
    return (
        output.type in LABEL_TYPES and isinstance(output.shape, list) and len(output.shape) == 1
        and not isinstance(output.shape[0], int)
    )


class OnnxClassifier:
    def __init__(self, model_bytes):
        self.session = load_session(model_bytes)
        self.feature_width = self.session.get_inputs()[0].shape[1]
        self.label_outputs = [
            output.name for output in self.session.get_outputs() if is_label_output(output)
        ]

    def predict(self, label_output, values):
        return predict(self.session, label_output, values)


def inspect(model_bytes):
    session = load_session(model_bytes)

    def describe(item):
        return {"name": item.name, "type": item.type, "shape": item.shape or []}

    return {
        "inputs": [describe(item) for item in session.get_inputs()],
        "outputs": [describe(item) for item in session.get_outputs()],
    }


def label_text(value):
    return str(value)


def predict(session, label_output, values):
    input_name = session.get_inputs()[0].name
    predictions = []
    for start in range(0, len(values), BATCH_ROWS):
        batch = values[start:start + BATCH_ROWS]
        try:
            result = session.run([label_output], {input_name: batch})[0]
        except (RuntimeError, ValueError, ort.capi.onnxruntime_pybind11_state.Fail,
                ort.capi.onnxruntime_pybind11_state.RuntimeException,
                ort.capi.onnxruntime_pybind11_state.InvalidArgument) as error:
            raise InvalidInput("The model could not score the provided feature values.") from error
        if not isinstance(result, np.ndarray) or result.shape != (len(batch),):
            raise InvalidInput("The model must return exactly one class label per row.")
        labels = [label_text(value) for value in result]
        if any(not label or len(label) > 100 for label in labels):
            raise InvalidInput("The model returned an empty or oversized class label.")
        predictions.extend(labels)
    return np.asarray(predictions, dtype=str)
