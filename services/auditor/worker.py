"""One isolated inference job, communicating only through inherited pipes."""

import codecs
import json
import struct
import sys

import numpy.ma  # NumPy loads this lazily when comparing unique values.

from model_audit.adapters.csv_dataset import read_dataset
from model_audit.adapters.onnx_classifier import MAX_MODEL_BYTES, OnnxClassifier, inspect
from model_audit.application import run_audit
from model_audit.domain import InvalidInput
from sandbox import restrict_process

MAX_CONFIG_BYTES = 16 * 1024
FRAME = struct.Struct("!I")


def read_frame(maximum):
    stream = sys.stdin.buffer
    prefix = stream.read(FRAME.size)
    if len(prefix) != FRAME.size:
        raise RuntimeError("Missing worker message length.")
    size, = FRAME.unpack(prefix)
    if size > maximum:
        raise InvalidInput("The supplied file or configuration exceeds its size limit.")
    data = stream.read(size)
    if len(data) != size:
        raise RuntimeError("Worker message ended early.")
    return data


def main():
    # Load the codec before the filesystem becomes inaccessible.
    codecs.lookup("utf-8-sig")
    restrict_process()
    try:
        model_bytes = read_frame(MAX_MODEL_BYTES)
        if sys.argv[1] == "inspect":
            result = inspect(model_bytes)
        else:
            config = json.loads(read_frame(MAX_CONFIG_BYTES))
            evaluation = read_frame(MAX_MODEL_BYTES)
            shifted = read_frame(MAX_MODEL_BYTES)
            result = run_audit(
                model_bytes, evaluation, shifted or None, config,
                load_classifier=OnnxClassifier, read_cohort=read_dataset,
            )
    except (InvalidInput, json.JSONDecodeError) as error:
        message = str(error) if isinstance(error, InvalidInput) else "The configuration is not valid JSON."
        result = {"error": {"code": "invalid_model" if sys.argv[1] == "inspect" else "invalid_audit",
                            "message": message}}
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
