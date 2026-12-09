import os
import re
import time
import uuid
from pathlib import Path

from ..benchmark.datasets import canonical


def append(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as stream:
        stream.write(canonical(value) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def immutable(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = canonical(value)
    if path.exists():
        if path.read_text() != text:
            raise ValueError(f"Immutable artifact mismatch: {path}")
        return
    with path.open("x") as stream:
        stream.write(text)


def attempt(root):
    path = Path(root) / "attempts" / f"{time.time_ns()}-{uuid.uuid4().hex}"
    path.mkdir(parents=True)
    return path


def classify(error, log=""):
    if getattr(error, "failure_kind", None) == "transient_failure":
        return "transient_failure"
    message = (str(error) + "\n" + log).lower()
    if re.search(r"\boom\b|out of memory|insufficient memory", message):
        return "oom"
    if isinstance(error, TimeoutError) or "timed out" in message:
        return "timeout"
    if "accuracy" in message:
        return "accuracy_failure"
    if (
        isinstance(error, ValueError)
        or "validationerror" in message
        or "notimplementederror" in message
    ):
        return "configuration_error"
    if "connection" in message or "temporar" in message:
        return "transient_failure"
    return "crash"
