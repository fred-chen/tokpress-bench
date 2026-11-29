"""Engine adaptors; each module owns all engine-specific knowledge."""

from .base import Adaptor, Attribution, Capabilities, Telemetry
from .sglang import SGLangAdaptor
from .vllm import VLLMAdaptor

ADAPTORS = {"sglang": SGLangAdaptor, "vllm": VLLMAdaptor}


def adaptor_for(engine: str) -> Adaptor:
    try:
        return ADAPTORS[engine]()
    except KeyError:
        raise SystemExit("unsupported engine %r; this version supports: %s"
                         % (engine, ", ".join(sorted(ADAPTORS))))
