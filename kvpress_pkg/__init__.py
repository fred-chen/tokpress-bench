"""kvpress -- engine-aware probing layer around tokspress.

tokpress sends the deterministic requests and archives raw replies; kvpress
detects the inference engine behind an OpenAI-compatible endpoint, collects
engine telemetry, attributes cache tiers from the archived raw blocks and can
perform gated control actions.

Only SGLang and vLLM are supported in this version.  Anything else is
reported as unknown and refused, never silently downgraded.
"""

__version__ = "0.1.0"
ANALYSIS_SCHEMA = "kvpress.analysis/1"
