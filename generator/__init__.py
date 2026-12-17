"""Member B's generator: generate(detected) -> (workflow_yaml_text, retries)."""
from .core import (
    MAX_RETRIES,
    MODEL,
    PROMPT_VERSION,
    GeneratorInfraError,
    generate,
    generate_detailed,
    model_digest,
    prompt_version,
    settings,
)

__all__ = [
    "MAX_RETRIES", "MODEL", "PROMPT_VERSION", "GeneratorInfraError",
    "generate", "generate_detailed", "model_digest", "prompt_version", "settings",
]
