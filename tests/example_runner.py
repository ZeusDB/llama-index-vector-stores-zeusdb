# tests/example_runner.py
"""Run one example with stand-ins in place of OpenAI and dotenv.

    python example_runner.py <example.py>

`dotenv.load_dotenv` does nothing, so no `.env` file is read.
`OpenAIEmbedding` returns a deterministic embedding of 1536 dimensions, a bag
of hashed words at unit length, so texts that share words lie close together.
`OpenAI` returns LlamaIndex's `MockLLM`. No API key is read, and nothing
leaves the machine.
"""

from __future__ import annotations

import hashlib
import math
import re
import runpy
import sys
import types
from typing import Any

from llama_index.core.base.embeddings.base import BaseEmbedding
from llama_index.core.llms import MockLLM


class StandInEmbedding(BaseEmbedding):
    dim: int = 1536

    def _vector(self, text: str) -> list[float]:
        v = [0.0] * self.dim
        for word in re.findall(r"[a-z0-9]+", text.lower()):
            digest = hashlib.sha256(word.encode("utf-8")).digest()
            v[int.from_bytes(digest[:4], "little") % self.dim] += (
                1.0 if digest[4] & 1 else -1.0
            )
        n = math.sqrt(sum(x * x for x in v))
        if n == 0:
            v[0] = 1.0
            return v
        return [x / n for x in v]

    def _get_query_embedding(self, query: str) -> list[float]:
        return self._vector(query)

    async def _aget_query_embedding(self, query: str) -> list[float]:
        return self._vector(query)

    def _get_text_embedding(self, text: str) -> list[float]:
        return self._vector(text)


def openai_embedding(*args: Any, **kwargs: Any) -> StandInEmbedding:
    return StandInEmbedding(model_name="stand-in")


def openai_llm(*args: Any, **kwargs: Any) -> MockLLM:
    return MockLLM()


def install(name: str, **attributes: Any) -> None:
    module = types.ModuleType(name)
    module.__path__ = []
    for key, value in attributes.items():
        setattr(module, key, value)
    sys.modules[name] = module
    parent, _, child = name.rpartition(".")
    if parent in sys.modules:
        setattr(sys.modules[parent], child, module)


def main() -> None:
    install("dotenv", load_dotenv=lambda *args, **kwargs: False)
    for parent in ("llama_index.embeddings", "llama_index.llms"):
        try:
            __import__(parent)
        except ImportError:
            install(parent)
    install("llama_index.embeddings.openai", OpenAIEmbedding=openai_embedding)
    install("llama_index.llms.openai", OpenAI=openai_llm)
    example = sys.argv[1]
    sys.argv = [example]
    runpy.run_path(example, run_name="__main__")


if __name__ == "__main__":
    main()
