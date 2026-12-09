"""Text embeddings, computed locally on CPU.

fastembed runs the models with ONNX Runtime (no PyTorch), so the whole thing
fits in the 512 MB of a free hosting plan and costs nothing per query.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any, Protocol

import numpy as np

# Models that fastembed does not ship but that can be loaded from their ONNX
# export on Hugging Face. multilingual-e5-small: 118M parameters, 384
# dimensions, trained for retrieval in ~100 languages. The Xenova export is
# quantized to int8: ~4x smaller in memory, which matters on a 512 MB server.
CUSTOM_MODELS: dict[str, dict[str, Any]] = {
    "intfloat/multilingual-e5-small": {"dim": 384, "file": "onnx/model.onnx"},
    "Xenova/multilingual-e5-small": {"dim": 384, "file": "onnx/model_quantized.onnx"},
}


class Embedder(Protocol):
    name: str
    dim: int

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray: ...

    def embed_query(self, text: str) -> np.ndarray: ...


@dataclass
class FastEmbedder:
    name: str = "Xenova/multilingual-e5-small"
    batch_size: int = 32
    _model: Any = field(default=None, repr=False)
    dim: int = 0

    def __post_init__(self) -> None:
        from fastembed import TextEmbedding

        if self.name in CUSTOM_MODELS:
            _register_custom(self.name)
        self._model = TextEmbedding(self.name)
        self.dim = int(len(next(iter(self._model.embed(["dim"])))))

    @property
    def _e5(self) -> bool:
        # E5 models were trained with these prefixes; leaving them out costs
        # several points of recall.
        return "e5" in self.name.lower()

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        if self._e5:
            texts = [f"passage: {t}" for t in texts]
        return np.array(list(self._model.embed(list(texts), batch_size=self.batch_size)), dtype=np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        if self._e5:
            text = f"query: {text}"
        return np.array(next(iter(self._model.embed([text]))), dtype=np.float32)


@lru_cache
def _register_custom(name: str) -> None:
    from fastembed import TextEmbedding
    from fastembed.common.model_description import ModelSource, PoolingType

    spec = CUSTOM_MODELS[name]
    if any(m["model"] == name for m in TextEmbedding.list_supported_models()):
        return
    TextEmbedding.add_custom_model(
        model=name,
        pooling=PoolingType.MEAN,
        normalization=True,
        sources=ModelSource(hf=name),
        dim=spec["dim"],
        model_file=spec["file"],
    )


@dataclass
class HashEmbedder:
    """Bag-of-words hashed into a fixed vector. No model to download.

    Used by the tests, and in the benchmark as a "no semantics" floor:
    a real embedding model has to beat it clearly to earn its place.
    """

    name: str = "hash"
    dim: int = 256

    def _vec(self, text: str) -> np.ndarray:
        v = np.zeros(self.dim, dtype=np.float32)
        for token in re.findall(r"\w+", text.lower()):
            h = int.from_bytes(hashlib.md5(token.encode()).digest()[:4], "little")
            v[h % self.dim] += 1.0
        n = np.linalg.norm(v)
        return v / n if n else v

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        return np.stack([self._vec(t) for t in texts]) if texts else np.zeros((0, self.dim), np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        return self._vec(text)


@lru_cache
def get_embedder(name: str) -> Embedder:
    if name == "hash":
        return HashEmbedder()
    return FastEmbedder(name)
