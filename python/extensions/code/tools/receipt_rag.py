"""Fixed-token chunks, normalized BGE-M3 embeddings and cosine top-k."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

CHUNK_TOKENS = 384
OVERLAP = 64
TOP_K = 5


@dataclass(frozen=True)
class Chunk:
    path: str
    start: int
    end: int
    text: str

    def reference(self, score: float) -> dict:
        return {
            "id": f"{self.path}@{self.start}:{self.end}", "path": self.path,
            "token_range": [self.start, self.end], "source": self.text,
            "cosine": round(score, 5),
        }


class FixedChunkRAG:
    def __init__(self, model_path: Path):
        # Existing weights are reused in place. Embedding runs locally on CPU.
        from sentence_transformers import SentenceTransformer
        import torch

        torch.set_num_threads(4)
        self.model = SentenceTransformer(
            str(model_path.resolve(strict=True)), device="cpu", local_files_only=True,
        )
        self.model.max_seq_length = 512
        self.corpora: dict[tuple, tuple[list[Chunk], object]] = {}

    def _encode(self, texts: list[str]):
        return self.model.encode(texts, batch_size=12, normalize_embeddings=True,
                                 convert_to_numpy=True, show_progress_bar=False)

    def _corpus(self, root: Path, paths: tuple[str, ...]):
        files = [((root / name).read_text(encoding="utf-8"), name) for name in sorted(paths)]
        key = tuple((name, hashlib.sha256(text.encode()).hexdigest()) for text, name in files)
        if key not in self.corpora:
            chunks = []
            for text, path in files:
                offsets = self.model.tokenizer(
                    text, add_special_tokens=False, return_offsets_mapping=True,
                    verbose=False,
                )["offset_mapping"]
                for start in range(0, len(offsets), CHUNK_TOKENS - OVERLAP):
                    end = min(start + CHUNK_TOKENS, len(offsets))
                    # Include leading indentation and preserve original source characters.
                    left = 0 if start == 0 else offsets[start - 1][1]
                    right = len(text) if end == len(offsets) else offsets[end - 1][1]
                    chunks.append(Chunk(path, start, end, text[left:right]))
                    if end == len(offsets):
                        break
            vectors = self._encode([f"{chunk.path}\n{chunk.text}" for chunk in chunks])
            self.corpora[key] = (chunks, vectors)
        return self.corpora[key]

    def retrieve(self, root: Path, paths: tuple[str, ...], query: str) -> tuple[list[dict], int]:
        chunks, vectors = self._corpus(root, paths)
        q = self._encode([query])[0]
        scores = vectors @ q
        ranked = sorted(range(len(chunks)), key=lambda i: (-scores[i], i))
        return [chunks[i].reference(float(scores[i])) for i in ranked[:TOP_K]], len(chunks)
