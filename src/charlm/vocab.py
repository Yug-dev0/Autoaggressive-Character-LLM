"""Character vocabulary and corpus statistics utilities."""
from __future__ import annotations

import pathlib
from dataclasses import dataclass
from typing import Any, Iterable, Sequence


DEFAULT_DATA_PATH = pathlib.Path(__file__).resolve().parents[2] / "data" / "names.txt"


@dataclass(frozen=True)
class CharVocab:
    """Bidirectional character-to-index mapping with `.` reserved at index 0."""

    stoi: dict[str, int]
    itos: dict[int, str]
    pad_token: str = "."

    @property
    def size(self) -> int:
        return len(self.itos)

    @classmethod
    def from_words(cls, words: Iterable[str], boundary_token: str = ".") -> "CharVocab":
        chars = sorted({ch for w in words for ch in w if ch != boundary_token})
        stoi = {boundary_token: 0}
        for idx, ch in enumerate(chars, start=1):
            stoi[ch] = idx
        itos = {idx: ch for ch, idx in stoi.items()}
        return cls(stoi=stoi, itos=itos, pad_token=boundary_token)

    @classmethod
    def from_file(cls, path: str | pathlib.Path | None = None) -> tuple["CharVocab", list[str]]:
        target = pathlib.Path(path) if path else DEFAULT_DATA_PATH
        with target.open("r", encoding="utf-8") as handle:
            words = [line.strip() for line in handle if line.strip()]
        return cls.from_words(words), words

    def encode(self, text: str, add_eos: bool = False) -> list[int]:
        unknown = [ch for ch in text if ch not in self.stoi]
        if unknown:
            raise KeyError(f"Unknown character(s) for vocabulary: {unknown!r}")
        ids = [self.stoi[ch] for ch in text]
        if add_eos:
            ids.append(self.stoi[self.pad_token])
        return ids

    def decode(self, ids: Sequence[int], stop_at_eos: bool = True) -> str:
        chars: list[str] = []
        eos_id = self.stoi[self.pad_token]
        for idx in ids:
            if stop_at_eos and idx == eos_id:
                break
            chars.append(self.itos[int(idx)])
        return "".join(chars)

    def to_dict(self) -> dict[str, Any]:
        return {"stoi": dict(self.stoi), "pad_token": self.pad_token}

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "CharVocab":
        stoi = {str(k): int(v) for k, v in payload["stoi"].items()}
        itos = {int(v): str(k) for k, v in stoi.items()}
        return cls(stoi=stoi, itos=itos, pad_token=str(payload.get("pad_token", ".")))


def corpus_summary(words: Sequence[str]) -> dict[str, Any]:
    """Return summary counts for a word corpus."""
    lengths = [len(w) for w in words]
    vocab = CharVocab.from_words(words)
    return {
        "num_words": len(words),
        "vocab_size": vocab.size,
        "min_length": min(lengths) if lengths else 0,
        "max_length": max(lengths) if lengths else 0,
        "mean_length": round(sum(lengths) / len(lengths), 3) if lengths else 0.0,
    }
