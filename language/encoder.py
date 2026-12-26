"""Lightweight bilingual (Chinese / English) semantic language encoder.

Uses frozen pretrained BAAI/bge-small-zh-v1.5 stored under:
  /home/violet/WorkSpace/Data/Embodied_AI/Unitree_G1/pretrained_models/bge-small-zh-v1.5
Outputs L2-normalized 512-dim float32 embeddings with an in-memory cache so
online closed-loop planning incurs ~0 ms language overhead per step.
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Sequence

import numpy as np
import torch

DEFAULT_BGE_DIR = Path(
    os.environ.get(
        "UNITREE_DATA_ROOT",
        "/home/violet/WorkSpace/Data/Embodied_AI/Unitree_G1",
    )
) / "pretrained_models" / "bge-small-zh-v1.5"
DEFAULT_BGE_INT8_PT = Path(__file__).resolve().parents[1] / "checkpoints" / "bge_small_zh_int8" / "model_int8_dynamic.pt"


class LanguageEncoder:
    """Encodes natural language instructions into fixed 512-D normalized embeddings."""

    def __init__(
        self,
        model_dir: str | Path | None = None,
        device: str = "cpu",
        dim: int = 512,
        allow_fallback: bool = True,
        prefer_int8: bool = True,
    ) -> None:
        self.model_dir = Path(model_dir) if model_dir is not None else DEFAULT_BGE_DIR
        self.device = device
        self.dim = int(dim)
        self._cache: dict[str, np.ndarray] = {}
        self.backend = "fallback_ngram"
        self._tokenizer = None
        self._model = None

        if (self.model_dir / "config.json").is_file():
            try:
                from transformers import AutoModel, AutoTokenizer

                self._tokenizer = AutoTokenizer.from_pretrained(str(self.model_dir), local_files_only=True)
                self._model = AutoModel.from_pretrained(str(self.model_dir), local_files_only=True)
                self._model.eval()
                for p in self._model.parameters():
                    p.requires_grad_(False)
                if prefer_int8 and str(self.device) == "cpu" and DEFAULT_BGE_INT8_PT.is_file():
                    try:
                        q_blob = torch.load(DEFAULT_BGE_INT8_PT, map_location="cpu", weights_only=False)
                        q_model = torch.ao.quantization.quantize_dynamic(
                            self._model, {torch.nn.Linear}, dtype=torch.qint8
                        ).eval()
                        q_model.load_state_dict(q_blob["state_dict"], strict=True)
                        self._model = q_model
                        self.backend = f"bge-small-zh-v1.5-int8 ({DEFAULT_BGE_INT8_PT.name})"
                    except Exception:
                        self._model.to(self.device)
                        self.backend = f"bge-small-zh-v1.5 ({self.model_dir})"
                else:
                    self._model.to(self.device)
                    self.backend = f"bge-small-zh-v1.5 ({self.model_dir})"
                hidden = int(getattr(self._model.config, "hidden_size", 512))
                self.dim = hidden
            except Exception as exc:
                if not allow_fallback:
                    raise RuntimeError(f"Failed to load BGE encoder from {self.model_dir}: {exc}") from exc
                self.backend = f"fallback_ngram (load_error={type(exc).__name__})"
        elif not allow_fallback:
            raise FileNotFoundError(f"Language model directory not found: {self.model_dir}")

    @staticmethod
    def _fallback_embed(text: str, dim: int) -> np.ndarray:
        """Deterministic multilingual character-trigram signed projection (offline fallback)."""
        vec = np.zeros(dim, dtype=np.float32)
        cleaned = f" {text.strip().lower()} "
        grams: list[str] = []
        for n in (1, 2, 3):
            for i in range(max(0, len(cleaned) - n + 1)):
                grams.append(cleaned[i : i + n])
        for g in grams:
            digest = hashlib.blake2b(g.encode("utf-8"), digest_size=8).digest()
            idx = int.from_bytes(digest[:4], "little") % dim
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            vec[idx] += sign
        norm = float(np.linalg.norm(vec))
        if norm > 1e-8:
            vec /= norm
        return vec

    @torch.no_grad()
    def encode(self, texts: str | Sequence[str]) -> np.ndarray:
        """Encode single string -> (D,) or list of strings -> (N, D) float32 L2-normalized."""
        single = isinstance(texts, str)
        items = [texts] if single else list(texts)
        missing = [t for t in items if t not in self._cache]

        if missing:
            if self._model is not None and self._tokenizer is not None:
                enc = self._tokenizer(
                    missing,
                    padding=True,
                    truncation=True,
                    max_length=128,
                    return_tensors="pt",
                )
                enc = {k: v.to(self.device) for k, v in enc.items()}
                out = self._model(**enc)
                # CLS pooling (official BGE convention)
                cls = out.last_hidden_state[:, 0, :]
                cls = torch.nn.functional.normalize(cls, p=2, dim=-1)
                vecs = cls.detach().cpu().numpy().astype(np.float32)
                for text, vec in zip(missing, vecs):
                    self._cache[text] = vec
            else:
                for text in missing:
                    self._cache[text] = self._fallback_embed(text, self.dim)

        stacked = np.stack([self._cache[t] for t in items], axis=0).astype(np.float32)
        return stacked[0] if single else stacked

    def encode_tensor(self, texts: str | Sequence[str], device: str | torch.device = "cpu") -> torch.Tensor:
        arr = self.encode(texts)
        return torch.from_numpy(arr).to(device=device, dtype=torch.float32)
