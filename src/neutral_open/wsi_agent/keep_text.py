from __future__ import annotations

from typing import Protocol, Sequence, runtime_checkable

import numpy as np


@runtime_checkable
class KeepTextEncoder(Protocol):
    model_name: str

    def encode_texts(self, texts: list[str]) -> list[list[float]]: ...


class HuggingFaceKeepTextEncoder:
    """Minimal real KEEP text encoder without synthesis-package dependencies."""

    def __init__(
        self,
        *,
        model_name: str,
        device: str,
        batch_size: int,
    ) -> None:
        try:
            import torch
            from transformers import AutoConfig, AutoModel, AutoTokenizer
            from transformers.dynamic_module_utils import get_class_from_dynamic_module
        except Exception as exc:
            raise RuntimeError(f"KEEP dependencies unavailable: {exc}") from exc

        self.torch = torch
        self.model_name = str(model_name)
        self.batch_size = max(1, int(batch_size))
        requested = str(device)
        self.device = (
            requested
            if torch.cuda.is_available() and requested.startswith("cuda")
            else "cpu"
        )
        try:
            config_obj = AutoConfig.from_pretrained(
                self.model_name,
                trust_remote_code=True,
            )
            auto_map = getattr(config_obj, "auto_map", {}) or {}
            class_ref = auto_map.get("AutoModel")
            if class_ref:
                model_class = get_class_from_dynamic_module(
                    class_ref,
                    self.model_name,
                )
                if not hasattr(model_class, "all_tied_weights_keys"):
                    model_class.all_tied_weights_keys = property(
                        lambda self: {}
                    )
                self.model = model_class.from_pretrained(
                    self.model_name,
                    config=config_obj,
                    trust_remote_code=True,
                )
            else:
                self.model = AutoModel.from_pretrained(
                    self.model_name,
                    trust_remote_code=True,
                )
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.model_name,
                trust_remote_code=True,
            )
        except Exception as exc:
            raise RuntimeError(
                f"KEEP model load failed for {self.model_name}: "
                f"{type(exc).__name__}: {exc}"
            ) from exc
        self.model.to(self.device)
        self.model.eval()

    def _normalize_tensor(self, value):
        if isinstance(value, (tuple, list)):
            value = value[0]
        if isinstance(value, dict):
            for key in (
                "text_embeds",
                "pooler_output",
                "last_hidden_state",
            ):
                if key in value:
                    value = value[key]
                    break
        if getattr(value, "ndim", 0) == 3:
            value = value.mean(dim=1)
        return self.torch.nn.functional.normalize(value.float(), dim=-1)

    def encode_texts(self, texts: list[str]) -> list[list[float]]:
        outputs: list[list[float]] = []
        with self.torch.inference_mode():
            for start in range(0, len(texts), self.batch_size):
                token_input = self.tokenizer(
                    texts[start : start + self.batch_size],
                    max_length=256,
                    padding="max_length",
                    truncation=True,
                    return_tensors="pt",
                )
                token_input = {
                    key: value.to(self.device)
                    for key, value in token_input.items()
                }
                embeddings = self._normalize_tensor(
                    self.model.encode_text(token_input)
                )
                rows = embeddings.detach().cpu().tolist()
                outputs.extend([[float(value) for value in row] for row in rows])
        return outputs

def build_keep_text_encoder(
    *,
    model_name: str = "Astaxanthin/KEEP",
    device: str = "cuda:0",
    batch_size: int = 8,
) -> KeepTextEncoder:
    """Build the real KEEP text branch used for the precomputed image embeddings."""

    return HuggingFaceKeepTextEncoder(
        model_name=model_name,
        device=device,
        batch_size=batch_size,
    )


def fuse_keyword_embeddings(
    encoder: KeepTextEncoder,
    keywords: Sequence[str],
    *,
    expected_dim: int = 768,
) -> np.ndarray:
    """Encode keywords separately, then L2-normalize(mean(L2(each keyword)))."""

    embeddings = np.asarray(encoder.encode_texts(list(keywords)), dtype=np.float32)
    if embeddings.shape != (len(keywords), expected_dim):
        raise ValueError(
            "KEEP text encoder returned shape "
            f"{embeddings.shape}, expected ({len(keywords)}, {expected_dim})"
        )
    if not np.isfinite(embeddings).all():
        raise ValueError("KEEP text encoder returned NaN or Inf")
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    if (norms <= 0).any():
        raise ValueError("KEEP text encoder returned a zero-norm embedding")
    fused = (embeddings / norms).mean(axis=0)
    fused_norm = float(np.linalg.norm(fused))
    if fused_norm <= 0 or not np.isfinite(fused_norm):
        raise ValueError("fused KEEP keyword embedding has invalid norm")
    return (fused / fused_norm).astype(np.float32, copy=False)
