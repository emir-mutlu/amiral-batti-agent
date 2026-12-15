"""Select a PyTorch device and probe CUDA access at startup."""

from __future__ import annotations

import logging

import torch

_logger = logging.getLogger(__name__)


def _probe_cuda() -> torch.device:
    if not torch.cuda.is_available():
        raise RuntimeError("torch.cuda.is_available() False döndürdü.")

    device = torch.device("cuda", torch.cuda.current_device())
    one = torch.ones((), device=device, dtype=torch.float32)
    if (one + one).item() != 2.0:
        raise RuntimeError("CUDA deneme işlemi beklenen sonucu vermedi.")
    return device


def resolve_device(requested: str) -> torch.device:
    """Raise on explicit CUDA failure or log an automatic CPU fallback."""
    if requested == "cpu":
        return torch.device("cpu")
    if requested not in ("cuda", "auto"):
        raise ValueError("Cihaz seçimi cpu, cuda veya auto olmalıdır.")

    try:
        return _probe_cuda()
    except (RuntimeError, AssertionError) as exc:
        if requested == "cuda":
            raise RuntimeError(f"CUDA istendi ancak doğrulanamadı. {exc}") from exc
        _logger.warning("CUDA doğrulanamadı, CPU kullanılacak. %s", exc)
        return torch.device("cpu")
