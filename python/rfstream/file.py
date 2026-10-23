"""Compatibility shim: :class:`FileStream` moved to ``infrastructure.backends``.

Kept so existing imports (``from rfstream.file import FileStream``) keep working;
new code should import from :mod:`rfstream.infrastructure.backends.file`.
"""

from __future__ import annotations

from .infrastructure.backends.file import FileStream

__all__ = ["FileStream"]
