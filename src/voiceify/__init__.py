"""Fine-tune an open model to write in one author's voice, then serve it.

The version is read from installed package metadata, so ``pyproject.toml`` stays the single
source of truth and ``uv version --bump`` is the only step needed to release.
"""

from importlib.metadata import version

__version__ = version(__name__)
__all__ = ["__version__"]
