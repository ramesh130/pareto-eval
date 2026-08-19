"""Single source of the harness version.

Kept out of `__init__.py` so modules the package imports can read it without
importing a half-initialised package.
"""

from __future__ import annotations

__version__ = "0.1.0"
