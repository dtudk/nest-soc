"""The deprecated decorator for the legacy nest.eis API (PEP 702)."""

import sys

if sys.version_info >= (3, 13):
    from warnings import deprecated
else:
    from typing_extensions import deprecated

__all__ = ["deprecated"]
