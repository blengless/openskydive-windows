"""Screen capture / input injection backends.

``virtual`` is a deterministic simulated desktop used by the demo and test
suite. ``real`` drives the actual desktop (Windows is first-class; macOS and
Linux use standard OS tools).
"""

from .base import ActionResult, Runtime
from .factory import create_runtime, runtime_capabilities

__all__ = ["ActionResult", "Runtime", "create_runtime", "runtime_capabilities"]
