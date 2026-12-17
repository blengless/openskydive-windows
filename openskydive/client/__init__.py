"""OpenSkydive decoupled client layer (GatewayClient + opt-in TrajectoryRecorder)."""

from .gateway_client import GatewayClient, GatewayConnectionError
from .recorder import TrajectoryRecorder, list_recordings, recordings_root

__all__ = [
    "GatewayClient",
    "GatewayConnectionError",
    "TrajectoryRecorder",
    "list_recordings",
    "recordings_root",
]
