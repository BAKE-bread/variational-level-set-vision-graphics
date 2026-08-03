"""Project-wide exception hierarchy."""


class GVLSError(Exception):
    """Base class for errors with a stable public meaning."""


class ContractError(GVLSError, ValueError):
    """Raised when external data or an API argument violates its contract."""


class NumericalError(GVLSError, RuntimeError):
    """Raised when a numerical result is undefined or non-finite."""


class CheckpointMismatchError(GVLSError, RuntimeError):
    """Raised when checkpoint metadata does not match the current run."""


class TopologyError(GVLSError, RuntimeError):
    """Raised when an extracted surface violates the mesh contract."""

