"""Explicit pipeline exception categories."""


class AdaptMktError(RuntimeError):
    """Base exception for expected ADAPT-MKT failures."""


class QualificationError(AdaptMktError):
    """A pre-freeze scientific or runtime gate failed."""


class GPURequiredError(QualificationError):
    """A required CUDA execution path is unavailable."""


class ProtocolViolation(AdaptMktError):
    """An action would violate the frozen protocol."""


class DataProvenanceError(QualificationError):
    """A dataset identity or schema check failed."""
