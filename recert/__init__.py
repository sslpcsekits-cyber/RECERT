"""RECERT: region-level machine unlearning with auditable forgetting certificates.

This package currently implements the exact path (redaction-view sharded adapters,
paper Sections 4.2-4.3). AGRF (4.4) and conformal certificates (4.5) come next."""
from .manifest import DeletionTranscript, TransparencyLog, verify_transcript
from .pipeline import RVSAConfig, RVSAPipeline
from .regions import (CallableInpainter, DiffusionFill, ImageRecord, MeanFill, Region,
                      clone_records, redact_region_in_record)

__all__ = [
    "RVSAConfig", "RVSAPipeline", "DeletionTranscript", "TransparencyLog", "verify_transcript",
    "ImageRecord", "Region", "MeanFill", "DiffusionFill", "CallableInpainter",
    "clone_records", "redact_region_in_record",
]
__version__ = "0.1.0"
