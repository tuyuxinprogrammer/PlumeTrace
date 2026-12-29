"""Frame-by-frame smoke detection and temporal evidence tracking."""

from .smoke_rules import Detector, Paths, predicates
from .video_source import Source, config

__all__ = ["Detector", "Paths", "Source", "config", "predicates"]
