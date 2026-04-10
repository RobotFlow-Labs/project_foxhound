"""ANIMA FOXHOUND — Wave 10 WARDOG Module.

Paper: Learning Motion Blur Robust ViTs for UAV Tracking (BDTrack)
ArXiv: 2407.05383
"""
from .version import __version__
from .config import FoxhoundSettings, load_settings

__all__ = ["__version__", "FoxhoundSettings", "load_settings"]
