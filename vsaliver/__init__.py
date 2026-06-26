"""VSA-Liver: Synergistic Learning for Liver Vessel and Couinaud Segmentations.

Reference code skeleton (camera-ready stage). Core algorithmic internals are
released as pseudocode and will be replaced with the full implementation once
the paper is officially online.
"""

__version__ = "0.1.0-skeleton"

from .models import VesselNet, CouinaudNet

__all__ = ["VesselNet", "CouinaudNet", "__version__"]
