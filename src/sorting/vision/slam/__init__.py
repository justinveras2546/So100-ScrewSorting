"""SLAM visuel monoculaire (ORB, keyframes, PnP, bundle adjustment) pour cartographier le bureau.

Repère monde = repère base du robot quand des poses a priori (FK + hand-eye) sont fournies ;
sinon repère de la première caméra, à une échelle arbitraire.
"""

from sorting.vision.slam.map import Keyframe, VisualMap
from sorting.vision.slam.slam import SlamConfig, TrackResult, VisualSlam

__all__ = ["Keyframe", "SlamConfig", "TrackResult", "VisualMap", "VisualSlam"]
