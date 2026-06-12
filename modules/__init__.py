"""
Open Hand Intelligence — processing modules.

Each module exposes a single public class that accepts a Config object
and implements a `run()` method returning its results.
"""

from modules.rgb_extractor import RGBExtractor
from modules.hand_tracker import HandTracker
from modules.object_detector import ObjectDetector
from modules.interaction_analyzer import InteractionAnalyzer
from modules.depth_estimator import DepthEstimator
from modules.trajectory_generator import TrajectoryGenerator
from modules.motion_analyzer import MotionAnalyzer
from modules.task_recognizer import TaskRecognizer
from modules.visualizer import Visualizer
from modules.dataset_exporter import DatasetExporter

__all__ = [
    "RGBExtractor",
    "HandTracker",
    "ObjectDetector",
    "InteractionAnalyzer",
    "DepthEstimator",
    "TrajectoryGenerator",
    "MotionAnalyzer",
    "TaskRecognizer",
    "Visualizer",
    "DatasetExporter",
]
