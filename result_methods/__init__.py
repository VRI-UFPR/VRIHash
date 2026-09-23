from .General_accuracy import General_accuracy
from .Roc import Roc
from .Forced_mistake import Forced_mistake
from .Optimal_threshold import Optimal_threshold
from .F1_score import F1_score

RESULT_METHODS = {
    "general_accuracy": General_accuracy,
    "roc": Roc,
    "forced_mistake": Forced_mistake,
    "optimal_threshold": Optimal_threshold,
    "f1": F1_score,
}