from .Phash import Phash
from .Vit import Vit
from .Phash_Vit import Phash_Vit
from .Dhash import Dhash
from .Phash_Dhash import Phash_Dhash
from .PDQ_Hash import PDQhash
from .Phash_256 import Phash_256
from .Dhash_256 import Dhash_256
from .Phash_144 import Phash_144
from .Dhash_144 import Dhash_144
from .Dhash_Vit import Dhash_Vit
from .Dhash144_Vit import Dhash144_Vit
from .Phash144_Vit import Phash144_Vit
from .Phash144_Dhash144 import Phash144_Dhash144
from .AttentionHash import AttentionHash
from .Yolo12 import Yolo12
from .DinoV3 import DinoV3
from .Yolo12_DinoV3 import Yolo12_DinoV3
from .Jepa import CoreJepa
from .SSCD import SSCD
from .VRIHashPlus import VRIHashPlus, VRIHashFast, VRIHashFastBase, VRIHashFastBasePlus
import numpy as np
import itertools

def combinations(*args):
    return tuple(itertools.product(*args))


HASH_METHODS = {
    "phash": Phash,
    "vit": Vit,
    "attention_vit": AttentionHash,
    "phash_vit": Phash_Vit,
    "pdqhash": PDQhash,
    "dhash": Dhash,
    "phash_dhash": Phash_Dhash,
    "phash_256": Phash_256,
    "dhash_256": Dhash_256,
    "phash_144": Phash_144,
    "dhash_144": Dhash_144,
    "dhash_vit": Dhash_Vit,
    "dhash144_vit": Dhash144_Vit,
    "phash144_vit": Phash144_Vit,
    "phash144_dhash144": Phash144_Dhash144,
    "yolo12": Yolo12,
    "dinov3": DinoV3,
    "yolo12_dinov3": Yolo12_DinoV3,
    "dinov3_convx": DinoV3,
    "core_jepa": CoreJepa,
    "sscd": SSCD,
    "vrihash_plus": VRIHashPlus,
    "vrihash_fast": VRIHashFast,
    "vrihash_fast_base": VRIHashFastBase,
    "vrihash_fast_base_splus": VRIHashFastBasePlus,
}

thresholds = {}

thresholds["general_accuracy"] = {
    "Phash": np.append(np.linspace(0.4,0.8,8,endpoint=False), np.linspace(0.8,1.0, 11)),
    "Vit": [0.9],
    "AttentionHash": [0.9],
    "Yolo12": [0.9],
    "DinoV3": [0.9],
    "Dinov3_Convx": [0.9],
    "CoreJepa": [0.9],
    "Yolo12_DinoV3": [0.9],
    "Phash_Vit": np.append(np.linspace(0.4,0.8,8,endpoint=False), np.linspace(0.8,1.0, 11)),
    "WaveletHash": np.append(np.linspace(0.4,0.8,8,endpoint=False), np.linspace(0.8,1.0, 11)),
    "Dhash": np.append(np.linspace(0.4,0.8,8,endpoint=False), np.linspace(0.8,1.0, 11)),
    "Phash_Dhash": np.append(np.linspace(0.4,0.8,8,endpoint=False), np.linspace(0.8,1.0, 11))
}
thresholds["roc_curve"] = {
    "Phash": [],
    "Vit": np.concatenate((np.linspace(0.8,0.9,9, endpoint=False), np.linspace(0.9,1.0,20))),
    "Dinov3_Convx": np.concatenate((np.linspace(0.8,0.9,9, endpoint=False), np.linspace(0.9,1.0,20))),
    "CoreJepa": [],
    "AttentionHash": [],
    "Phash_Vit": [],
    "WaveletHash": [],
    "Dhash": [],
    "Phash_Dhash": []
}
thresholds["forced_mistake"] = {
    "Phash": [],
    "Vit": np.linspace(0,1.0,100),
    "AttentionHash": np.linspace(0,1.0,100),
    "Yolo12": np.linspace(0,1.0,100),
    "DinoV3": np.linspace(0,1.0,100),
    "Dinov3_Convx": np.linspace(0,1.0,100),
    "CoreJepa": np.linspace(0,1.0,100),
    "Yolo12_DinoV3": np.linspace(0,1.0,100),
    "Phash_Vit": [],
    "WaveletHash": [],
    "Dhash": [],
    "Phash_Dhash": []

}
for i in range(64,0,-1):
    thresholds["roc_curve"]['Phash'].append(i/64)
    thresholds["forced_mistake"]['Phash'].append(i/64)
    thresholds["roc_curve"]['Phash_Vit'].append(i/64)
    thresholds["forced_mistake"]['Phash_Vit'].append(i/64)
    thresholds["roc_curve"]['WaveletHash'].append(i/64)
    thresholds["forced_mistake"]['WaveletHash'].append(i/64)
    thresholds["roc_curve"]['Dhash'].append(i/64)
    thresholds["forced_mistake"]['Dhash'].append(i/64)
    thresholds["roc_curve"]['Phash_Dhash'].append(i/64)
    thresholds["forced_mistake"]['Phash_Dhash'].append(i/64)

thresholds["optimal_threshold"] = {}

_BIT_RESOLUTION = {
    "Phash": 64,
    "Dhash": 64,
    "PDQhash": 256,
    "Phash_256": 256,
    "Dhash_256": 256,
    "Phash_144": 144,
    "Dhash_144": 144,
    # Combined methods return the similarity matrix of their primary hash.
    "Phash_Vit": 64,
    "Dhash_Vit": 64,
    "Phash_Dhash": 64,
    "Phash144_Vit": 144,
    "Dhash144_Vit": 144,
    "Phash144_Dhash144": 144,
    "Dinov3_Convx": 64,
}

# ViT similarities are cosine distances, not Hamming ratios, so they need a continuous sweep.
_VIT_SWEEP = list(np.linspace(1.0, 0.0, 201))

def _bit_sweep(bits):
    return [i / bits for i in range(bits, -1, -1)]

for _name, _bits in _BIT_RESOLUTION.items():
    thresholds["roc_curve"][_name] = _bit_sweep(_bits)
    thresholds["optimal_threshold"][_name] = _bit_sweep(_bits)

thresholds["roc_curve"]["Vit"] = _VIT_SWEEP
thresholds["optimal_threshold"]["Vit"] = _VIT_SWEEP
thresholds["roc_curve"]["AttentionHash"] = _VIT_SWEEP
thresholds["optimal_threshold"]["AttentionHash"] = _VIT_SWEEP
# Yolo12 also returns cosine similarities from the area-attention embedding,
# so it uses the same continuous sweep as Vit/AttentionHash rather than a
# bit-resolution sweep.
thresholds["roc_curve"]["Yolo12"] = _VIT_SWEEP
thresholds["optimal_threshold"]["Yolo12"] = _VIT_SWEEP
thresholds["roc_curve"]["DinoV3"] = _VIT_SWEEP
thresholds["optimal_threshold"]["DinoV3"] = _VIT_SWEEP
thresholds["roc_curve"]["Yolo12_DinoV3"] = _VIT_SWEEP
thresholds["optimal_threshold"]["Yolo12_DinoV3"] = _VIT_SWEEP
thresholds["roc_curve"]["CoreJepa"] = _VIT_SWEEP
thresholds["optimal_threshold"]["CoreJepa"] = _VIT_SWEEP

RESULT_THRESHOLDS = thresholds

AMOUNT_OF_IMAGES = {
    "Phash": 50000,
    "Vit": 50000,
    "AttentionHash": 50000,
    "Phash_Vit": 50000,
    "Dhash": 50000,
    "Phash_Dhash": 50000,
    "PDQhash": 50000,
    "Phash_256": 50000,
    "Dhash_256": 50000,
    "Phash_144": 50000,
    "Dhash_144": 50000,
    "Dhash_Vit": 50000,
    "Dhash144_Vit": 50000,
    "Phash144_Vit": 50000,
    "Phash144_Dhash144": 50000,
    "Yolo12": 50000,
    "DinoV3": 50000,
    "Dinov3_Convx": 50000,
    "Yolo12_DinoV3": 50000,
    "CoreJepa": 50000,
}

AMOUNT_OF_THREADS = {
    "Phash": None,
    "Vit": 8,
    "AttentionHash": 8,
    "Phash_Vit": None,
    "Dhash": None,
    "Phash_Dhash": None,
    "PDQhash": None,
    "Phash_256": None,
    "Dhash_256": None,
    "Phash_144": None,
    "Dhash_144": None,
    "Dhash_Vit": None,
    "Dhash144_Vit": None,
    "Phash144_Vit": None,
    "Phash144_Dhash144": None,
    "Yolo12": 8,
    "DinoV3": 8,
    "Dinov3_Convx": 8,
    "Yolo12_DinoV3": 8,
    "CoreJepa": 8,
}