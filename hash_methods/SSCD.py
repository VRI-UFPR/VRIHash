"""SSCD copy-detection descriptor (Pizzi et al., CVPR 2022), used as a learned baseline.

Loads Meta's public TorchScript checkpoint `sscd_disc_mixup` (ResNet-50, 512-d descriptor,
trained for DISC21 copy detection) from cache/sscd/ and returns L2-normalized descriptors,
compared by cosine similarity like the other embedding methods. Preprocessing follows the
"skew_320" setting of the SSCD README: resize to 320x320 without keeping the aspect ratio.
Only the benchmark interface (load_ci / image_to_features) is implemented.
"""

import os

import torch
from torchvision import transforms

CHECKPOINT = os.path.join("cache", "sscd", "sscd_disc_mixup.torchscript.pt")


class SSCD:
    """SSCD disc_mixup descriptor for run_benchmark.py."""

    def __init__(self, checkpoint=CHECKPOINT):
        self.checkpoint = checkpoint
        self.model = None
        self.device = None
        self.preprocess = transforms.Compose([
            transforms.Resize([320, 320]),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

    def load_ci(self):
        if self.model is None:
            self.device = ("cuda" if torch.cuda.is_available()
                           else "mps" if torch.backends.mps.is_available() else "cpu")
            self.model = torch.jit.load(self.checkpoint, map_location="cpu").to(self.device).eval()

    def image_to_features(self, image):
        batch = self.preprocess(image.convert("RGB")).unsqueeze(0).to(self.device)
        with torch.no_grad():
            features = self.model(batch)
        return features / features.norm(dim=-1, keepdim=True)
