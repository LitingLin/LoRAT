import torch
from typing import Optional, Tuple


class MaskGenerator:
    def start(self):
        pass

    def stop(self):
        pass

    def __call__(self, search_region: torch.tensor, predicted_bbox: torch.Tensor) -> torch.Tensor:
        """Returns (N, h, w) mask logits on the search region, shifted by the generator's threshold: the mask is
        where they are > 0."""
        raise NotImplementedError()

    def get_recommended_input_resolution(self) -> Optional[Tuple[int, int]]:
        raise NotImplementedError()
