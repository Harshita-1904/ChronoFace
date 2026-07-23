from __future__ import annotations

import os
import warnings

import numpy as np

from chronoface.config import get_config
from chronoface.core.exceptions import RestorationError

_restorer: Restorer | None = None


class Restorer:
    def __init__(self) -> None:
        from gfpgan import GFPGANer

        config = get_config()
        model_path = os.path.expanduser(
            os.path.join(
                os.environ.get(
                    "CHRONOFACE_GFPGAN_PATH",
                    os.path.join(
                        os.path.dirname(os.path.dirname(os.path.dirname(__file__))),
                        "models",
                        "GFPGANv1.3.pth",
                    ),
                )
            )
        )

        os.makedirs(os.path.dirname(model_path), exist_ok=True)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self._restorer = GFPGANer(
                model_path=model_path,
                upscale=1,
                arch=config.gfpgan_arch,
                channel_multiplier=config.gfpgan_channel_multiplier,
            )

    def restore(self, image: np.ndarray) -> np.ndarray:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                result = self._restorer.enhance(
                    image,
                    paste_back=True,
                    has_aligned=False,
                    only_center_face=False,
                )
        except Exception as e:
            raise RestorationError(f"GFPGAN restoration failed: {e}")

        if result is None:
            raise RestorationError("GFPGAN returned None")

        restored = result[1]
        if restored is None:
            restored = result[0]
        if restored is None:
            raise RestorationError("GFPGAN produced no output image")

        return np.ascontiguousarray(restored, dtype=np.uint8)


def get_restorer() -> Restorer:
    global _restorer
    if _restorer is None:
        _restorer = Restorer()
    return _restorer
