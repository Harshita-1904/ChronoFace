from __future__ import annotations

import ctypes
import gc

import numpy as np


def secure_wipe(*arrays: np.ndarray) -> None:
    for arr in arrays:
        if arr is None:
            continue
        try:
            if isinstance(arr, np.ndarray) and arr.flags.writeable:
                ctypes.memset(
                    arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                    0,
                    arr.nbytes,
                )
        except Exception:
            pass
        try:
            del arr
        except Exception:
            pass
    gc.collect()
