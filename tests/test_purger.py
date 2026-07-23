import numpy as np
import ctypes

from chronoface.core.purger import secure_wipe


class TestSecureWipe:
    def test_array_zeroed_after_wipe(self):
        arr = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
        original_data_ptr = arr.ctypes.data
        original_bytes = arr.nbytes

        secure_wipe(arr)

        buffer = (ctypes.c_uint8 * original_bytes).from_address(original_data_ptr)
        total = sum(buffer)
        assert total == 0, "Array memory was not zeroed"

    def test_multiple_arrays_wiped(self):
        arr1 = np.ones((50, 50), dtype=np.float32)
        arr2 = np.ones((100, 100, 3), dtype=np.uint8)

        secure_wipe(arr1, arr2)

    def test_none_handled_gracefully(self):
        secure_wipe(None, None)

    def test_non_writeable_array_handled(self):
        arr = np.ones((10, 10), dtype=np.float32)
        arr.flags.writeable = False
        secure_wipe(arr)
