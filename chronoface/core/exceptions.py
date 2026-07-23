class ChronoFaceError(Exception):
    pass


class ImageNotFoundError(ChronoFaceError):
    pass


class ImageTooLargeError(ChronoFaceError):
    pass


class InvalidImageError(ChronoFaceError):
    pass


class ImageTooSmallError(ChronoFaceError):
    pass


class ImageTooBlurryError(ChronoFaceError):
    pass


class NoFaceDetectedError(ChronoFaceError):
    pass


class RestorationError(ChronoFaceError):
    pass


class VectorStoreError(ChronoFaceError):
    pass
