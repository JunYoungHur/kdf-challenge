"""Pure-Python stand-in for numba.

Windows Smart App Control blocks numba's compiled extension on the development machine.
librosa only uses numba to speed functions up, so identity decorators are enough for the
code paths used here (mel filter bank, STFT, resampling helpers).  Functions that rely on
numba semantics (stencil / guvectorize kernels) raise if they are ever called.
"""
__version__ = "0.0-shim"


def _identity(*args, **kwargs):
    if len(args) == 1 and callable(args[0]) and not kwargs:
        return args[0]
    return lambda f: f


jit = njit = vectorize = _identity


def _unsupported(*args, **kwargs):
    def deco(f):
        def wrapper(*a, **k):
            raise RuntimeError(f"{f.__name__} needs real numba (blocked on this machine)")
        return wrapper
    return deco


stencil = guvectorize = _unsupported
