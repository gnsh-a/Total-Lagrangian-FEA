"""Borrow torch CUDA buffers on the caller's stream for TL-FEA assembly."""

import ctypes as ct

import numpy as np
import torch

from feat10_physics import ROOT, DT, E, NU, DENSITY

LIBRARY = ROOT / "bazel-bin/lib_src/bindings/libnedo.so"


class CudaMechanics:
    """Use as a context manager on one device and stream per instance."""

    def __init__(self, beam):
        if not LIBRARY.exists():
            raise FileNotFoundError("Build //lib_src/bindings:libnedo.so first")
        self.lib = ct.CDLL(str(LIBRARY))
        ptr = ct.c_void_p
        self.lib.nedo_create.argtypes = [
            ct.c_int,
            ct.c_int,
            ptr,
            ptr,
            ptr,
            ct.c_double,
            ct.c_double,
            ct.c_double,
        ]
        self.lib.nedo_create.restype = ptr
        self.lib.nedo_gradient.argtypes = [ptr, ptr, ptr, ct.c_double, ptr, ptr, ptr]
        self.lib.nedo_gradient.restype = ct.c_char_p
        self.lib.nedo_destroy.argtypes = [ptr]
        self.lib.nedo_destroy.restype = None

        self.stream = torch.cuda.current_stream()
        self.device = self.stream.device
        self.shape = beam.X.shape
        self.elements = len(beam.tets)
        self.beam = beam
        self.handle = None

    def __enter__(self):
        if self.handle or torch.cuda.current_stream() != self.stream:
            raise RuntimeError("Enter once, on the stream that owns this solver")
        x = np.ascontiguousarray(self.beam.X, dtype=np.float64)
        cells = np.ascontiguousarray(self.beam.tets, dtype=np.int32)
        load = np.ascontiguousarray(self.beam.load, dtype=np.float64)
        if (
            x.shape != (len(x), 3)
            or cells.shape != (self.elements, 10)
            or load.shape != x.shape
        ):
            raise ValueError("Invalid beam array dimensions")
        self.handle = self.lib.nedo_create(
            len(x),
            len(cells),
            x.ctypes.data,
            cells.ctypes.data,
            load.ctypes.data,
            E,
            NU,
            DENSITY,
        )
        if not self.handle:
            raise RuntimeError("Failed to initialize FEAT10 CUDA state")
        return self

    def __exit__(self, *exc):
        with torch.cuda.device(self.device):
            self.stream.synchronize()
            self.lib.nedo_destroy(self.handle)
            self.handle = None

    def residual(self, u, predictor):
        if not self.handle or torch.cuda.current_stream() != self.stream:
            raise RuntimeError("Inactive solver or CUDA stream mismatch")
        for t in (u, predictor):
            if (
                t.device != self.device
                or t.dtype != torch.float64
                or t.shape != self.shape
                or not t.is_contiguous()
                or t.requires_grad
            ):
                raise ValueError(
                    "Expected a contiguous FP64 CUDA (nodes,3) tensor without autograd"
                )
            t.record_stream(self.stream)
        gradient = torch.empty_like(u)
        det = u.new_empty((self.elements, 5))
        error = self.lib.nedo_gradient(
            self.handle,
            u.data_ptr(),
            predictor.data_ptr(),
            DT,
            gradient.data_ptr(),
            det.data_ptr(),
            self.stream.cuda_stream,
        )
        if error:
            raise RuntimeError(error.decode())
        return gradient, det.amin()
