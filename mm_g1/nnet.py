"""Port of lmm-g1-box's web/js/mm/nnet.js: a multilayer perceptron with ReLU hidden layers, in the float16 files that
the page loads (lmm/export_web.py, nnet.h of orangeduck/Motion-Matching).

The page keeps every value in a Float32Array and computes in float64, so each sum is rounded to float32 after every
term. evaluate() does the same, term by term, and gives the page's values bit for bit. evaluate_fast() is one matrix
product a layer in float32, which differs from it in the last bits."""
import struct

import numpy as np


class NNet:
    def __init__(self, path):
        with open(path, 'rb') as f:
            buf = f.read()
        self.off = 0

        def u32():
            v = struct.unpack_from('<I', buf, self.off)[0]
            self.off += 4
            return v

        def f16(n):
            out = np.frombuffer(buf, dtype='<f2', count=n, offset=self.off).astype(np.float32)
            self.off += 2 * n
            return out

        self.meanIn = f16(u32()).astype(np.float64)   # (nin,)
        self.stdIn = f16(u32()).astype(np.float64)    # (nin,)
        self.meanOut = f16(u32()).astype(np.float64)  # (nout,)
        self.stdOut = f16(u32()).astype(np.float64)   # (nout,)
        self.layers = []
        for _ in range(u32()):
            rows, cols = u32(), u32()
            W = f16(rows * cols).reshape(rows, cols)  # (nin of the layer, nout of the layer)
            b = f16(u32())                            # (cols,)
            self.layers.append((W.astype(np.float64), b, W))
        if self.off != len(buf):
            raise ValueError(f'{path}: {len(buf) - self.off} bytes after the last layer')
        self.nin = self.layers[0][0].shape[0]
        self.nout = self.layers[-1][0].shape[1]
        self.nparams = sum(W.size + b.size for W, b, _ in self.layers)

    def evaluate(self, inp):
        """inp: raw (unnormalized) values (nin,). Returns the denormalized output (nout,) float32, a new array."""
        x = ((np.asarray(inp, dtype=np.float64) - self.meanIn) / self.stdIn).astype(np.float32)  # (nin,)
        last = len(self.layers) - 1
        for l, (W, b, _) in enumerate(self.layers):
            y32 = b.copy()                    # (cols,) float32
            y = y32.astype(np.float64)        # the same values, to add in float64
            tmp = np.empty_like(y)
            for i in np.flatnonzero(x):
                np.multiply(W[i], float(x[i]), out=tmp)
                np.add(y, tmp, out=y)
                y32[:] = y
                y[:] = y32
            if l < last:
                np.maximum(y32, 0, out=y32)
            x = y32
        return (x.astype(np.float64) * self.stdOut + self.meanOut).astype(np.float32)

    def evaluate_fast(self, inp):
        x = ((np.asarray(inp, dtype=np.float64) - self.meanIn) / self.stdIn).astype(np.float32)  # (nin,)
        last = len(self.layers) - 1
        for l, (_, b, W32) in enumerate(self.layers):
            x = x @ W32 + b
            if l < last:
                np.maximum(x, 0, out=x)
        return (x.astype(np.float64) * self.stdOut + self.meanOut).astype(np.float32)
