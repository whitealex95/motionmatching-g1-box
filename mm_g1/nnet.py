"""Port of lmm-g1-box's web/js/mm/nnet.js: a multilayer perceptron with ReLU hidden layers, in the float16 files that
the page loads (lmm/export_web.py, nnet.h of orangeduck/Motion-Matching), and the encoder of a range scan.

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


class ScanEncoder:
    """The encoder of a range scan (the page's lmm/train_projector.py --scan): 1-D convolutions over a full circle of
    rays, so the first and the last ray are neighbours, then linear layers, each layer with a ReLU after it. layers:
    scan.layers of nets.json, {kind: 'conv', in, out, kernel, stride} or {kind: 'linear', in, out}. The file has the
    weights and the biases of the layers one after the other as float16, as PyTorch stores them.

    The page adds the terms of a sum in float64 and rounds the sum to float32 once. evaluate() adds them in the same
    order. evaluate_fast() is one product a layer."""

    def __init__(self, path, layers, rays):
        vals = np.fromfile(path, dtype='<f2').astype(np.float32)
        off, length, channels = 0, rays, 1
        self.rays = rays
        self.layers = []
        for L in layers:
            if L['kind'] == 'conv':
                n = L['out'] * L['in'] * L['kernel']
                W = vals[off:off + n].reshape(L['out'], L['in'], L['kernel'])  # (out, in, kernel)
                b = vals[off + n:off + n + L['out']]                           # (out,)
                off += n + L['out']
                out_len = (length - 1) // L['stride'] + 1
                pad = (L['kernel'] - 1) // 2
                at = (np.arange(out_len)[:, None] * L['stride'] + np.arange(L['kernel'])[None, :] - pad) % length  # (out_len, kernel)
                self.layers.append(('conv', W.astype(np.float64), b.astype(np.float64), at))
                length, channels = out_len, L['out']
                continue
            if L['in'] != channels * length:
                raise ValueError(f"scan encoder: a linear layer of {L['in']} inputs after {channels * length} values")
            n = L['out'] * L['in']
            W = vals[off:off + n].reshape(L['out'], L['in'])                   # (out, in)
            b = vals[off + n:off + n + L['out']]                               # (out,)
            off += n + L['out']
            self.layers.append(('linear', W.astype(np.float64), b.astype(np.float64), None))
            length, channels = L['out'], 1
        if off != len(vals):
            raise ValueError(f'scan encoder: the file has {len(vals)} values, the layers {off}')
        self.nout = length

    def evaluate(self, scan):
        """scan: (rays,) values. Returns the code (nout,) float32, a new array."""
        x = np.asarray(scan, np.float32).astype(np.float64)  # (channels * length,), channel after channel
        for kind, W, b, at in self.layers:
            if kind == 'conv':
                n_out, n_in, kernel = W.shape
                xc = x.reshape(n_in, -1)                                 # (in, length)
                v = np.repeat(b[:, None], at.shape[0], axis=1)           # (out, out_len)
                for c in range(n_in):
                    win = xc[c][at]                                      # (out_len, kernel)
                    for k in range(kernel):
                        v += W[:, c, k][:, None] * win[None, :, k]
            else:
                v = b.copy()                                             # (out,)
                for i in np.flatnonzero(x):
                    v += W[:, i] * x[i]
            x = np.maximum(v, 0).astype(np.float32).astype(np.float64).ravel()
        return x.astype(np.float32)

    def evaluate_fast(self, scan):
        x = np.asarray(scan, np.float32).astype(np.float64)
        for kind, W, b, at in self.layers:
            if kind == 'conv':
                win = x.reshape(W.shape[1], -1)[:, at]                   # (in, out_len, kernel)
                v = np.einsum('ock,cjk->oj', W, win) + b[:, None]        # (out, out_len)
            else:
                v = W @ x + b
            x = np.maximum(v, 0).astype(np.float32).astype(np.float64).ravel()
        return x.astype(np.float32)
