"""Build-time check of the SAMSEG environment (run in the samseg stage).

Exercises the two paths a mismatched dependency breaks only in the middle of a
run: a surfa resampling (run_samseg_long's first step; surfa needs NumPy 1.x)
and one pass of the lesion model through TensorFlow (a TensorFlow built against
NumPy 2 crashes there under NumPy 1.x).
"""

import os

import numpy as np
import samseg
import samseg.gems  # noqa: F401  (the compiled bindings)
import surfa as sf
from samseg.VAE import VAE


class _Identity:
    as_numpy_array = np.eye(4)


sf.Volume(np.zeros((4, 4, 4), np.float32)).transform(sf.Affine(np.eye(4)))
atlas = os.path.join(os.path.dirname(samseg.__file__), "atlas", "Lesion_Components")
size = (64, 64, 64)
prior = VAE(atlas, _Identity(), size, 1).sample(np.zeros(size))
assert prior.shape == size, prior.shape
print("samseg environment ok")
