"""Use the original housing numerical stack and its CUDA-enabled torch."""
import sys
import numpy
import scipy
import sklearn

CUDA_PACKAGES = r'C:\Users\Mapache\.conda\envs\downstream-sims\Lib\site-packages'
sys.path.insert(0, CUDA_PACKAGES)
import torch
sys.path.remove(CUDA_PACKAGES)

if __name__ == '__main__':
    from .experiment import main
    main()
