"""Build groundingdino C extension bypassing CUDA version check."""
import os
import sys
import torch.utils.cpp_extension

_orig = torch.utils.cpp_extension.BuildExtension._check_cuda_version
torch.utils.cpp_extension.BuildExtension._check_cuda_version = lambda self: None

os.chdir(os.path.dirname(os.path.abspath(__file__)))
sys.argv = ['setup.py', 'build_ext', '--inplace']
exec(open('setup.py').read())
