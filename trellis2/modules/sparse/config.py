from typing import *
import importlib.util
import os

CONV = 'flex_gemm'
DEBUG = False
ATTN = 'flash_attn'
_KNOWN_CONV_BACKENDS = ['none', 'spconv', 'torchsparse', 'flex_gemm']
_KNOWN_ATTN_BACKENDS = ['xformers', 'flash_attn', 'flash_attn_3', 'sdpa', 'naive']


def _has_module(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ModuleNotFoundError, ValueError):
        return False


def _pick_default_conv_backend() -> str:
    if _has_module('flex_gemm'):
        return 'flex_gemm'
    if _has_module('spconv.pytorch'):
        return 'spconv'
    if _has_module('torchsparse'):
        return 'torchsparse'
    return 'none'


def _pick_default_attn_backend() -> str:
    if _has_module('flash_attn'):
        return 'flash_attn'
    if _has_module('flash_attn_interface'):
        return 'flash_attn_3'
    if _has_module('xformers.ops'):
        return 'xformers'
    if _has_module('torch.nn.functional'):
        return 'sdpa'
    return 'naive'


def __from_env():
    global CONV
    global DEBUG
    global ATTN

    CONV = _pick_default_conv_backend()
    ATTN = _pick_default_attn_backend()

    env_sparse_conv_backend = os.environ.get('SPARSE_CONV_BACKEND')
    env_sparse_debug = os.environ.get('SPARSE_DEBUG')
    env_sparse_attn_backend = os.environ.get('SPARSE_ATTN_BACKEND')
    if env_sparse_attn_backend is None:
        env_sparse_attn_backend = os.environ.get('ATTN_BACKEND')

    if env_sparse_conv_backend is not None and env_sparse_conv_backend in _KNOWN_CONV_BACKENDS:
        CONV = env_sparse_conv_backend
    if env_sparse_debug is not None:
        DEBUG = env_sparse_debug == '1'
    if env_sparse_attn_backend is not None and env_sparse_attn_backend in _KNOWN_ATTN_BACKENDS:
        ATTN = env_sparse_attn_backend

    print(f"[SPARSE] Conv backend: {CONV}; Attention backend: {ATTN}")


__from_env()


def set_conv_backend(backend: Literal['none', 'spconv', 'torchsparse', 'flex_gemm']):
    global CONV
    CONV = backend

def set_debug(debug: bool):
    global DEBUG
    DEBUG = debug

def set_attn_backend(backend: Literal['xformers', 'flash_attn', 'flash_attn_3', 'sdpa', 'naive']):
    global ATTN
    ATTN = backend
