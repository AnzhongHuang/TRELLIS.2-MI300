from typing import *
import importlib.util
import os

BACKEND = 'flash_attn'
DEBUG = False
_KNOWN_BACKENDS = ['flash_attn', 'flash_attn_3', 'xformers', 'sdpa', 'naive']


def _has_module(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ModuleNotFoundError, ValueError):
        return False


def _pick_default_backend() -> str:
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
    global BACKEND
    global DEBUG

    BACKEND = _pick_default_backend()

    env_attn_backend = os.environ.get('ATTN_BACKEND')
    env_attn_debug = os.environ.get('ATTN_DEBUG')

    if env_attn_backend is not None and env_attn_backend in _KNOWN_BACKENDS:
        BACKEND = env_attn_backend
    if env_attn_debug is not None:
        DEBUG = env_attn_debug == '1'

    print(f"[ATTENTION] Using backend: {BACKEND}")


__from_env()


def set_backend(backend: Literal['xformers', 'flash_attn', 'flash_attn_3', 'sdpa', 'naive']):
    global BACKEND
    BACKEND = backend

def set_debug(debug: bool):
    global DEBUG
    DEBUG = debug
