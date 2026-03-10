import importlib

__submodules = {
    'convert',
    'io',
    'postprocess',
    'rasterize',
    'serialize',
}

__all__ = sorted(__submodules)


def __getattr__(name):
    if name in __submodules:
        module = importlib.import_module(f'.{name}', __name__)
        globals()[name] = module
        return module
    raise AttributeError(f"module {__name__} has no attribute {name}")