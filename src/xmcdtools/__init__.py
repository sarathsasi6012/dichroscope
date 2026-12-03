"""Old name of dichroscope (renamed 2026-12). ``import xmcdtools`` and ``import xmcdtools.<module>`` still work and
give the dichroscope modules themselves, so old notebooks and scripts run unchanged. Use ``import dichroscope``.
This alias will be removed in a later release."""
import importlib
import importlib.abc
import importlib.util
import sys
import warnings

import dichroscope as _new

warnings.warn("xmcdtools has been renamed to dichroscope: use 'import dichroscope' (the old name will be removed "
              "in a later release)", FutureWarning, stacklevel=2)


class _Alias(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    """xmcdtools.<name> -> the module object dichroscope.<name> (one module, not a copy)."""

    def find_spec(self, name, path=None, target=None):
        if name.startswith(__name__ + "."):
            return importlib.util.spec_from_loader(name, self)
        return None

    def create_module(self, spec):
        return importlib.import_module("dichroscope" + spec.name[len(__name__):])

    def exec_module(self, module):
        pass


if not any(isinstance(f, _Alias) for f in sys.meta_path):
    sys.meta_path.insert(0, _Alias())

globals().update({k: v for k, v in vars(_new).items() if not k.startswith("__")})
__version__ = _new.__version__
