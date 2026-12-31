"""Raw block quantizers, split by family from the former quant_codecs.py."""

from . import common, dispatch, iq1, iq2, iq3, kquants, legacy, tq  # noqa: F401
from .common import *  # noqa: F401,F403
from .dispatch import *  # noqa: F401,F403
from .iq1 import *  # noqa: F401,F403
from .iq2 import *  # noqa: F401,F403
from .iq3 import *  # noqa: F401,F403
from .kquants import *  # noqa: F401,F403
from .legacy import *  # noqa: F401,F403
from .tq import *  # noqa: F401,F403

# The package is imported both as ``quant`` (tools/convert on sys.path) and
# as ``tools.convert.quant``; alias the second style to this one so the
# module-level grid caches are built once, not twice.
import sys as _sys

_alt = 'tools.convert.quant' if __name__ == 'quant' else 'quant'
for _name, _mod in list(_sys.modules.items()):
    if _name == __name__ or _name.startswith(__name__ + '.'):
        _sys.modules.setdefault(_alt + _name[len(__name__):], _mod)
