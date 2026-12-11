"""torchmeta.modules.utils.get_subdict -- reimplemented for torch 2.5.1.

Verbatim semantics of torchmeta 1.8.0: given a flat OrderedDict of hypernetwork-produced
parameters keyed 'a.b.weight', get_subdict(d, 'a') returns the entries whose key starts
with 'a.' with that prefix removed.  Returns None for None (DGCI relies on this: the
hypo-modules are also called with params=None during ordinary nn.Linear use).
"""
import re
from collections import OrderedDict

__all__ = ['get_subdict']


def get_subdict(dictionary, key=None):
    if dictionary is None:
        return None
    if (key is None) or (key == ''):
        return dictionary
    key_re = re.compile(r'^{0}\.(.+)'.format(re.escape(key)))
    return OrderedDict((key_re.sub(r'\1', k), value)
                       for (k, value) in dictionary.items()
                       if key_re.match(k) is not None)
