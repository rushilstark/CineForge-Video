import collections
if not hasattr(collections, 'MutableSequence'):
    import collections.abc
    collections.MutableSequence = collections.abc.MutableSequence
    collections.Mapping = collections.abc.Mapping
import builtins
if not hasattr(builtins, 'basestring'):
    builtins.basestring = str
if not hasattr(builtins, 'integer'):
    builtins.integer = int
import numpy as np
if not hasattr(np, 'float'):
    np.float = float
if not hasattr(np, 'int'):
    np.int = int
if not hasattr(np, 'bool'):
    np.bool = bool

import madmom
print("Successfully imported madmom on Python 3.11!")
