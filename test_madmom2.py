import collections
import collections.abc
collections.MutableSequence = collections.abc.MutableSequence
collections.Mapping = collections.abc.Mapping
import builtins
builtins.basestring = str
builtins.integer = int
import numpy as np
np.float = float
np.int = int
np.bool = bool

import madmom
print("Successfully imported madmom on Python 3.11!")
