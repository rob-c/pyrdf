"""``pyrdf``: a lazy data frame over columns of numbers, with nothing else attached.

A frame names its columns, defines new ones from old, filters rows by a mask,
and acts on what is left - counting, summing, taking the spread, histogramming
- reading its source once, in batches, and only the columns the actions ask
for. The sources are NumPy arrays, a pandas DataFrame, batches already in
hand, or an RNTuple read by :mod:`pyntuple`; the results are NumPy, and each
whole frame or result hands itself to NumPy, pandas or PyTorch on request.

    >>> frame = pyrdf.RDataFrame.from_pyntuple(pyntuple.open("events.root"))  # doctest: +SKIP
    >>> frame.Filter(lambda d: d["pt"] > 10).Mean("eta")                      # doctest: +SKIP
    0.021

ROOT's formula strings - ``Define("pt2", "pt*pt")`` - belong to the wider
library this package was cut from, whose frame they compile; here a definition
is a callable, which is what the string becomes anyway. NumPy is the only
import beneath this package; pandas, PyTorch and pyntuple are each asked for
only when a source or an export needs them.
"""

from __future__ import annotations

from .errors import UnsupportedFeatureError
from .frame import RDataFrame
from .results import Histogram, Take, to_pandas, to_torch
from .sources import (
    Batches,
    NumpyColumns,
    PandasFrame,
    RNTupleRows,
    Source,
    from_batches,
    from_numpy,
    from_pandas,
    from_pyntuple,
)

__all__ = [
    "RDataFrame",
    "Source",
    "Histogram",
    "Take",
    "NumpyColumns",
    "PandasFrame",
    "RNTupleRows",
    "Batches",
    "UnsupportedFeatureError",
    "from_numpy",
    "from_pandas",
    "from_pyntuple",
    "from_batches",
    "to_pandas",
    "to_torch",
]
