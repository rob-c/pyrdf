# pyrdf

A standalone lazy columnar `RDataFrame` over NumPy arrays, pandas DataFrames, batch iterators,
and [pyrntuple](https://github.com/rob-c/pyrntuple) RNTuples — evaluating booked actions in a
single pass and exporting to NumPy, pandas, or PyTorch.

## Install

```bash
pip install git+https://github.com/rob-c/pyrdf@v1.0.0
```

## Example

```python
import numpy as np
from pyrdf import RDataFrame

df = RDataFrame.from_numpy({"x": np.linspace(0.0, 10.0, 100)})
mean = df.Filter(lambda b: b["x"] > 5.0).Mean("x")
print(mean.GetValue())
```

## Licence

GPL-3.0-or-later. See [LICENSE](LICENSE).

### RNTuple record columns

Read a record as a whole or select nested members by their dotted paths.
For example, `frame.Sum("track.momentum.pt")` reads the transverse momentum
column directly. Fields inside variable-length collections keep their own
entry numbering and remain part of the collection.

`Cache(columns)` books a read on the original graph. The first event loop
materialises the selected rows, including aliases and variable-length
collections. Later actions on the cache reuse those rows. An alias of
`rdfentry_` keeps the original entry numbers, while `rdfentry_` on the cache
counts the selected rows from zero.
