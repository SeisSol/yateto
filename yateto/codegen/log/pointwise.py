from numpy import ndindex, nonzero

from ...ast.indices import BoundingBox, Range
from ...ast.node import pointwiseIndex
from ..common import *


class Pointwise(object):
  """A product at each of many points, written as loops over the points.

  Where the index of the points comes first in both operands and in the
  result (see `ast.node.pointwiseIndex`), neighboring points lie next to each
  other in memory. A loop over them takes several at once; one GEMM per point
  would take a stride through each operand, and a sparse operand would have
  it written out once more for every point.

  Every entry of the product at a point becomes one loop, with one line for
  each pair of factors that is not zero.
  """

  def __init__(self, descr, points, columns):
    self._descr = descr
    # the range of the points, and by entry of the product, where it starts in
    # the result and where its pairs of factors do in the operands
    self._points = points
    self._columns = columns

  @classmethod
  def of(cls, descr):
    """The generator for a product, or None where loops over the points do not
    fit: the operands and the result have to hold the same points in all their
    entries, one after the other."""
    left, right, result = descr.leftTerm, descr.rightTerm, descr.result
    if pointwiseIndex(left.indices, right.indices, result.indices) is None:
      return None
    if isImmediate(left) or isImmediate(right) or result.memoryLayout.isSparse():
      return None

    free = result.indices[1:]
    summed = [index for index in left.indices if index in right.indices and index not in result.indices]
    if (set(left.indices) | set(right.indices)) - set(result.indices) != set(summed):
      # an index of one operand alone is summed over
      return None

    pattern = {id(term): term.eqspp.as_ndarray() for term in (left, right)}
    entry = lambda term, point, at: (point,) + tuple(at[index] for index in term.indices[1:])
    nonzeros = lambda term, at: pattern[id(term)][entry(term, slice(None), at)] != 0
    size = lambda index: (left if index in left.indices else right).indices.indexSize(index)

    points = None
    columns = []
    for p in ndindex(*[size(index) for index in free]):
      products = []
      for q in ndindex(*[size(index) for index in summed]):
        at = dict(zip(free, p))
        at.update(zip(summed, q))
        rows, = nonzero(nonzeros(left, at) & nonzeros(right, at))
        if len(rows) == 0:
          continue
        run = Range(int(rows[0]), int(rows[-1]) + 1)
        if run.size() != len(rows) or (points is not None and run != points):
          return None
        points = run
        products.append([cls._start(term, points, entry(term, 0, at)) for term in (left, right)])
      if products:
        columns.append((p, cls._start(result, points, (0,) + p), products))
    if points is None or any(start is None for _, start, products in columns
                             for start in [start] + sum(products, [])):
      return None
    return cls(descr, points, columns)

  @staticmethod
  def _start(term, points, entry):
    """The address of an entry at the first point, None if those of the others
    do not follow it one by one."""
    address = lambda point: term.memoryLayout.address((point,) + tuple(entry[1:]))
    start = address(points.start)
    follows = all(address(points.start + n) == start + n for n in range(points.size()))
    return start if follows else None

  def _written(self):
    """The box around the entries of the result that the loops assign."""
    entries = [p for p, _, _ in self._columns]
    return BoundingBox([self._points] + [Range(min(axis), max(axis) + 1) for axis in zip(*entries)])

  def generate(self, cpp, routineCache, gemm_cfg):
    d = self._descr
    points = self._points.size()
    datatype = d.result.datatype
    index = INDEX_PREFIX + d.result.indices[0]
    at = lambda term, start: f'{term.name}[{start} + {index}]'

    if not d.add:
      box = self._written()
      initializeWithZero(cpp, d.result, box)
      # an entry within the box that nothing contributes to
      given = {p for p, _, _ in self._columns}
      for p in ndindex(*[r.size() for r in box[1:]]):
        p = tuple(r.start + n for r, n in zip(box[1:], p))
        if p not in given:
          start = self._start(d.result, self._points, (0,) + p)
          cpp.memset(f'{d.result.name} + {start}', points, datatype.ctype())

    flops = 0
    with hoisted(cpp, datatype, d.alpha, '_alpha') as alpha:
      scaled = d.alpha != 1.0
      for _, start, products in self._columns:
        cpp('#pragma omp simd')
        with cpp.For(f'int {index} = 0; {index} < {points}; ++{index}'):
          for n, (left, right) in enumerate(products):
            target = f'{datatype.ctype()} _sum =' if n == 0 else '_sum +='
            cpp(f'{target} {at(d.leftTerm, left)} * {at(d.rightTerm, right)};')
          cpp(f'{at(d.result, start)} {"+=" if d.add else "="} {f"{alpha} * " if scaled else ""}_sum;')
        flops += points * (2 * len(products) - 1 + int(scaled) + int(d.add))
    return flops
