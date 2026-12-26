"""Putting nests that walk the same entries into one nest."""

import functools
import itertools

from .. import ops as operations
from .core import Region
from .dependence import Touched
from .ops import Arith, Const, Load, Loop, Memset, Read, Scope, Store
from .passes import _clone

#: How many entries the body of a nest reads and writes at most, once loops
#: over columns are written out in it. A compiler gives up on a loop with too
#: many of them (GCC stops at 1000), and a loop that it does not vectorize is
#: worse than two that it does.
MOST_ACCESSES = 600


def fuseLoops(region):
  """Merge the nests that walk the same entries, one after the other.

  Each of them walks them on its own today, so what one leaves in a buffer the
  next reads back from memory a whole pass later. In one nest it is read in the
  iteration that wrote it, where the value is still at hand.

  Two nests can walk the same space, loop for loop. Or they share the loop over
  the first axis alone: one computes a value per point, and the next multiplies
  all columns of a matrix by it. The loops over the columns are written out
  then, which leaves both with one loop over the points.

  A nest that hands work to someone else is left alone: what a call reads and
  writes is not stated entry by entry, so nothing can be said about running it
  bit by bit.
  """
  for op in region.ops:
    for nested in op.regions():
      fuseLoops(nested)

  for kind in (_Nest, _Points):
    region.ops = _fuse(region.ops, kind)
  return region


def _fuse(ops, kind):
  fused = []
  run = None
  for op in ops:
    nest = kind.of(op)
    if run is not None:
      if (nest is not None and run.takes(nest)) or run.lets(op):
        continue
      fused.extend(run.close())
      run = None
    if nest is not None:
      run = _Run(nest)
    else:
      fused.append(op)
  if run is not None:
    fused.extend(run.close())
  return fused


class _Run:
  """The nests collected so far, as long as they can be one nest.

  What stands between two of them -- a number that is read once, zeros for the
  rest of a buffer, a value that all points share -- moves in front of the
  first. It may where nothing that the run has done so far has to do with it.
  What stands behind the last of them stays there.
  """

  def __init__(self, nest):
    self._first = nest
    self._members = [nest]
    self._size = nest.size
    self._touched = None
    self._before = []
    self._pending = []
    # what the first members touch, said without the loops they share
    self._whole = Touched()
    self._seen = 0

  def takes(self, nest):
    """Whether the nest is one the run goes on with, which it then has.

    An iteration of the run goes through the nests in the order they had. So
    the nest may touch an entry that an earlier one does, as long as it does so
    in the same iteration and in that one alone: another one may come before
    the one it depends on, or run at the same time.
    """
    if not self._first.fits(nest) \
       or self._size + nest.size > MOST_ACCESSES \
       or self._first.touched is None or nest.touched is None:
      return False
    if self._touched is None:
      self._touched = Touched().add(self._first.touched)
    if self._touched.clashesWith(nest.touched, nest.lengths) \
       or (nest.HANDS_ON and not self._all().clashesWith(Touched.of(nest.op))):
      return False
    self._members.append(nest)
    self._size += nest.size
    self._touched.add(nest.touched)
    self._before.extend(self._pending)
    self._pending = []
    return True

  def lets(self, op):
    """Whether a statement may stand in front of the run, should it go on."""
    if not isinstance(op, (Const, Read)):
      # Whoever reads a value stands behind it, and what those two are read
      # from is nothing a kernel writes. Anything else says what it touches.
      touched = Touched.of(op) if isinstance(op, (Memset, Scope)) else None
      if touched is None or self._first.touched is None or self._all().clashesWith(touched):
        return False
    self._pending.append(op)
    return True

  def close(self):
    """The statements that the run leaves behind."""
    if len(self._members) == 1:
      return [self._first.op] + self._pending
    return self._before + [self._first.merged(self._members)] + self._pending

  def _all(self):
    for member in self._members[self._seen:]:
      self._whole.add(Touched.of(member.op))
    self._seen = len(self._members)
    return self._whole


class _Nest:
  """A chain of loops and the body it ends on, to be fused loop for loop."""

  #: whether a nest joins a run only if it goes on with what the run computes
  HANDS_ON = False

  def __init__(self, op, loops):
    self.op = op
    self.loops = loops
    #: how many iterations the loops have that the nests of a run share
    self.lengths = tuple(loop.domain.size() for loop in self._shared())
    self.size = self._accesses()
    self._vectorizes = all(_vectorizes(inner) for inner in op.region.walk())

  @classmethod
  def of(cls, op):
    """The nest that an operation is, or None where it is none.

    One that states its entries is not one this can reason about. Zeros take a
    loop of their own.
    """
    loops = _chain(op)
    if loops is None or any(isinstance(inner, Memset) for inner in op.region.walk()):
      return None
    nest = cls(op, loops)
    return nest if nest._usable() else None

  @functools.cached_property
  def touched(self):
    """What it touches in one iteration of the loops that the nests of a run
    share, or None where it does not say."""
    return Touched.of(self.op, [loop.index[0] for loop in self._shared()])

  def fits(self, other):
    """Whether the other nest walks the same space in the same way. One that
    the compiler has to run entry by entry would take the others with it."""
    return self._space() == other._space() and self._vectorizes == other._vectorizes

  def merged(self, members):
    """One nest that runs the bodies of all members, in the order they had."""
    body = Region()
    for member in members:
      rename = {theirs.index[0]: ours.index[0]
                for theirs, ours in zip(member.loops, self.loops)}
      body.extend(_clone(member.loops[-1].region, rename, {}))
    self.loops[-1].region = body
    return self.op

  def _shared(self):
    return self.loops

  def _space(self):
    # the names may differ; the ranges, their order and the clauses may not
    return ([(loop.domain.start, loop.domain.stop) for loop in self.loops],
            self.op.simd, self.op.collapse)

  def _accesses(self):
    return sum(isinstance(inner, (Load, Store)) for inner in self.op.region.walk())

  def _usable(self):
    return True


class _Points(_Nest):
  """A nest to be fused along its innermost loop, with the others written out.

  That is more code for the same work unless one nest goes on with what
  another has computed, and no use where the loop is not vectorized.
  """

  HANDS_ON = True

  def merged(self, members):
    index = self.loops[-1].index[0]
    body = Region()
    for member in members:
      *outer, innermost = member.loops
      for column in itertools.product(*[range(loop.domain.start, loop.domain.stop)
                                        for loop in outer]):
        pinned = {loop.index[0]: value for loop, value in zip(outer, column)}
        body.extend(_clone(innermost.region, {**pinned, innermost.index[0]: index}, {}))
    return Loop([index], self.loops[-1].domain, body, simd=True)

  def _shared(self):
    return self.loops[-1:]

  def _space(self):
    return self.loops[-1].domain.start, self.loops[-1].domain.stop

  def _accesses(self):
    size = super()._accesses()
    for loop in self.loops[:-1]:
      size *= loop.domain.size()
    return size

  def _usable(self):
    return self._vectorizes and (self.op.simd or self.op.collapse is not None) \
      and not any(inner.regions() for inner in self.loops[-1].region) \
      and self.size <= MOST_ACCESSES


def _chain(op):
  """The loops of a nest, outermost first, or None where it is none."""
  if not isinstance(op, Loop) or op.isUnrollable():
    return None
  loops = [op]
  while True:
    body = loops[-1].region.ops
    if len(body) != 1 or not isinstance(body[0], Loop) or body[0].isUnrollable():
      return loops
    loops.append(body[0])


def _vectorizes(op):
  """Whether a compiler runs the operation for several entries at once, which
  it cannot for most of the functions of the C library."""
  if not isinstance(op, Arith):
    return True
  return isinstance(op.operation, (operations.Sqrt, operations.Abs)) \
    or not isinstance(op.operation, (operations._FloatFunction, operations.Pow))
