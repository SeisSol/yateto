import itertools

from .. import ops as operations
from ..ast.indices import BoundingBox, Range
from ..description import hasStorage, isImmediate
from .build import accumulation, factorOf, indexMap, load, loopNest, scaled, zero
from .core import Buffer, Builder, Entries, Region
from .ops import Arith, Const, Fold, Loop, Read, Store, Yield


def lowerScaleAdd(op):
  """``result <op>= alpha * term`` as loops.

  One loop nest over the destination's index space. The operand is read at the
  coordinates its own index tuple names, so a permuted operand addresses the
  same loop variables in another order and one that lacks an index does not
  address it at all -- a transposition and a broadcast are the same lowering
  seen from two index maps.

  A factor of zero makes the operand irrelevant, and with it everything about
  where it reaches: what is left is the zero it scales to, or, accumulated,
  nothing at all.
  """
  if op.alpha == 0.0:
    return _nothing(op)

  region, builder, factor = _prologue(op)
  indices = indexMap(op.result.indices)
  body = _iteration(builder, op, indices)

  value = _operand(body, op.terms[0], indices)
  _store(body, op, indices, value, factor)
  return region


def lowerElementwise(op):
  """``result <op>= alpha * f(terms...)`` as loops.

  Every operand is read at the coordinates of its own index tuple, so one that
  lacks an index the destination has is read again for every value of it. An
  operand that is passed by value has no coordinates and is named directly.

  An operand narrower than the range it sits on has no value past its own end
  -- reading it there would read a neighbouring entry. So the range is cut
  where an operand starts or stops: over each block that leaves, an operand is
  either readable throughout or structurally zero throughout, and the zero
  goes into the operation as a literal. One block, which is the usual case, is
  one plain nest. Entry by entry there is nothing to cut, since every operand
  is asked at every entry.
  """
  if any(rng.size() == 0 for rng in op.loopRanges.values()):
    # there is no entry at which the operation is not zero
    return _nothing(op)

  region, builder, factor = _prologue(op)
  indices = indexMap(op.result.indices)

  if op.unrolled:
    body = _iteration(builder, op, indices)
    args = [_operand(body, term, indices) for term in op.terms]
    _apply(body, op, indices, args, factor)
    return region

  spans = [_span(term) for term in op.terms]
  for block in _blocks(op, spans):
    body = loopNest(builder, [indices[index] for index in op.result.indices], block)
    args = [_operand(body, term, indices)
            if all(block[index] in rng for index, rng in span.items())
            else body.add(Const(0, term.datatype))
            for term, span in zip(op.terms, spans)]
    _apply(body, op, indices, args, factor)
  return region


def _nothing(op):
  """What is left of a statement whose value is zero: the zero, or nothing."""
  region = Region()
  if not op.add:
    zero(Builder(region), Buffer.fromDescription(op.result))
  return region


def _apply(builder, op, indices, args, factor):
  """The operation on its operands, and the store of what it comes to."""
  value = builder.add(Arith(op.optype, args, op.result.datatype))
  _store(builder, op, indices, value, factor)


def _span(term):
  """By index, the range over which an operand has values.

  An operand without storage -- a number the operation was written with, a
  value the kernel is handed -- is the same wherever it is read.
  """
  if not hasattr(term, 'memoryLayout') or len(term.indices) == 0:
    return {}
  return dict(zip(term.indices, BoundingBox.fromSpp(term.eqspp)))


def _blocks(op, spans):
  """The space of the statement, cut along the bounds of its operands."""
  axes = []
  for index in op.result.indices:
    whole = op.loopRanges[index]
    cuts = {whole.start, whole.stop}
    for span in spans:
      if index in span:
        cuts.update(cut for cut in (span[index].start, span[index].stop)
                    if whole.start < cut < whole.stop)
    bounds = sorted(cuts)
    axes.append([Range(start, stop) for start, stop in zip(bounds, bounds[1:])])
  for block in itertools.product(*axes):
    yield dict(zip(op.result.indices, block))


def lowerReduction(op):
  """``result <op>= alpha * fold(term over one index)`` as loops.

  One loop nest over the destination's index space, and inside it a fold over
  the index the destination does not have. The fold and the store stand in the
  body of that nest like any other pair of operations: whoever reads the
  destination back in the same iteration reads the value, not the memory.
  """
  region, builder, factor = _prologue(op)
  indices = indexMap(op.terms[0].indices)
  body = _iteration(builder, op, indices)

  contribution = Builder()
  value = _operand(contribution, op.terms[0], indices)
  contribution.add(Yield(value))
  folded = body.add(Fold(indices[op.sumIndex], op.sumRange, op.optype,
                         contribution.region(), op.result.datatype,
                         name='_acc'))

  if op.sumRange.size() < op.terms[0].indices.indexSize(op.sumIndex) \
     and op.optype.neutral(op.result.datatype) != 0:
    # the operand is zero in the rest of the index, which a sum does not notice
    # but a maximum does
    rest = body.add(Const(0, op.result.datatype))
    folded = body.add(Arith(op.optype, [folded, rest], op.result.datatype))

  # Whatever is folded, what comes out is added to the destination like any
  # other value.
  _store(body, op, indices, folded, factor)
  return region


def _prologue(op):
  """The region, a builder for it, and the factor the statement scales by.

  Everything the destination is not going to be written over is zeroed first.
  The factor is made once, outside the nest.
  """
  region = Region()
  builder = Builder(region)

  if not op.add:
    # where the statement names the entries it visits, the ones it writes are
    # not a box, and the whole of the destination is zeroed
    boxes = [] if op.unrolled else [
      BoundingBox([op.loopRanges[index] for index in op.result.indices])]
    zero(builder, Buffer.fromDescription(op.result), *boxes)

  factor = factorOf(op.alpha, op.result.datatype)
  if factor is not None:
    builder.add(factor)
  return region, builder, factor


def _iteration(builder, op, indices):
  """A builder for the body of the nest the statement runs over."""
  order = [indices[index] for index in op.result.indices]
  if op.unrolled:
    entries = sorted(zip(*op.result.eqspp.nonzero()), key=lambda entry: entry[::-1])
    loop = builder.add(Loop(order, Entries(entries)))
    return Builder(loop.region)
  return loopNest(builder, order, op.loopRanges)


def _operand(builder, term, indices):
  """How one operand of a statement is read."""
  if not hasattr(term, 'memoryLayout'):
    # a number the operation was written with, which stays as it was written
    return builder.add(Const(term, None))
  if not hasStorage(term) and not isImmediate(term):
    # passed by value: it has a name and no storage to address
    return builder.add(Read(term.name, term.datatype, hoist=False))
  buffer = Buffer.fromDescription(term)
  return builder.add(load(buffer, [indices[index] for index in term.indices]))


def _store(builder, op, indices, value, factor):
  """Write the value to the destination, scaled and combined as asked."""
  accumulate, factor = accumulation(op.add, factor)
  scaledValue = scaled(value, factor, op.result.datatype)
  if scaledValue is not value:
    builder.add(scaledValue)
  builder.add(Store(Buffer.fromDescription(op.result),
                    [indices[index] for index in op.result.indices],
                    scaledValue, accumulate))
