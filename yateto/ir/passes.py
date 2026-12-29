from .. import ops as operations
from .build import load, scaled
from .core import Region
from .ops import (Arith, Const, Fold, If, Load, Loop, Memset, Read, Scope,
                  Store, Yield)


def mergeGuards(region):
  """Put what runs under one guard, one after the other, under one test.

  Two guarded statements standing next to each other under the same guard are
  two tests of the same thing with nothing in between. Deciding it twice costs
  a branch and says it twice -- and to whoever walks the region afterwards
  they are two places rather than one, which is the difference between what
  may be rewritten together and what may not.
  """
  ops = []
  for op in region.ops:
    for nested in op.regions():
      mergeGuards(nested)
    if isinstance(op, If) and ops and isinstance(ops[-1], If) \
       and ops[-1].condition == op.condition:
      ops[-1].region.extend(op.region)
      continue
    ops.append(op)
  region.ops = ops
  return region


def unroll(region):
  """Replace every loop that states its entries by copies of its body.

  This is what a sparse operand needs and the only thing it needs: pinning the
  indices turns the coordinates into numbers, an address in a sparse layout
  exists for numbers, and an entry the layout does not keep becomes a zero on
  the way. Everything before this pass sees one loop over a set of entries and
  can reason about it as a loop.
  """
  ops = []
  for op in region.ops:
    for nested in op.regions():
      unroll(nested)
    if isinstance(op, Loop) and op.isUnrollable():
      for entry in op.domain.entries:
        pinned = dict(zip(op.index, entry))
        ops.extend(_clone(op.region, pinned, {}))
    else:
      ops.append(op)
  region.ops = ops
  return region


def _clone(region, pinned, mapping):
  """A copy of the region's ops with `pinned` indices replaced by their values.

  `mapping` carries values from the original ops to their copies. A value the
  region reads but does not produce -- a factor hoisted out of the loop, say --
  is not in it and is referred to unchanged.
  """
  cloned = []
  for op in region.ops:
    copy = _cloneOp(op, pinned, mapping)
    # an operation that folds to one of its operands is that operand, which
    # stands in the region already, or outside of it
    if not any(copy is mapping.get(id(operand), operand) for operand in op.operands()):
      cloned.append(copy)
    mapping[id(op)] = copy
  return cloned


def _cloneOp(op, pinned, mapping):
  value = lambda operand: mapping.get(id(operand), operand)
  coords = lambda op: [coord.substituted(pinned) for coord in op.coords]

  if isinstance(op, Load):
    # folds to a zero where the layout keeps nothing at the pinned entry, and
    # to the number itself where the operand's data is in the code
    return _alike(load(op.buffer, coords(op)), op)
  if isinstance(op, Const):
    return Const(op.value, op.datatype)
  if isinstance(op, Read):
    return Read(op.expression, op.datatype, op.name, hoist=op.materialize)
  if isinstance(op, Arith):
    args = [value(arg) for arg in op.args]
    if op.operation == operations.Mul() and len(args) == 2:
      # A multiplication by a constant is the one arithmetic the pinning can
      # change: the operand it scales may have become a zero, or a number.
      for factor, scaledValue in (args, reversed(args)):
        if isinstance(factor, Const):
          folded = scaled(scaledValue, factor, op.datatype)
          return folded if folded is scaledValue else _alike(folded, op)
    return _alike(Arith(op.operation, args, op.datatype), op)
  if isinstance(op, Store):
    return Store(op.buffer, coords(op), value(op.value), op.accumulate)
  if isinstance(op, Memset):
    return Memset(op.buffer, op.offset, op.count)
  if isinstance(op, Scope):
    copy = Scope(Region())
    copy.region.extend(_clone(op.region, pinned, mapping))
    return copy
  if isinstance(op, Loop):
    copy = Loop(op.index, op.domain, Region(), op.simd, op.collapse)
    copy.region.extend(_clone(op.region, pinned, mapping))
    return copy
  if isinstance(op, Fold):
    copy = Fold(op.index, op.domain, op.operation, Region(), op.datatype, op.name)
    copy.simd, copy.running = op.simd, op.running
    copy.region.extend(_clone(op.region, pinned, mapping))
    return copy
  if isinstance(op, Yield):
    return Yield(value(op.value))

  raise NotImplementedError(f'{type(op).__name__} cannot be cloned yet.')


def _alike(copy, op):
  """The copy of a value, with what the original asked for: a name, a local."""
  copy.name = op.name
  copy.materialize = op.materialize and not isinstance(copy, Const)
  return copy
