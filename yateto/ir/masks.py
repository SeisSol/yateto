"""Keeping truth values as wide as the numbers they are decided on."""

from .. import ops as operations
from ..type import Datatype
from .address import entry
from .core import Buffer
from .fusion import _vectorizes
from .ops import (Arith, Call, Const, Fold, If, Load, Loop, Memset, Pointer,
                  Read, Store, Yield)

#: By its size in bytes, the integer to keep a truth value in.
_INTEGERS = {datatype.size(): datatype
             for datatype in (Datatype.I8, Datatype.I16, Datatype.I32, Datatype.I64)}

#: What does to a zero and a one what it does to the truth values.
_BITWISE = (operations.And, operations.Or, operations.Xor)


def widenMasks(region):
  """Store truth values in integers as wide as the numbers next to them.

  How many iterations of a loop run at once is up to the narrowest type in it.
  A truth value takes a byte, so next to doubles, with registers of 64 bytes,
  a compiler makes one step of 64 iterations -- and runs the other 61 of a
  loop over 125 points entry by entry, or vectorizes nothing at all. Truth
  values that are as wide as the numbers leave the steps as they are.

  This is for the buffers that nobody but the kernel sees, and that it only
  asks whether a value holds. What it is handed is stored the way its owner
  has it. And what it calculates with stays a byte: most processors have no
  instruction that turns several wide integers into numbers.

  Whether any or all of the values hold is asked in a loop of its own, whose
  order does not matter. So that one takes several values at once, too.
  """
  masks = {}
  for loop in _loops(region):
    accesses = [op for op in loop.regions()[0] if isinstance(op, (Load, Store))]
    for op in accesses:
      if op.buffer.datatype.isBool():
        masks[op.buffer.name] = max(masks.get(op.buffer.name, 0), _widest(accesses))

  narrow = _staysNarrow(region)
  integers = {name: _INTEGERS[size] for name, size in masks.items()
              if size in _INTEGERS and name not in narrow}
  for op in region.walk():
    if isinstance(op, (Load, Store, Memset)) and op.buffer.name in integers:
      buffer = op.buffer
      op.buffer = Buffer(buffer.name, integers[buffer.name], buffer.memoryLayout,
                         buffer.eqspp, buffer.temporary, buffer.numbers)

  _vectorizeFolds(region)
  return region


def _loops(region):
  return [op for op in region.walk() if isinstance(op, (Loop, Fold))]


def _widest(accesses):
  """The size of the widest entry that is read or written."""
  return max((op.buffer.datatype.size() for op in accesses), default=0)


def _staysNarrow(region):
  """The buffers that somebody else reads or writes, or that hold more than
  truth values to somebody."""
  narrow = set()
  for op in region.walk():
    if isinstance(op, Pointer) or (isinstance(op, (Load, Store, Memset))
                                   and not op.buffer.temporary):
      narrow.add(op.buffer.name)
    elif isinstance(op, Call) and not op.states():
      # it may touch any of them
      return {other.buffer.name for other in region.walk()
              if isinstance(other, (Load, Store, Memset))}
    elif isinstance(op, (Call, If)):
      narrow |= {buffer.name for buffer in op.touches()}
    elif isinstance(op, Store) and (
        op.value.datatype != Datatype.BOOL
        or not (op.accumulate is None or isinstance(op.accumulate, _BITWISE))):
      narrow.add(op.buffer.name)
    narrow |= {value.buffer.name for value in _numbers(op) if isinstance(value, Load)}
  return narrow


def _numbers(op):
  """The operands that are more than truth values to the operation."""
  if isinstance(op, Arith):
    # the condition of a choice is none of the values it chooses from
    values = op.args[:2] if isinstance(op.operation, operations.Ternary) else op.args
    types = [op.datatype] + [value.datatype for value in values]
  elif isinstance(op, Store):
    values, types = [op.value], [op.buffer.datatype]
  elif isinstance(op, Fold):
    values = [op.yielded()]
    types = [op.datatype if isinstance(op.operation, _BITWISE) else None]
  else:
    return []
  return [] if all(datatype == Datatype.BOOL for datatype in types) else values


def _vectorizeFolds(region, inside=False):
  """`inside`: whether a loop around the region is vectorized."""
  for op in region.ops:
    if isinstance(op, Fold) and op.datatype == Datatype.BOOL \
       and isinstance(op.operation, _BITWISE):
      op.running = _INTEGERS.get(_widest([inner for inner in op.region.walk()
                                          if isinstance(inner, Load)]))
      op.simd = not inside and all(_goesAlong(inner, op.index) for inner in op.region)
    vectorized = isinstance(op, Loop) and (op.simd or op.collapse is not None)
    for nested in op.regions():
      _vectorizeFolds(nested, inside or vectorized)


def _goesAlong(op, index):
  """Whether one step of the index is one step in memory, if any, and nothing
  that is run entry by entry."""
  if isinstance(op, Load):
    offset = entry(op.buffer, op.coords)
    return offset is not None and offset.coefficient(index) in (0, 1)
  return isinstance(op, (Const, Read, Yield)) or (isinstance(op, Arith) and _vectorizes(op))
