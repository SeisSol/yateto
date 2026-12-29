"""Keeping in the loop body what a nest would otherwise put in memory."""

from collections import Counter

from .. import ops as operations
from .address import entry
from .core import ValueOp
from .dependence import Touched
from .ops import (Arith, Call, Const, If, Load, Loop, Memset, Pointer, Scope,
                  Store)


def scalarize(region):
  """Read back what was just written, and stop writing what nobody reads.

  A statement that leaves its result in a buffer for the next one to read is
  a pass over memory that a nest sharing both statements need not make: the
  value is still there, in the iteration that produced it. Once nothing reads
  a temporary any more, writing it is work with no reader, and the buffer
  goes with it.
  """
  _forwardAll(region)
  # Asked of the whole kernel, and only once: what a nest writes for the next
  # nest to read is dead within that nest and alive in the region.
  _dropDeadStores(region)
  _dropUnusedValues(region)
  _dropEmptyRegions(region)
  return region


def _forwardAll(region):
  for op in region.ops:
    for nested in op.regions():
      _forwardAll(nested)
    if isinstance(op, Loop) and not op.isUnrollable():
      _forward(op.region)
      _dropOverwritten(op.region)


def _forward(region):
  """Within one iteration, a load of what was just stored is that value."""
  uses = Counter(_place(op) for op in region if isinstance(op, (Load, Store)))
  known = {}
  replaced = {}
  ops = []
  for op in region.ops:
    _substitute(op, replaced)

    if isinstance(op, Load):
      place = _place(op)
      if place in known:
        value = replaced[id(op)] = known[place]
        # an expression is spelled in the types of its own operands, and what
        # is read back is what the buffer held: a local of that type
        value.materialize |= isinstance(value, Arith)
        continue
      if place is not None:
        known[place] = op

    elif isinstance(op, Store):
      place = _place(op)
      if op.accumulate is not None and place is not None and uses[place] > 1:
        # what it accumulates into is a value of this iteration, so the
        # combination is one too and the store just puts the result there
        if place not in known:
          known[place] = Load(op.buffer, op.coords)
          ops.append(known[place])
        op.value = Arith(op.accumulate, [known[place], op.value], op.buffer.datatype)
        op.accumulate = None
        ops.append(op.value)
      known = {other: value for other, value in known.items() if _differ(other, place, op)}
      if place is not None and op.accumulate is None:
        if op.value.datatype != op.buffer.datatype:
          # the buffer holds it in a type of its own
          op.value = _converted(op.value, op.buffer.datatype)
          ops.append(op.value)
        known[place] = op.value

    elif not isinstance(op, ValueOp) or op.regions():
      # whatever else writes something, inside of it or by itself
      touched = Touched.of(op)
      known = {} if touched is None else {
        place: value for place, value in known.items() if place[0] not in touched.writes}

    ops.append(op)

  region.ops = ops


def _converted(value, datatype):
  if isinstance(value, Const):
    return Const(value.value, datatype)
  return Arith(operations.Typecast(datatype), [value], datatype)


def _substitute(op, replaced):
  if isinstance(op, Arith):
    op.args = [replaced.get(id(arg), arg) for arg in op.args]
  elif hasattr(op, 'value') and not isinstance(op, ValueOp):
    op.value = replaced.get(id(op.value), op.value)
  for region in op.regions():
    for inner in region:
      _substitute(inner, replaced)


def _dropOverwritten(region):
  """Stop writing what the same iteration writes over before anyone reads it."""
  overwritten = set()
  ops = []
  for op in reversed(region.ops):
    place = _place(op) if isinstance(op, (Load, Store)) else None
    if isinstance(op, Store) and place in overwritten:
      continue
    if isinstance(op, Load) or (isinstance(op, Store) and op.accumulate is not None):
      overwritten = {other for other in overwritten if _differ(other, place, op)}
    elif isinstance(op, Store) and place is not None:
      overwritten.add(place)
    elif not isinstance(op, (Store, ValueOp)) or op.regions():
      overwritten.clear()
    ops.append(op)
  region.ops = ops[::-1]


def _place(op):
  """Which entry of which buffer an access touches, or None where it is unclear.

  Named by the offset the access is formed from rather than by the coordinate
  it spells, so that two views into one buffer -- one coordinate, two entries
  -- are told apart.
  """
  offset = entry(op.buffer, op.coords)
  return None if offset is None else (op.buffer.name, offset)


def _differ(place, other, access):
  """Whether the place is another one than `other`, that of the access, in one
  and the same iteration."""
  if place[0] != access.buffer.name:
    return True
  if other is None:
    # it may land anywhere in its buffer
    return False
  distance = place[1] - other[1]
  return distance.isConstant() and distance.constant() != 0


def _dropDeadStores(region):
  """Stop writing a temporary nothing reads back."""
  read = set()
  opaque = False
  for op in region.walk():
    if isinstance(op, Load):
      read.add(op.buffer.name)
    elif isinstance(op, Pointer):
      read.add(op.buffer.name)
    elif isinstance(op, Store) and op.accumulate is not None:
      read.add(op.buffer.name)
    elif isinstance(op, Call):
      if not op.states():
        opaque = True
      else:
        read |= op.names()
    elif isinstance(op, If):
      read |= {buffer.name for buffer in op.touches()}
  if opaque:
    return

  def dead(op):
    if isinstance(op, (Store, Memset)):
      return op.buffer.temporary and op.buffer.name not in read
    return False

  _prune(region, dead)


def _dropUnusedValues(region):
  """A value nobody reads is arithmetic nobody asked for."""
  while True:
    used = set()
    for op in region.walk():
      for operand in op.operands():
        used.add(id(operand))
    def unused(op, used=used):
      return isinstance(op, ValueOp) and id(op) not in used
    if not _prune(region, unused):
      return


def _prune(region, condition):
  removed = False
  for op in region.ops:
    for nested in op.regions():
      removed |= _prune(nested, condition)
  kept = [op for op in region.ops if not condition(op)]
  if len(kept) != len(region.ops):
    region.ops = kept
    removed = True
  return removed


def _dropEmptyRegions(region):
  """A loop with nothing left in it is a loop with nothing to do."""
  while _prune(region, lambda op: isinstance(op, (Loop, Scope, If))
               and len(op.region) == 0):
    pass


def buffers(region):
  """Every buffer the region still mentions, by name."""
  found = {}
  for op in region.walk():
    if isinstance(op, (Load, Store, Memset, Pointer)):
      found.setdefault(op.buffer.name, op.buffer)
    elif isinstance(op, If) or (isinstance(op, Call) and op.states()):
      for buffer in op.touches():
        found.setdefault(buffer.name, buffer)
  return found
