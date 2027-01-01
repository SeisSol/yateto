"""Reading what a kernel has computed already instead of computing it again."""

import collections
import copy

from .. import aspp
from ..guard import Guard
from ..ops import CommutativeMonoidMixin
from ..description import IndexedTensorDescription
from .transformer import GraphPass, Liveness, liveAtTheEnd


class ReuseComputations(GraphPass):
  """Read every value from the first variable that holds it.

  A kernel that is written down for several points in time computes for each of
  them what none of them changes, and a quantity that two formulas need is
  computed in both. The statements say so: two of them that do the same to the
  same values come to the same value. So every value gets a number, a statement
  that comes to one that has a number already does nothing new, and whoever
  reads its result can read the earlier one. What nobody reads then is dropped.

  Not every kernel gets faster by that. A value that is kept has to be stored
  and read back, and next to where it is needed it may be computed in less
  time. So this is for the caller to ask for.
  """

  def __init__(self):
    super().__init__()
    #: the number of a value, by what it comes from
    self._numbers = {}
    #: per name, the number of the value it holds, the guard under which that
    #: was assigned, and what it holds where the guard does not hold
    self._held = {}
    #: per number, the variables that the value has been written to
    self._holders = collections.defaultdict(list)

  def visit(self, region):
    # What nobody has read from the start stays as it is. The kernel takes the
    # operands of all statements it was written with, whether it needs them.
    idle = set(range(len(region.ops))) - self._needed(region.ops)
    statements = [self._numbered(op) for op in region.ops]
    needed = self._needed(statements, idle)
    region.ops[:] = [op for position, op in enumerate(statements) if position in needed]
    return region

  def _numbered(self, statement):
    """The statement with its operands read from where their values have been
    first, and with its own result numbered."""
    guard = statement.getGuard()
    operands = [self._first(operand, statement) for operand in statement.operands]
    if any(new is not old for new, old in zip(operands, statement.operands)):
      statement = copy.copy(statement)
      statement.operands = operands

    result = statement.result
    value = self._number(self._key(statement))
    if statement.add:
      value = self._number(('sum', self._read(result, guard), value))
    if result.isView():
      value = self._number(('window', self._held.get(result.name), self._window(result), value))
    self._held[result.name] = (value, guard, None if guard.isAlways() else self._held.get(result.name))
    if not result.isView():
      self._holders[value].append(result)
    return statement

  def _number(self, origin):
    return self._numbers.setdefault(origin, len(self._numbers))

  def _read(self, operand, guard):
    """The number of the value that an operand has under a guard."""
    whole = self._heldBy(operand.name, self._held.get(operand.name), guard)
    return self._number(('part', whole, self._window(operand))) if operand.isView() else whole

  def _heldBy(self, name, held, guard):
    if held is None:
      # what the caller has put there
      return self._number(('given', name))
    value, assigned, before = held
    if guard.implies(assigned):
      return value
    if (guard & assigned).isNever():
      return self._heldBy(name, before, guard)
    return self._number(('either', assigned, value, self._heldBy(name, before, guard)))

  @staticmethod
  def _window(operand):
    return tuple(tuple(bounds) for bounds in operand.memoryLayout.relranges())

  def _key(self, statement):
    """What a statement does and to what, whatever the indices are called."""
    names = {}
    positions = lambda indices: tuple(names.setdefault(index, len(names)) for index in indices)
    result = statement.result
    shape = positions(result.indices), tuple(result.indices.shape())
    guard = statement.getGuard()
    operands = [(self._read(operand, guard), positions(operand.indices), operand.datatype)
                for operand in statement.operands]
    template = tuple(statement.termTemplate or ())
    if len(operands) == 2 and all(term is None for term in template) \
       and isinstance(statement.optype, CommutativeMonoidMixin):
      operands.sort(key=lambda operand: operand[:2])
    summed = None if statement.sumIndex is None else positions([statement.sumIndex])
    scalar = None if statement.hasTrivialScalar() else str(statement.scalar)
    return (statement.kind, statement.optype, template, scalar, summed, shape,
            result.datatype, tuple(operands))

  def _first(self, operand, statement):
    """The operand, read from the first variable that still holds its value."""
    variable = operand.viewed()
    if variable.isGlobal():
      return operand
    guard = statement.getGuard()
    value = self._read(variable, guard)
    for holder in self._holders[value]:
      if holder.name == variable.name:
        break
      if holder.name != statement.result.name and self._read(holder, guard) == value \
         and holder.datatype == variable.datatype \
         and holder.memoryLayout == variable.memoryLayout \
         and (operand.isView() or self._covers(holder.eqspp, operand.eqspp)):
        self.rewrites += 1
        if operand.isView():
          return IndexedTensorDescription.view(holder, operand.indices, operand.memoryLayout,
                                               operand.eqspp)
        return operand.readFrom(holder)
    return operand

  @staticmethod
  def _covers(pattern, entries):
    """Whether there is a value where one is read."""
    return aspp.array_equal(aspp.add(pattern, entries), pattern)

  @staticmethod
  def _needed(statements, anyway=()):
    """The positions of the statements whose results somebody reads, the caller
    for one, and of those that are to stay `anyway`."""
    live = liveAtTheEnd(statements)
    needed = set()
    for position, statement in reversed(list(enumerate(statements))):
      result = statement.result
      if result.isGlobal() or (result, statement.getGuard()) in live or position in anyway:
        live = Liveness._before(statement, live)
        needed.add(position)
    return needed
