from .. import ops
from ..guard import Bit, Guard
from ..ir.core import Op
from ..ir.tensor import mayFuseGroups

def _productGroups(node):
  """The index groups a product is formed over, or None where it is no product."""
  from ..ast.node import LoopOverGEMM
  if not isinstance(node, LoopOverGEMM):
    return None
  return node.m(), node.n(), node.k()


class ProgramAction(Op):
  """One statement of the kernel, stated over tensors.

  A destination, the operands read into it, whether the value is added to what
  is already there, a factor, and the guard it runs under. And, for whoever is
  to write it, which kind of statement it is and what that kind says beyond its
  operands. The tree it was first written down in answers none of it.
  """

  #: What a statement says beyond its operands, per kind. Read off the node
  #: once, where the node still is, and never again.
  _FACTS = ('groups', 'prefetch', 'optype', 'termTemplate', 'nodeTermIndices',
            'loopIndices', 'transA', 'transB', 'pointwise', 'sumIndex',
            'datatype')

  @classmethod
  def copy(cls, result, operand, add, scalar=None, condition=True):
    """A statement that reads one operand as it stands."""
    return cls('Copy', result, [operand], operand.indices, operand.eqspp,
               add, scalar, condition)

  @classmethod
  def of(cls, node, result, operands, add, scalar=None, condition=True):
    """The statement a node states, over these operands."""
    ask = lambda name: getattr(node, name)() if hasattr(node, name) else None
    return cls(type(node).__name__, result, operands, node.indices, node.eqspp(),
               add, scalar, condition,
               groups=_productGroups(node),
               prefetch=node.prefetch,
               optype=getattr(node, 'optype', None),
               termTemplate=getattr(node, 'termTemplate', None),
               nodeTermIndices=getattr(node, 'nodeTermIndices', None),
               loopIndices=ask('loopIndices'),
               transA=ask('transA'),
               transB=ask('transB'),
               pointwise=ask('pointwise'),
               sumIndex=ask('sumIndexName'),
               datatype=node.datatype)

  def __init__(self, kind, result, operands, indices, eqspp, add, scalar=None,
               condition=True, **facts):
    #: Which kind of statement it is, which is what decides who writes it.
    self.kind = kind
    self.result = result
    self.operands = operands
    #: What the statement computes -- the indices it is stated over and the
    #: entries it has values at.
    self.indices = indices
    self.eqspp = eqspp
    self.add = add
    self.scalar = scalar
    #: The guard it runs under. A guard, not something a guard is made of: it
    #: is asked for far more often than it is set.
    self.condition = Guard.coerce(condition)
    for name in self._FACTS:
      setattr(self, name, facts.get(name))

  def isCopy(self):
    """Whether the statement reads one operand as it stands."""
    return self.kind == 'Copy'

  def copied(self):
    """The operand a plain copy reads."""
    return self.operands[0]

  def isCompound(self):
    return self.add

  def hasTrivialScalar(self):
    # One, because a scaling is a multiplication: Elementwise.scalingOperands
    # only recognises one under ops.Mul(), which is also the only ring the
    # contraction backends implement. A scaling under another ring would need
    # that operation's neutral element here.
    return self.scalar is None or self.scalar == ops.Mul().neutral()

  def getGuard(self):
    return self.condition

  def fillTerms(self, terms):
    """The operands in their original order, with the immediates put back."""
    return [terms[index] if template is None else template
            for template, index in zip(self.termTemplate, self.nodeTermIndices)]

  def reads(self):
    """The storage the operands reach."""
    return set([var.viewed() for var in self.operands])

  def variables(self):
    V = self.reads()
    if self.add:
      V = V | self.result.variables()
    return V

  def guardVariables(self):
    """Variables read to evaluate this action's guard."""
    return self.getGuard().variables()

  def allVariables(self):
    return self.variables() | self.guardVariables()

  def setVariablesWritable(self, name):
    self.result.setWritable(name)
    for operand in self.operands:
      operand.setWritable(name)

  def mayReadOperands(self, layouts):
    """Whether the operands can be read as matrices, laid out like this.

    Only a product asks anything: everything else reads an operand entry by
    entry, and no layout stops that.
    """
    if self.groups is None:
      return True
    m, n, k = self.groups
    return mayFuseGroups(self.operands[0].indices, (m, k), layouts[0]) \
       and mayFuseGroups(self.operands[1].indices, (k, n), layouts[1])

  def resultCompatible(self, result):
    """Whether what this computes fits a destination laid out like that."""
    c1 = result.memoryLayout.isCompatible(self.eqspp)
    c2 = self.groups is None or mayFuseGroups(
      self.indices, (self.groups[0], self.groups[1]), result.memoryLayout)
    return c1 and c2

  def standsUp(self):
    """Whether this is a statement that can still be generated.

    Three things: every operand is read from storage keeping the entries it
    has values at, the operands of a product can still be read as matrices,
    and what the statement computes fits the destination it is written to.
    The same three a rewrite has to leave true, asked of the statement as it
    stands.
    """
    layouts = [operand.memoryLayout for operand in self.operands]
    return all(layout.isCompatible(operand.eqspp)
               for layout, operand in zip(layouts, self.operands)) \
       and self.mayReadOperands(layouts) \
       and self.result.memoryLayout.isCompatible(self.result.eqspp) \
       and self.resultCompatible(self.result)

  def rhs(self):
    """What is read, as it would be written down."""
    if self.isCopy():
      return str(self.operands[0])
    return '{}({})'.format(self.kind, ', '.join(str(o) for o in self.operands))


class LiveSet:
  """Maps a variable to the guard under which it is live.

  Liveness is a may-analysis, so over-approximating is always safe. The lattice
  is deliberately coarse: joining two different guards yields "live
  unconditionally". That keeps the guard language purely conjunctive -- the join
  needs no disjunction, and the kill takes a negation only where that is a
  conjunction again.

  A store into a window of a variable ends the life of the values in there,
  while those around it live on. So the variable stays live, and the window is
  noted down until something reads the variable (which is before the store, as
  liveness is found backwards). It is what makes `Y[w] <= Y[w] + X` a sum in
  place.
  """

  def __init__(self, data: dict, overwritten: dict = None):
    self.data = {k: Guard.coerce(v) for k, v in data.items()}
    #: per variable its windows whose values nobody needs, as (box, guard)
    self.overwritten = overwritten or {}

  @classmethod
  def _of(cls, data: dict, overwritten: dict):
    """The set that takes over a dictionary of guards as it is.

    There are as many sets as actions, and the analysis builds several on the
    way to each: coercing all guards over and over took most of its time.
    """
    live = cls.__new__(cls)
    live.data = data
    live.overwritten = overwritten
    return live

  def __sub__(self, other):
    """Remove variables written by an action.

    A variable that is only written under a guard survives where the guard does
    not hold, so it stays live there: a conditional result of the kernel is one
    of these, and where the condition holds, its old value is free all the
    same. Where the complement of the guard is not a guard, we widen to
    "unconditionally live".
    """
    if isinstance(other, dict):
      other = LiveSet(other)

    result = dict(self.data)
    overwritten = dict(self.overwritten)
    for var, guard in other.data.items():
      if var not in result:
        continue
      if var.isView() and not var.isWhole():
        overwritten[var.viewed()] = overwritten.get(var.viewed(), ()) + ((var.box(), guard),)
        continue
      elsewhere = guard.negation()
      survives = Guard.always() if elsewhere is None else result[var] & elsewhere
      if survives.isNever():
        del result[var]
        overwritten.pop(var.viewed(), None)
      else:
        result[var] = survives

    return LiveSet._of(result, overwritten)

  def __or__(self, other):
    if isinstance(other, dict):
      other = LiveSet(other)

    result = dict(self.data)
    for var, guard in other.data.items():
      if var in result and result[var] != guard:
        result[var] = Guard.always()
      elif var not in result:
        result[var] = guard

    # what is overwritten for the one, the other needs
    overwritten = {var: windows for mine, theirs in ((self, other), (other, self))
                   for var, windows in mine.overwritten.items() if var not in theirs.data}
    return LiveSet._of(result, overwritten)

  def __contains__(self, element):
    """``(var, guard) in live`` asks whether var is live anywhere `guard` holds.

    Of a window, it asks whether the values in the window are.
    """
    if isinstance(element, tuple):
      var, guard = element
      guard = Guard.coerce(guard)
      if var not in self.data:
        return False
      if var.isView() and any(var.box() in box and guard.implies(under)
                              for box, under in self.overwritten.get(var.viewed(), ())):
        return False
      return not (self.data[var] & guard).isNever()
    return element in self.data

  def __eq__(self, other):
    if not isinstance(other, LiveSet):
      return NotImplemented
    return self.data == other.data and self.overwritten == other.overwritten

  def guardOf(self, var):
    return self.data.get(var, Guard.never())

  def variables(self):
    return set(self.data)

  def __repr__(self):
    return f'LiveSet({self.data})'
