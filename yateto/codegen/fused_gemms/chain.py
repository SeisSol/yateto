"""Putting adjacent contractions into the chain a backend takes them as."""

from ... import ir
from ...description import isImmediate
from .factory import Description, available, generator


def fuseChains(region, arch, gemm_cfg, target, attrs=None):
  """Replace every run of adjacent matrix products by the chain they form.

  A backend that takes a chain writes one kernel for all of it, and what one
  product leaves behind the next reads without going through the memory the
  kernel was given. Which products it may take together is a question about
  what stands next to what, so it is asked of the region.

  Two statements that do not run together are not next to each other here:
  a guarded statement stands in a region of its own, so a chain never spans
  one guard and another, nor a guard and no guard at all.
  """
  if available(gemm_cfg, target):
    _fuse(region, _readsAfter(region), lambda statements: ir.FusedGEMMs(
      statements, generator(arch, Description(statements), gemm_cfg, target, attrs)))
  return region


def _fuse(region, reads, fused):
  ops = []
  chain = _Chain(reads)
  for op in region.ops:
    for nested in op.regions():
      _fuse(nested, reads, fused)
    if chain.takes(op):
      continue
    ops.extend(chain.close(fused))
    if not chain.takes(op):
      ops.append(op)
  ops.extend(chain.close(fused))
  region.ops = ops


def _readsAfter(region):
  """Per product, the names of what the statements after it read."""
  reads = {}
  seen = set()

  def visit(region):
    for op in reversed(region.ops):
      for nested in op.regions():
        visit(nested)
      if isinstance(op, ir.If):
        seen.update(var.viewed().name for var in op.condition.variables())
      if isinstance(op, ir.TensorOp):
        reads[id(op)] = frozenset(seen)
        reached = op.terms + ([op.result] if op.add else [])
        seen.update(term.name for term in reached if hasattr(term, 'memoryLayout'))

  visit(region)
  return reads


class _Chain:
  """The products collected so far, as long as they can be one kernel.

  What a chain may be is what its generator can run as one kernel. chainforge
  keeps the temporaries of a chain in the kernel's own memory, and only there,
  and hands the kernel the scale factors of its last product alone:

  * a temporary a chain reads is one it wrote -- one of an earlier statement
    is not in the kernel's memory -- and one it writes is one nothing after
    the chain reads, since it never leaves that memory. Nor does a product of
    the chain accumulate into a temporary: the generator makes a new one for
    every product that writes one.
  * only its last product is scaled by a factor the kernel is handed at run
    time.
  * no operand is a window into a tensor: the generator would take it for a
    matrix of its own, and no longer see that it is the tensor the chain
    writes or reads elsewhere. And none is a matrix without an address.
  * all its operands are in one precision, which is the one of the kernel.

  A product that cannot be in a chain is a statement of its own. Where the
  temporaries a chain writes are read after it, the chain loses products from
  its end until none are.
  """

  def __init__(self, reads):
    self._reads = reads
    self._statements = []

  def takes(self, op):
    """Whether the statement is one the chain goes on with, which it then has."""
    if not self._isProduct(op) or self._accumulatesIntoTemporary(op):
      return False
    if self._statements and not isinstance(self._statements[-1].alpha, (int, float)):
      return False
    if not self._temporariesRead(op) <= self._written():
      return False
    if len({self._datatypes(statement) for statement in self._statements + [op]}) > 1:
      return False
    self._statements.append(op)
    return True

  def close(self, fused):
    """The chain as one statement, and the products that are not part of it."""
    chain, self._statements = self._statements, []
    alone = []
    while chain and self._written(chain) & self._reads[id(chain[-1])]:
      alone.insert(0, chain.pop())
    return ([fused(chain)] if chain else []) + alone

  @classmethod
  def _isProduct(cls, op):
    return isinstance(op, ir.LoopOverGEMM) and op.isPureGEMM() and \
      len(cls._datatypes(op)) == 1 and \
      not any(operand.isView() or isImmediate(operand) for operand in [op.result] + op.terms)

  @staticmethod
  def _datatypes(op):
    return frozenset(operand.datatype for operand in [op.result] + op.terms)

  @staticmethod
  def _accumulatesIntoTemporary(op):
    return op.add and op.result.is_temporary

  @staticmethod
  def _temporariesRead(op):
    return {term.name for term in op.terms if term.is_temporary}

  def _written(self, statements=None):
    return {op.result.name for op in (self._statements if statements is None else statements)
            if op.result.is_temporary}
