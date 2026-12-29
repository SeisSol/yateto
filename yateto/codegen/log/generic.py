from itertools import product

from ...ast.indices import Indices, Range
from ..common import *
from .. import gemm
from ... import aspp
from ...memory import DenseMemoryLayout

class Generic(object):
  def __init__(self, arch, descr, target, attrs=None):
    self._arch = arch
    self._descr = descr
    self._target = target
    # passed on to the gemm generator, which is where a call into an external
    # kernel is emitted and the batch flags have to be named or not
    self._attrs = attrs

  def _pointer(self, cpp, targetName, baseName, term, loopIndices, fixed, const=True, maybeUnused=False):
    if isImmediate(term):
      # nothing to point at: the GEMM writes its numbers into the code, and
      # it has no loop index, so they are the same in every iteration
      return
    indices = term.indices & loopIndices
    addressStr = term.memoryLayout.addressString(term.indices, indices, fixed) if len(indices) > 0 else ''
    if len(addressStr) > 0:
      addressStr = ' + ' + addressStr
    attribute = '[[maybe_unused]] ' if maybeUnused else ''
    cpp('{}{} {}* {} = {}{};'.format(attribute, term.datatype.ctype(), 'const' if const else '', targetName, baseName, addressStr))

  def _alignedStart(self, term, loopIndices, fixed):
    return term.memoryLayout.isAlignedAddressString(term.indices, term.indices & loopIndices, fixed)

  def _memLayout(self, term, I, J, fixed, isResult=False):
    if len(I) == 0 and len(J) == 0:
      return DenseMemoryLayout((1,1))
    elif len(I) == 0:
      ml = term.memoryLayout.vec(term.indices, J, fixed)
      # A degenerate m dimension makes this a 1 x N GEMM. For the operands that
      # is absorbed by transA/transB (see LoopOverGEMM in ast/node.py), so the
      # dummy goes last. The result has no transC, so it needs the dummy in
      # front -- otherwise the layout comes out as N x 1 and the bounding boxes
      # disagree with (m, n).
      return ml.withDummyDimension(front=isResult)
    elif len(J) == 0:
      ml = term.memoryLayout.vec(term.indices, I, fixed)
      return ml.withDummyDimension()
    elif len(term.indices) == 2:
      return term.memoryLayout
    return term.memoryLayout.unfold(term.indices, I, J, fixed)

  def _reduce(self, term, subset, memLayout, fixed):
    return reduceSpp(term.eqspp, term.indices, subset, fixed).reshape(memLayout.shape())

  def _defuse(self, fusedRange, term, I):
    if len(I) == 1:
      return  {next(iter(I)): fusedRange}
    return term.memoryLayout.defuse(fusedRange, term.indices, I)

  def _names(self):
    """What the two operands, the result and the prefetch are called within
    the loops over the outer indices, and within those over the inner ones."""
    d = self._descr
    outer = (d.leftTerm.name, d.rightTerm.name, d.result.name, d.prefetchName)
    if len(d.outerLoopIndices) > 0:
      outer = ('_A', '_B', '_C', '_Cprefetch' if d.prefetchName is not None else None)
    inner = outer
    if len(d.innerLoopIndices) > 0:
      inner = ('_Ain', '_Bin', '_Cin', '_Cprefetchin' if d.prefetchName is not None else None)
    return outer, inner

  def _meeting(self, A, B, C):
    """The entries of two operands that meet in an entry of the result. The
    patterns hold what any product of the tensors needs, and the operands of
    one with unrolled indices are only a part of the tensors."""
    d = self._descr
    a, b, c = A.as_ndarray() != 0, B.as_ndarray() != 0, C.as_ndarray() != 0
    a, b = (a.T if d.transA else a), (b.T if d.transB else b)
    a = a & c.any(axis=1)[:, None] & b.any(axis=1)[None, :]
    b = b & c.any(axis=0)[None, :] & a.any(axis=0)[:, None]
    return aspp.general(a.T if d.transA else a), aspp.general(b.T if d.transB else b)

  def _describe(self, fixed):
    """The GEMM where the unrolled indices have the values `fixed`, None where
    the operands leave nothing to multiply; and the box of the result that it
    assigns, None where it assigns nothing."""
    d = self._descr
    _, (innerAname, innerBname, innerCname, innerPrefetchName) = self._names()

    A = d.leftTerm.indices - d.loopIndices
    B = d.rightTerm.indices - d.loopIndices
    C = d.result.indices - d.loopIndices
    Im = set(A) & set(C)
    In = set(B) & set(C)
    Ik = set(A) & set(B)

    AmemLayout = self._memLayout(d.leftTerm, Im, Ik, fixed)
    BmemLayout = self._memLayout(d.rightTerm, Ik, In, fixed)
    CmemLayout = self._memLayout(d.result, Im, In, fixed, isResult=True)

    Aeqspp = self._reduce(d.leftTerm, A, AmemLayout, fixed)
    Beqspp = self._reduce(d.rightTerm, B, BmemLayout, fixed)
    Ceqspp = self._reduce(d.result, C, CmemLayout, fixed)
    if Ceqspp.count_nonzero() == 0:
      # an operand that has been computed keeps the entries that the product
      # has no use for
      return None, None

    if fixed:
      Aeqspp, Beqspp = self._meeting(Aeqspp, Beqspp, Ceqspp)

    if fixed:
      Aeqspp, Beqspp = self._meeting(Aeqspp, Beqspp, Ceqspp)

    immediate = lambda term: immediateByAddress(term) if isImmediate(term) else None
    # The values of an operand that the GEMM takes as the tensor is laid out,
    # for a generator that builds them into its routine. Where the GEMM sees
    # the operand folded to a matrix or a vector, its entries are no longer
    # the tensor's, and the values stay behind.
    values = lambda term, layout: term.values if layout is term.memoryLayout else None
    # The operands' addressing goes along: a device GEMM generator reads it
    # to know how an element is reached, and refuses what it cannot read
    # (`BatchedOperationsAux.forge_addressing`) rather than deducing a mode
    # the tensor never stated.
    gemmDescr = gemm.Description(
      leftTerm = TensorDescription(innerAname, AmemLayout, Aeqspp, d.leftTerm.is_compute_constant, d.leftTerm.is_temporary, values=values(d.leftTerm, AmemLayout), datatype=d.leftTerm.datatype, addressing=d.leftTerm.addressing, immediate=immediate(d.leftTerm)),
      rightTerm = TensorDescription(innerBname, BmemLayout, Beqspp, d.rightTerm.is_compute_constant, d.rightTerm.is_temporary, values=values(d.rightTerm, BmemLayout), datatype=d.rightTerm.datatype, addressing=d.rightTerm.addressing, immediate=immediate(d.rightTerm)),
      result = TensorDescription(innerCname, CmemLayout, Ceqspp, d.result.is_compute_constant, d.result.is_temporary, datatype=d.result.datatype, addressing=d.result.addressing),
      transA = d.transA,
      transB = d.transB,
      alpha = d.alpha,
      beta = 1.0 if d.add else 0.0,
      arch = self._arch,
      alignedStartA = self._alignedStart(d.leftTerm, d.outerLoopIndices, fixed) and self._alignedStart(d.leftTerm, d.innerLoopIndices, fixed),
      alignedStartC = self._alignedStart(d.result, d.outerLoopIndices, fixed) and self._alignedStart(d.result, d.innerLoopIndices, fixed),
      prefetchName = innerPrefetchName
    )

    if any(extent.size() <= 0 for extent in gemmDescr.logicalMnk()):
      return None, None
    if d.add or any(index in d.innerLoopIndices and value not in list(d.assignLoopRanges[index])
                    for index, value in fixed.items()):
      return gemmDescr, None

    lr = dict()
    m, n, k = gemmDescr.mnk()
    lr.update(d.loopRanges)
    lr.update( self._defuse(m, d.leftTerm, Im) )
    lr.update( self._defuse(n, d.rightTerm, In) )
    lr.update({index: Range(value, value + 1) for index, value in fixed.items()})
    return gemmDescr, boundingBoxFromLoopRanges(d.result.indices, lr)

  def _initialize(self, cpp, boxes):
    """Zero what the statement assigns, but for the boxes its products do.

    Unrolled, a product with the values of one point has a box of its own:
    the patterns of the operands can differ from point to point, up to one
    where nothing is left of the product and that no GEMM writes.
    """
    result = self._descr.result
    if len(boxes) < 2:
      initializeWithZero(cpp, result, boxes[0] if boxes else None)
      return
    rest = set.intersection(*[set(result.memoryLayout.notWrittenAddresses(box)) for box in boxes])
    for region in splitByDistance(sorted(rest)) if rest else []:
      cpp.memset(f'{result.name} + {min(region)}', max(region) - min(region) + 1, result.datatype.ctype())

  def _generateSingle(self, cpp, routineCache, gemm_cfg, fixed, gemmDescr):
    d = self._descr

    hasOuterLoops = len(d.outerLoopIndices) > 0
    hasInnerLoops = len(d.innerLoopIndices) > 0
    (outerAname, outerBname, outerCname, outerPrefetchName), \
      (innerAname, innerBname, innerCname, innerPrefetchName) = self._names()

    if hasOuterLoops and self._target == 'gpu':
      raise RuntimeError("Loop over GEMM with the outer loop hasn't been implemented yet "
                         "for the GPU-like architectures")

    class LoGBody(object):
      def __call__(s):
        if hasInnerLoops:
          self._pointer(cpp, innerAname, outerAname, d.leftTerm, d.innerLoopIndices, fixed)
          self._pointer(cpp, innerBname, outerBname, d.rightTerm, d.innerLoopIndices, fixed)
          self._pointer(cpp, innerCname, outerCname, d.result, d.innerLoopIndices, fixed, const=False)
          if outerPrefetchName is not None:
            # not every GEMM generator reads it
            self._pointer(cpp, innerPrefetchName, outerPrefetchName, d.result, d.innerLoopIndices, fixed,
                          maybeUnused=True)
        generator = gemm.generator(self._arch, gemmDescr, gemm_cfg, self._target,
                                   self._attrs)
        return generator.generate(cpp, routineCache)

    class InnerLoopBody(object):
      def __call__(s):
        flops = 0
        if hasOuterLoops:
          self._pointer(cpp, outerAname, d.leftTerm.name, d.leftTerm, d.outerLoopIndices, fixed)
          self._pointer(cpp, outerBname, d.rightTerm.name, d.rightTerm, d.outerLoopIndices, fixed)
          self._pointer(cpp, outerCname, d.result.name, d.result, d.outerLoopIndices, fixed, const=False)
          if d.prefetchName is not None:
            # not every GEMM generator reads it, directly or through the
            # pointer of an inner loop
            self._pointer(cpp, outerPrefetchName, d.prefetchName, d.result, d.outerLoopIndices, fixed,
                          maybeUnused=True)

        if d.assignLoopRanges is not None:
          gemmDescr.setBeta(0.0)
          flops += forLoops(cpp, d.innerLoopIndices, d.assignLoopRanges, LoGBody(), pragmaSimd=False, fixed=fixed)
        if d.addLoopRanges is not None:
          gemmDescr.setBeta(1.0)
          for addLoopRanges in d.addLoopRanges:
            flops += forLoops(cpp, d.innerLoopIndices, addLoopRanges, LoGBody(), pragmaSimd=False, fixed=fixed)
        return flops

    return forLoops(cpp, d.outerLoopIndices, d.loopRanges, InnerLoopBody(), pragmaSimd=False, fixed=fixed)

  def generate(self, cpp, routineCache, gemm_cfg):
    d = self._descr

    unrollNeeded = set()
    if d.leftTerm.memoryLayout.isSparse():
      unrollNeeded |= set(d.leftTerm.indices)
    if d.rightTerm.memoryLayout.isSparse():
      unrollNeeded |= set(d.rightTerm.indices)
    if d.result.memoryLayout.isSparse():
      unrollNeeded |= set(d.result.indices)

    # NOTE: the unrolled indices are nested loops in the emitted code, so their
    #       order is part of the output. Filtering the loop ranges keeps that
    #       order; intersecting a key view with a set hands back a set, which
    #       enumerates in an order PYTHONHASHSEED varies between runs.
    toBeUnrolled = [index for index in d.loopRanges if index in unrollNeeded]

    values = [range(d.loopRanges[index].start, d.loopRanges[index].stop) for index in toBeUnrolled]
    unrolled = [dict(zip(toBeUnrolled, at)) for at in product(*values)]
    gemms = [self._describe(fixed) for fixed in unrolled]
    if not d.add:
      self._initialize(cpp, [box for _, box in gemms if box is not None])
    return sum(self._generateSingle(cpp, routineCache, gemm_cfg, fixed, gemmDescr)
               for fixed, (gemmDescr, _) in zip(unrolled, gemms) if gemmDescr is not None)
