import copy
from itertools import product

from ... import aspp, ir
from ...ast.indices import Range
from ..common import *
from .. import gemm
from ...memory import DenseMemoryLayout


def tensorOp(descr, generator=None, prefetch=None):
  """The statement a contraction description states."""
  return ir.LoopOverGEMM(descr.result, [descr.leftTerm, descr.rightTerm],
                         transA=descr.transA, transB=descr.transB,
                         alpha=descr.alpha, add=descr.add,
                         loopRanges=descr.loopRanges, generator=generator,
                         prefetch=prefetch, m=descr.m, n=descr.n, k=descr.k)


class Generic(object):
  """A contraction run as a loop over matrix products.

  The loops and the pointers are stated here; the product itself is a call,
  because which kernel takes it is the gemm configuration's decision and not
  this backend's.
  """

  def __init__(self, arch, descr, target, attrs=None):
    self._arch = arch
    self._descr = descr
    self._target = target
    # passed on to the gemm generator, which is where a call into an external
    # kernel is emitted and the batch flags have to be named or not
    self._attrs = attrs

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

  def _buffer(self, term, name=None):
    """The tensor's storage, or a pointer's name for it.

    A pointer names where a buffer starts; it is not storage of its own, so
    it is nobody's temporary however temporary what it points into is.
    """
    if name is None:
      return ir.Buffer.fromDescription(term)
    return ir.Buffer(name, term.datatype, term.memoryLayout, term.eqspp)

  def _pointers(self, builder, sources, names, loopIndices, indices):
    """The pointers that move along `loopIndices` and stay put on the rest.

    One for each operand, the result and what to prefetch, from what it is
    called around the loops to what it is called within them. An operand whose
    numbers the product writes into its code has nothing to point at: it has
    no loop index either, so the numbers are the same in every iteration.
    """
    d = self._descr
    pointers = []
    for term, source, name, role in zip((d.leftTerm, d.rightTerm, d.result, d.result),
                                        sources, names, 'ABCP'):
      if name is None or isImmediate(term):
        continue
      moving = term.indices & loopIndices
      axes = {position for position, index in enumerate(term.indices) if index in moving}
      # an axis the pointer stays put on contributes nothing, so what stands in
      # its coordinate is never read
      coords = [indices.get(index, 0) for index in term.indices]
      buffer = self._buffer(term) if source == term.name else self._buffer(term, source)
      # not every GEMM generator reads what to prefetch, directly or through
      # the pointer of an inner loop
      pointers.append(builder.add(ir.Pointer(buffer, coords, axes, name=name, const=role != 'C',
                                             maybeUnused=role == 'P')))
    return pointers

  def _nest(self, builder, loopIndices, ranges, fixed, indices):
    """The nest over the indices that are not pinned, or None where it is empty.

    A pinned index that misses the range this nest runs over means the nest
    never runs, and nothing at all is stated for it.
    """
    names = [str(index) for index in loopIndices]
    for name in names:
      if name in fixed and not (ranges[name].start <= fixed[name] < ranges[name].stop):
        return None
    free = [indices[name] for name in names if name not in fixed]
    if names and not free:
      # every index of this nest is pinned, so there is no nest and nothing to
      # separate from what surrounds it
      return builder
    return ir.loopNest(builder, free, ranges, simd=False)

  def lower(self, gemm_cfg):
    d = self._descr

    unrollNeeded = set()
    for term in (d.leftTerm, d.rightTerm, d.result):
      if term.memoryLayout.isSparse():
        unrollNeeded |= set(term.indices)

    # NOTE: the unrolled indices are nested loops in the emitted code, so their
    #       order is part of the output. Filtering the loop ranges keeps that
    #       order; intersecting a key view with a set hands back a set, which
    #       enumerates in an order PYTHONHASHSEED varies between runs.
    toBeUnrolled = [index for index in d.loopRanges if index in unrollNeeded]

    # One product per value of the indices that have to be pinned: a sparse
    # operand has an address for a known entry and none for an index, so the
    # indices that reach it are numbers before anything is stated.
    values = [range(d.loopRanges[index].start, d.loopRanges[index].stop) for index in toBeUnrolled]
    unrolled = [dict(zip(toBeUnrolled, at)) for at in product(*values)]
    gemms = [self._describe(fixed) for fixed in unrolled]

    region = ir.Region()
    builder = ir.Builder(region)
    if not d.add:
      # Unrolled, a product with the values of one point has a box of its own:
      # the patterns of the operands can differ from point to point, up to one
      # where nothing is left of the product and that no GEMM writes.
      ir.zero(builder, self._buffer(d.result), *[box for _, box in gemms if box is not None])
    for fixed, (gemmDescr, _) in zip(unrolled, gemms):
      if gemmDescr is None:
        continue
      # each has a scope of its own, since each names its own pointers
      inner = ir.Builder(builder.add(ir.Scope()).region) if fixed else builder
      self._single(inner, fixed, gemmDescr, gemm_cfg)
    return region

  def _single(self, builder, fixed, gemmDescr, gemm_cfg):
    d = self._descr
    if len(d.outerLoopIndices) > 0 and self._target == 'gpu':
      raise RuntimeError("Loop over GEMM with the outer loop hasn't been implemented yet "
                         "for the GPU-like architectures")

    # a pinned index is a number wherever it is read, which is what turns a
    # sparse operand's address into one
    indices = {name: ir.Index(name) for name in d.loopRanges}
    indices.update(fixed)

    outerNest = self._nest(builder, d.outerLoopIndices, d.loopRanges, fixed, indices)
    if outerNest is None:
      return
    whole = (d.leftTerm.name, d.rightTerm.name, d.result.name, d.prefetchName)
    outer, inner = self._names()
    around = []
    if len(d.outerLoopIndices) > 0:
      around = self._pointers(outerNest, whole, outer, d.outerLoopIndices, indices)

    boxes = [] if d.assignLoopRanges is None else [(d.assignLoopRanges, 0.0)]
    boxes += [(ranges, 1.0) for ranges in d.addLoopRanges or ()]
    for ranges, beta in boxes:
      nest = self._nest(outerNest, d.innerLoopIndices, ranges, fixed, indices)
      if nest is None:
        continue
      within = []
      if len(d.innerLoopIndices) > 0:
        within = self._pointers(nest, outer, inner, d.innerLoopIndices, indices)
      call = copy.copy(gemmDescr)
      call.setBeta(beta)
      generator = gemm.generator(self._arch, call, gemm_cfg, self._target, self._attrs)
      # the product reads the two operands and writes the result, whichever
      # kernel ends up performing it
      nest.add(ir.Call(generator.generate,
                       reads=[self._buffer(term) for term in (d.leftTerm, d.rightTerm, d.result)
                              if not isImmediate(term)],
                       writes=[self._buffer(d.result)],
                       operands=around + within))
