from ...ast.indices import BoundingBox, Range
from ...gemm_configuration import Sparsity
from ..common import TensorDescription
from ...memory import DenseMemoryLayout, MemoryLayoutView
from .generic import Generic
from .gemmgen import GemmGen


class Description(object):
  def __init__(self,
               result: TensorDescription,
               leftTerm: TensorDescription,
               rightTerm: TensorDescription,
               transA,
               transB,
               alpha,
               beta,
               arch,
               alignedStartA,
               alignedStartC,
               prefetchName = None):

    self.result = result
    self.leftTerm = leftTerm
    self.rightTerm = rightTerm
    self.transA = transA
    self.transB = transB
    self.alpha = alpha
    self.beta = beta
    self.prefetchName = prefetchName

    self.isACsc = self.leftTerm.memoryLayout.isSparse()
    self.isBCsc = self.rightTerm.memoryLayout.isSparse()

    if self.result.memoryLayout.isSparse():
      raise NotImplementedError(
        'yateto: sparse memory layouts are not supported for GEMM results (yet); '
        'tensor "{}" uses {}.'.format(self.result.name, type(self.result.memoryLayout).__name__))

    bbA = BoundingBox.fromSpp(self.leftTerm.eqspp)
    bbB = BoundingBox.fromSpp(self.rightTerm.eqspp)
    bbC = BoundingBox.fromSpp(self.result.eqspp)

    kA = 1 if not transA else 0
    kB = 0 if not transB else 1

    k = bbA[kA] & bbB[kB]
    m = bbA[1-kA]
    n = bbB[1-kB]

    assert m in bbC[0]
    assert n in bbC[1]

    self.alignedA = alignedStartA and not transA and self.leftTerm.memoryLayout.alignedStride()
    self.alignedC = alignedStartC and self.result.memoryLayout.alignedStride()

    # What the host's generators may take an aligned operand to be aligned
    # to: the run's own width, as ever, unless a device layout rule aligns
    # the layouts to columns narrower than the host's vectors. Then an operand
    # is aligned for them where it is aligned to the host's width as well,
    # and m is widened by that width only within what both operands store.
    rule = getattr(arch, 'layoutRule', None)
    width = arch if rule is None else arch.cpuAlignment()
    if rule is not None:
      self.alignedA = self.alignedA and self._hostAligned(self.leftTerm.memoryLayout, width)
      self.alignedC = self.alignedC and self._hostAligned(self.result.memoryLayout, width)

    #: The extents the operands really occupy, before any of them is widened
    #: to sit on a vector boundary. What a generator is asked about, since
    #: widening is a property of the arrangement and not of the operation.
    self._logicalMnk = (m, n, k)

    if self.alignedA and self.alignedC:
      widened = m.aligned(width)
      if rule is None or all(self._holds(layout, widened)
                             for layout in (self.leftTerm.memoryLayout, self.result.memoryLayout)):
        m = widened
      else:
        self.alignedA = self.alignedC = False
    else:
      mStartAligned = width.checkAlignment(m.start)
      self.alignedA = self.alignedA & mStartAligned
      self.alignedC = self.alignedC & mStartAligned

    self._mnk = (m, n, k)

    # Classify by the pattern the layout really stores. A layout that merely
    # *asked* for aligned strides is not a promise that its sparsity is
    # SIMD-block-complete, and tools such as PSpaMM need that distinction.
    # Constant where the values come along, keyed by the operand's entries.
    self.sparsityA = Sparsity.of(self.leftTerm.memoryLayout, *((k, m) if transA else (m, k)),
                                 constant=self._valuesKnown(self.leftTerm))
    self.sparsityB = Sparsity.of(self.rightTerm.memoryLayout, *((n, k) if transB else (k, n)),
                                 constant=self._valuesKnown(self.rightTerm))

  @staticmethod
  def _valuesKnown(term):
    return term.is_compute_constant and term.values is not None

  @staticmethod
  def _storage(layout):
    """The storage `layout` is a window into, and how far along the first axis
    the window starts in it."""
    shift = 0
    while isinstance(layout, MemoryLayoutView):
      if layout.index == 0:
        shift += layout.start
      layout = layout.base
    return layout.storage(), shift

  @classmethod
  def _hostAligned(cls, layout, width):
    """Whether an operand that its layout aligns is aligned to `width` too: a
    dense storage whose elements start on a multiple of it, whose columns are
    a multiple of it apart and which a window into it starts on one. A
    compressed one is not taken to be."""
    storage, shift = cls._storage(layout)
    if not isinstance(storage, DenseMemoryLayout) or len(storage.shape()) == 0:
      return False
    start = storage.alignmentArch()
    if start is None or start.startAlignment() % width.alignment != 0:
      return False
    if storage.stridei(0) != 1 or not width.checkAlignment(storage.bboxi(0).size()):
      return False
    if len(storage.shape()) > 1 and not width.checkAlignment(storage.stridei(1)):
      return False
    return width.checkAlignment(shift)

  @classmethod
  def _holds(cls, layout, rows):
    """Whether an operand's storage holds the rows `rows` of the window the
    operation reads: widening m past them would read and write another
    column's entries."""
    storage, shift = cls._storage(layout)
    return rows.stop + shift <= storage.bboxi(0).stop

  def mnk(self):
    return self._mnk

  def logicalMnk(self):
    return self._logicalMnk

  def setBeta(self, beta):
    self.beta = beta


def generator(arch, descr, gemm_cfg, target, attrs=None):
  if descr.leftTerm.immediate is not None or descr.rightTerm.immediate is not None:
    # a tool is handed addresses, and an immediate operand has none: its
    # numbers are written where they are read, which is this generator's
    return Generic(arch, descr)
  AOk = descr.isACsc or descr.leftTerm.memoryLayout.stridei(0) == 1
  BOk = descr.isBCsc or descr.rightTerm.memoryLayout.stridei(0) == 1
  strideOneC = descr.result.memoryLayout.stridei(0) == 1
  memLayoutOk = AOk and BOk and strideOneC
  if memLayoutOk:
    m, n, k = descr.mnk()
    gemmTool = gemm_cfg.getGemmTool(m.size(),
                                    n.size(),
                                    k.size(),
                                    descr.sparsityA,
                                    descr.sparsityB,
                                    descr.transA,
                                    descr.transB,
                                    descr.alpha,
                                    descr.beta,
                                    descr.alignedA,
                                    descr.alignedC,
                                    descr.leftTerm.datatype,
                                    descr.rightTerm.datatype,
                                    descr.result.datatype,
                                    target)
    if gemmTool:
      return GemmGen(arch, descr, gemmTool, attrs)
  return Generic(arch, descr)
