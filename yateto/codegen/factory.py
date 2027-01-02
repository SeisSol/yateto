import inspect
import string
import numpy as np
from ..ast.indices import BoundingBox, Indices, Range
from ..memory import DenseMemoryLayout, CSCMemoryLayout, PatternMemoryLayout, MemoryLayoutView
from .. import aspp
from .common import forLoops, INDEX_PREFIX, TensorDescription, IndexedTensorDescription, BatchedOperationsAux, KernelAttributes, isImmediate, reduceSpp
from . import copyscaleadd, log, fused_gemms, elementwise, reduction, gemm
from .gemm.generic import Generic as GenericGemm
from ..type import Datatype, AddressingMode, DerivedScalar, RUNTIME, Scalar, Tensor, elementAddressing
from ..guard import Bit, Guard
from .. import ir
from ..ops import Add, Mul

def _differences(mine, theirs, path=''):
  """(path, mine, theirs) for every field in which two descriptions differ."""
  if isinstance(mine, dict) and isinstance(theirs, dict):
    for key in sorted(set(mine) | set(theirs), key=str):
      sub = f'{path}.{key}' if path else str(key)
      yield from _differences(mine.get(key), theirs.get(key), sub)
  elif mine != theirs:
    yield path, mine, theirs

def _brief(value, limit=60):
  """A value as it reads in a message: whole where short, cut where not."""
  text = repr(value)
  return text if len(text) <= limit else text[:limit - 3] + '...'

class KernelFactory(object):
  def __init__(self, cpp, arch, target, attrs=None, dataCache=None):
    self._cpp = cpp
    self._arch = arch
    self._freeList = list()
    self._target = target
    #: Registry for constant arrays this kernel needs in memory. A generator
    #: that lays an operand out its own way announces the array here and
    #: reads it back through the pool, instead of emitting it beside the
    #: kernel where nothing could share or copy it.
    self._dataCache = dataCache
    #: The attributes of the kernel being generated. Every generator that
    #: emits a call into an external kernel needs them, because the flags
    #: member such a call would name only exists when the kernel declares it.
    self._attrs = attrs if attrs is not None else KernelAttributes()
    #: Immediate operands read from memory after all, by name, with the
    #: operations that could not take them. See `_fromMemory`.
    self.inMemory = dict()

  def create(self, term, result, arguments, *args):
    """The statement, handed to whichever of these writes its kind."""
    method = 'create_' + term.kind
    factory = getattr(self, method, self.generic_create)
    if not self.acceptsImmediate(method, term, arguments):
      arguments = [self._fromMemory(operand, term) for operand in arguments]
    if not term.isCopy():
      # What there is to compute is what the statement states. Its destination
      # may be read further than that (`IndexedTensorDescription.moved`), but
      # there it holds zeros.
      result = result.holding(term.eqspp)
    return factory(term, result, arguments, *args)

  def acceptsImmediate(self, method, term=None, arguments=()):
    """Whether `method`'s generator can read an operand with no storage.

    Two ways to be able to: spell the numbers out where the operand is read,
    or read a buffer of one's own that was filled from them. A generator
    doing neither forms an address for every operand, and an operand
    addressed as `immediate` has none -- so it gets the tensor from memory
    instead, see `_fromMemory`.

    No by default, because that is the answer for a generator that has not
    been taught either way.
    """
    return False

  def _fromMemory(self, operand, term):
    """The operand of a statement whose generator cannot take an immediate.

    The capability is the generator's, so the choice is made here, per
    occurrence: the tensor stated that its numbers may go into the code, and
    this generator reads through an address. So it reads the tensor from
    memory -- the same name, numbers and layout, which is the pool entry --
    in this one statement, and `inMemory` records it, so that the kernel
    declares the member, the pool holds the entry and `bindGlobals` binds it.
    """
    if not isImmediate(operand):
      return operand
    operation = 'copy' if term.isCopy() else term.kind
    self.inMemory.setdefault(operand.tensor.nameWithNamespace(), set()).add(operation)
    return operand.inMemory()

  def generic_create(self, term, *args):
    raise NotImplementedError(f'{type(self).__name__} writes no {term.kind}.')

  def choose(self, member):
    """Whether the kernel is to point at the chosen member of a family before
    anything else, so that the generators here read it like any operand.

    A kernel for the device has no such place: its elements choose each on its
    own, and the external kernels take the operands as they are for all of them.
    """
    family, number = member.chosenFrom
    if self._target == 'gpu':
      raise NotImplementedError(
        f'A kernel for the device would read a member of {family.name} that each element chooses '
        f'by {number.name}, which only an exporter can (TensorForge).')
    if not family.tensor.isPassedAsArgument():
      self.inMemory.setdefault(family.tensor.nameWithNamespace(), set()).add('choice of a member')
    return True

  def temporary(self, bufname, size, datatype, iniZero=False, memory=list()):
    """`size` is an element count of `datatype` (bytes when datatype is None)."""
    assert(iniZero == False or len(memory) == 0)

    if datatype is None:
      datatype = Datatype.I8

    if self._target == 'cpu':
      # NOTE: onHeap() works on bytes, whereas size is an element count
      if self._arch.onHeap(size * datatype.size()):
        # (the aligned operator new is available everywhere, including Windows; it is paired with
        # the aligned operator delete in freeTmp)
        ctype = datatype.ctype()
        self._cpp(f'{ctype}* {bufname} = static_cast<{ctype}*>(::operator new({size}*sizeof({ctype}), std::align_val_t({self._arch.cacheline})));')
        if iniZero:
          self._cpp.memset(bufname, size, datatype.ctype())
        if memory:
          for i, data in enumerate(memory):
            self._cpp(f'{bufname}[{i}] = {data};')
        self._freeList.append(bufname)
      else:
        ini = ''
        if iniZero:
          ini = ' = {}'
        elif memory:
          ini = ' = {{{}}}'.format(', '.join(memory))
        self._cpp(f'alignas({self._arch.cacheline}) {datatype.ctype()} {bufname}[{size}] {ini};')
    else:
      declaration = f'{datatype.ctype()}* {bufname}'
      total_size = f'{BatchedOperationsAux.NUM_ELEMENTS_NAME} * {size}'
      self._cpp(f'{declaration} = linearAllocator.allocate({total_size});')

  def allocateTemporary(self):
    return True

  def optimizes(self):
    """Whether the kernel this builds is meant to be fast.

    The reference implementation of a unit test is not: it is there to be
    obviously right, and a pass that rearranged it would be one more thing
    for the comparison to be wrong about.
    """
    return False

  def chain(self, region, gemm_cfg):
    """Put the statements a backend takes together into one statement.

    Only where there is such a backend, which is a question about what the
    kernel is generated for and which tools it may use.
    """
    return region

  def flopReport(self):
    """The arithmetic this factory issued that it has not already counted.

    Empty from a factory whose operations return their own count, which is
    every one that works in the type the operation is written in. One that
    emulates -- carrying a multiply out in a narrower precision, several
    products to a product -- returns what it issued and in what kind, since
    the count it would otherwise give would be in a currency of its own
    without saying so.

    Asked once the kernel is generated, for the same reason an offering is.
    """
    return {}

  def layoutOfferings(self):
    """How this factory wants the constants it reads to be arranged.

    Empty from a factory that takes them as they come. One that generates
    the reads itself may know better than the tensor does -- an order that
    lets the loads be vectorised, say -- and says so here, by tensor name.

    An offering is data, with one key per kind of request:

    - ``order``: the axes, fastest first;
    - ``data``: the numbers themselves, arranged as the reads want them, with
      ``parts`` -- the scalars one element is stored as -- and ``planar`` --
      whether those parts lie apart rather than side by side -- saying how.

    Data rather than a layout, because the one offering need not be in this
    process, and because what it asks for has to be checked against what the
    tensor is before it is granted. It is granted whole or refused by name
    (`OptimizedKernelGenerator._grantOffering`): an arrangement granted in
    part is one nobody asked for.

    Asked once the kernel is generated, because that is when the answer
    exists. What comes back holds for this kernel alone: another kernel
    reading the same matrix may read it another way, and the pool then holds
    it both ways.

    A further kind gets a key of its own, never a new meaning of one of
    these, so that a side that does not know it refuses it. The ones in view
    -- elements held in blocks of several, values scaled by powers of two, a
    narrower storage type -- are about buffers the caller fills rather than
    constants yateto fills, which changes who has to agree. Such a kind may
    only be offered for a tensor whose caller has said it takes it, as an
    attribute of the tensor (one that permits, see `TensorAttributes`), and a
    factory must not generate reads of it otherwise: a caller that never says
    so keeps the format the tensor gives itself. And the caller fills one
    buffer for every kernel that names it, so unlike the pool it cannot hold
    two arrangements: the offerings of all those kernels have to agree.
    """
    return {}

  def post_generate(self, routine_cache):
    pass

  def freeTmp(self):
    if self._target == 'cpu':
      for free in self._freeList:
        self._cpp(f'::operator delete({free}, std::align_val_t({self._arch.cacheline}));')
    elif self._target == 'gpu':
      self._cpp('linearAllocator.free();')
    else:
      raise RuntimeError('unknown compute target')

    self._freeList = []

  def reset_stream(self):
    if self._target == 'cpu':
      pass
    elif self._target == 'gpu':
      self._cpp(f'{BatchedOperationsAux.STREAM_PTR_NAME} = {BatchedOperationsAux.FORBIDDEN_STREAM_PTR};')
    else:
      raise RuntimeError('unknown compute target')

  def reset_flags(self):
    if self._target == 'cpu':
      pass
    elif self._target == 'gpu':
      # Nothing to reset where the kernel has no flags member.
      if self._attrs.flags:
        self._cpp(f'{BatchedOperationsAux.FLAGS_NAME} = nullptr;')
    else:
      raise RuntimeError('unknown compute target')

  def _indices(self, var):
    shape = var.memoryLayout.shape()
    return Indices(string.ascii_lowercase[:len(shape)], shape)

  def _conditional(self, condition, statement):
    """One statement of the kernel, as a region, guarded where it is guarded.

    `statement` is the statement itself, stated over tensors, and stays that
    way until the region is lowered -- whichever backend has claimed it and
    whatever that backend makes of it.
    """
    guard = Guard.coerce(condition)
    if guard.isNever():
      return ir.Region()
    region = statement if isinstance(statement, ir.Region) \
             else ir.Region([statement])
    if guard.isAlways():
      return region
    self._checkGuardIsReadable(guard)
    return ir.Region([ir.If(guard, region)])

  def _checkGuardIsReadable(self, guard):
    """A guard emitted here is read on the host, so it has to live there.

    On a device target a tensor argument is a pointer per batch element, which
    the host cannot dereference -- and reading it as a plain pointer would
    silently be true. A scalar is passed by value and is fine; a per-element
    decision belongs in the kernel and goes through the external generator,
    which receives the guard as data.
    """
    if self._target != 'gpu':
      return
    for var in guard.variables():
      if not var.isPassedByValue():
        raise NotImplementedError(
          f'"{var}" guards a statement on a device target, but it is passed by '
          f'pointer and cannot be read on the host. Use a Scalar for a decision '
          f'that is uniform over the batch, or an external generator for one '
          f'that is not.')

class OptimizedKernelFactory(KernelFactory):
  def __init__(self, cpp, arch, target, attrs=None, dataCache=None):
    super().__init__(cpp, arch, target, attrs, dataCache)

  def optimizes(self):
    # on a device a statement is a kernel launch, and putting two of them
    # together is the external generator's business
    return self._target == 'cpu'

  def chain(self, region, gemm_cfg):
    return fused_gemms.fuseChains(region, self._arch, gemm_cfg, self._target,
                                  self._attrs)

  def acceptsImmediate(self, method, term=None, arguments=()):
    """The element-wise generator, and the host GEMM where it can.

    The element-wise one already unrolls: a sparse operand has no address
    expression either, so the entries are written out one statement at a
    time and each of them can name a number instead of a load.

    A GEMM on the host goes to the generic generator, which writes one loop
    per column of the result with that column's numbers in it -- provided the
    immediate operand is the same matrix in every iteration of the loops
    around the GEMM, which is to say it has none of their indices, and that
    what it meets is dense. Everything else here reads its operands through
    an address, or hands them to a routine that does.
    """
    if method == 'create_Elementwise':
      # on a device, it is a GEMM, see create_Elementwise
      return self._target == 'cpu'
    if method == 'create_LoopOverGEMM' and self._target == 'cpu' and term is not None:
      return self._gemmTakesImmediates(term, arguments)
    return False

  @staticmethod
  def _gemmTakesImmediates(term, arguments):
    loopIndices = set(term.loopIndices)
    inTheCode = [isImmediate(operand) for operand in arguments]
    for operand, immediate in zip(arguments, inTheCode):
      if immediate and loopIndices & set(operand.indices):
        return False
      if not immediate and any(inTheCode) and operand.memoryLayout.isSparse():
        return False
    return True

  def create_LoopOverGEMM(self, term, result, arguments, condition, add, scalar, prefetchName, routineCache, gemm_cfg):
    assert len(arguments) == 2
    description = log.Description(
      alpha = scalar,
      add = add,
      result = result,
      leftTerm = arguments[0],
      rightTerm = arguments[1],
      loopIndices = term.loopIndices,
      transA = term.transA,
      transB = term.transB,
      prefetchName = prefetchName,
      pointwise = term.pointwise,
      m = term.groups[0],
      n = term.groups[1],
      k = term.groups[2]
    )
    generator = log.generator(self._arch, description, self._target, self._attrs)
    return self._conditional(condition,
                             log.tensorOp(description, generator, term.prefetch))

  def create_Elementwise(self, term, result, arguments, condition, add, scalar, prefetchName, routineCache, gemm_cfg):
    if self._target == 'gpu':
      return self._productAsGemm(term, result, arguments, condition, add, scalar, gemm_cfg)
    return self._elementwise(term, result, arguments, condition, add, scalar)

  def _productAsGemm(self, statement, res, arguments, condition, add, scalar, gemm_cfg):
    """A product on a device, as a GEMM whose contraction has length one.

    The device generators here know GEMMs and copy-scale-add, and nothing
    element-wise. A product whose operands share no index is a GEMM, though:
    C(M x N) = A(M x 1) B(1 x N), with M the indices of one operand and N
    those of the other -- an outer product, or, where one operand has no
    index, a scaling by a tensor of rank zero. An index of extent one is none
    to either side; it is fixed at zero.

    A vector is a column where it is contiguous and a row otherwise, whose
    columns are as far apart as its entries: a row of a matrix, say. A scaled
    vector is written as a column or as a row accordingly, and the vector it
    is scaled from is read as either, transposed where it has to be.

    Whatever else is element-wise has no GEMM to become and is refused.
    """
    def refuse(why):
      raise NotImplementedError(
        f'{statement.rhs()} cannot be generated for the device without an element-wise '
        f'generator: {why}.')

    if statement.optype != Mul() or len(arguments) != 2 \
        or any(t is not None for t in statement.termTemplate):
      refuse('only a product of two tensors is a GEMM')

    left, right = arguments
    unit = {idx for term in (res, left, right) for idx in term.indices
            if term.indices.indexSize(idx) == 1}
    fixed = {idx: 0 for idx in unit}
    free = lambda term: [idx for idx in term.indices if idx not in unit]
    I, J, C = free(left), free(right), free(res)

    if set(I) & set(J):
      refuse('its operands share an index')
    # the rows are the operand that leads the result
    if not I or (J and C[0] == J[0]):
      left, right, I, J = right, left, J, I
    if C != I + J:
      refuse(f'the result is indexed {res.indices}, which is not the indices of '
             f'{left.name} followed by those of {right.name}')
    for term, fused in ((res, (I, J)), (left, (I,)), (right, (J,))):
      for K in fused:
        if K and not term.memoryLayout.mayFuse(term.indices.positions(K)):
          refuse(f'{term.name} does not store {"".join(K)} as one dimension')
      if not self._unitAtOrigin(term, unit):
        refuse(f'{term.name} is not at the start of its storage where the indices of extent one are')

    def vector(term, K):
      layout = term.memoryLayout.vec(term.indices, K, fixed)
      target = term.indices.extract(''.join(K))
      spp = reduceSpp(term.eqspp, term.indices, target, fixed).reshape(layout.shape())
      return layout, spp

    def describe(term, layout, spp):
      return TensorDescription(term.name, layout, spp, term.is_compute_constant,
                               term.is_temporary, datatype=term.datatype,
                               addressing=term.addressing)

    def one(term):
      return describe(term, DenseMemoryLayout((1, 1)), aspp.dense((1, 1)))

    def column(term, K):
      layout, spp = vector(term, K)
      if layout.stridei(0) != 1:
        return None
      return describe(term, layout.withDummyDimension(), spp.reshape(tuple(layout.shape()) + (1,)))

    def row(term, K):
      layout, spp = vector(term, K)
      pattern = np.zeros((layout.stridei(0),) + tuple(layout.shape()), dtype=bool)
      pattern[0] = spp.as_ndarray()
      return describe(term, self._asRow(layout), aspp.general(pattern))

    transA = False
    if I and J:
      A = column(left, I)
      if A is None:
        A, transA = row(left, I), True
      B = row(right, J)
      memoryLayout = res.memoryLayout if len(res.indices) == 2 \
                     else res.memoryLayout.unfold(res.indices, I, J, fixed)
      target = res.indices.extract(''.join(C))
      spp = reduceSpp(res.eqspp, res.indices, target, fixed).reshape(memoryLayout.shape())
      result = describe(res, memoryLayout, spp)
    elif I:
      # a vector scaled by a scalar: C(M x 1) = X(M x 1) s, or C(1 x M) = s X(1 x M)
      result = column(res, I)
      if result is not None:
        A = column(left, I)
        if A is None:
          A, transA = row(left, I), True
        B = one(right)
      else:
        A, B, result = one(right), row(left, I), row(res, I)
    else:
      A, B, result = one(left), one(right), one(res)

    gemmDescr = gemm.Description(
      leftTerm = A,
      rightTerm = B,
      result = result,
      transA = transA,
      transB = False,
      alpha = scalar,
      beta = 1.0 if add else 0.0,
      arch = self._arch,
      alignedStartA = False,
      alignedStartC = False,
    )

    if not add and not res.is_temporary \
        and res.memoryLayout.notWrittenAddresses(BoundingBox.fromSpp(res.eqspp)):
      # A temporary is read where the product is nonzero and nowhere else; an
      # argument is read by the caller, who expects the zeros, and the device
      # has nothing here to write them with.
      refuse(f'the GEMM would leave the zeros of {res.name} unwritten')

    generator = gemm.generator(self._arch, gemmDescr, gemm_cfg, self._target, self._attrs)
    if isinstance(generator, GenericGemm):
      refuse('no device GEMM generator takes its operands')
    return self._conditional(condition, ir.TensorOp(
      res, arguments, alpha=scalar, add=add, generator=generator))

  @classmethod
  def _asRow(cls, layout):
    """A vector as a matrix of one row, its columns as far apart as its entries.

    Its first dimension stands for those entries' distance, so that a
    generator that takes the extent of a matrix's first dimension as the
    distance of its columns reads it right. A view stays a view, of such a
    row.
    """
    if isinstance(layout, MemoryLayoutView):
      return MemoryLayoutView(cls._asRow(layout.base), 1, layout.start, layout.end)
    stride = layout.stridei(0)
    return DenseMemoryLayout((stride,) + tuple(layout.shape()),
                             BoundingBox([Range(0, stride), layout.bbox()[0]]),
                             (1, stride), alignmentArch=layout.alignmentArch())

  @staticmethod
  def _unitAtOrigin(term, unit):
    """Whether fixing `unit` at zero leaves `term` where its storage starts.

    A layout folded to a matrix drops the indices it fixes, and with them any
    offset they would contribute -- which is none where each of them is at
    the start of its storage.
    """
    positions = set(term.indices.positions([idx for idx in term.indices if idx in unit]))
    layout = term.memoryLayout
    while isinstance(layout, MemoryLayoutView):
      if layout.index in positions and layout.start != 0:
        return False
      layout = layout.base
    return all(layout.bbox()[p].start == 0 for p in positions)

  def _elementwise(self, term, result, arguments, condition, add, scalar):
    description = elementwise.Description(
      alpha = scalar,
      add = add,
      result = result,
      terms = list(arguments),
      optype = term.optype,
      termTemplate = term.termTemplate,
      nodeTermIndices = term.nodeTermIndices
    )
    generator = elementwise.generator(self._arch, description, self._target)
    return self._conditional(condition, elementwise.tensorOp(description, generator))

  def create_Reduction(self, term, result, arguments, condition, add, scalar, prefetchName, routineCache, gemm_cfg):
    description = reduction.Description(
      alpha = scalar,
      add = add,
      result = result,
      term = arguments[0],
      optype = term.optype,
    )
    generator = reduction.generator(self._arch, description, self._target)
    return self._conditional(condition, reduction.tensorOp(description, generator))

  def create_Permute(self, term, result, arguments, condition, add, scalar, prefetchName, routineCache, gemm_cfg):
    return self._csa(result, arguments[0], condition, add, scalar, gemm_cfg)

  def create_Broadcast(self, term, result, arguments, condition, add, scalar, prefetchName, routineCache, gemm_cfg):
    return self._csa(result, arguments[0], condition, add, scalar, gemm_cfg)

  def create_Copy(self, term, result, arguments, condition, add, scalar, prefetchName, routineCache, gemm_cfg):
    return self._csa(result, arguments[0], condition, add, scalar, gemm_cfg)

  def _csa(self, result, term, condition, add, scalar, gemm_cfg):
    description = copyscaleadd.Description(
      alpha = scalar,
      beta = 1.0 if add else 0.0,
      result = result,
      term = term
    )
    generator = copyscaleadd.generator(self._arch, description, gemm_cfg, self._target,
                                       self._attrs)
    return self._conditional(condition, copyscaleadd.tensorOp(description, generator))

class UnitTestFactory(KernelFactory):
  def __init__(self, cpp, arch, nameFun, testFramework, scalarNameFun=lambda scalar: scalar.name()):
    super().__init__(cpp, arch, target='cpu')
    self._name = nameFun
    self._scalarName = scalarNameFun
    self._rand = 0
    self._testFramework = testFramework

  def acceptsImmediate(self, method, term=None, arguments=()):
    """Always: the reference implementation reads buffers of its own.

    The test fills one for every tensor, from the same values, so it can
    compute the reference for an operand the kernel writes into its code --
    and comparing the two is what the test is for.
    """
    return True

  def _formatTerm(self, var, indices):
    address = var.memoryLayout.addressString(indices)
    return f'{self._name(var)}[{address}]'

  def _factor(self, scalar):
    """The factor as the test spells it, or None where there is none.

    `is None` and 1, not truthiness: a factor of zero is a factor, and the one
    the kernel applies -- dropping it made the reference compute B for 0 * B.
    """
    if isinstance(scalar, Tensor):
      # one the kernel computes of others has one name everywhere
      return scalar.name() if isinstance(scalar, DerivedScalar) else self._scalarName(scalar)
    return None if scalar is None or scalar == 1.0 else str(scalar)

  def _statement(self, result, terms, add, scalar, write):
    """The statement, and the reference implementation that writes it.

    The loops are this backend's own: they are there to be obviously right,
    not to be reasoned about. What the statement is, though, is stated like
    everywhere else, because what the test hands the kernel is read off it.
    """
    class Reference:
      @staticmethod
      def generate(cpp, routineCache):
        return write()

    return ir.TensorOp(result, terms, alpha=scalar, add=add, generator=Reference)

  def create_Einsum(self, term, result, arguments, condition, add, scalar, prefetchName, routineCache, gemm_cfg):
    g = term.indices
    for operand in arguments:
      g = g.merged(operand.indices - g)

    ranges = {idx: Range(0, g.indexSize(idx)) for idx in g}

    resultTerm = self._formatTerm(result, term.indices)
    terms = [self._formatTerm(operand, operand.indices) for operand in arguments]

    factor = self._factor(scalar)
    if factor is not None:
      terms.insert(0, factor)

    class EinsumBody(object):
      def __call__(s):
        self._cpp(f"{resultTerm} += {' * '.join(terms)};")
        return len(terms)

    def write():
      # the zeroing belongs to this statement, so it is written where the
      # statement is and not where the statement was built
      if not add:
        cleared = ir.Region()
        ir.zero(ir.Builder(cleared),
                ir.Buffer(self._name(result), result.datatype, result.memoryLayout))
        ir.CppEmitter(self._cpp).emit(cleared)
      return forLoops(self._cpp, g, ranges, EinsumBody(), pragmaSimd=False)

    return self._conditional(condition, self._statement(result, arguments, add, scalar, write))

  def create_Permute(self, term, result, arguments, condition, add, scalar, prefetchName, routineCache, gemm_cfg):
    assert term.indices <= arguments[0].indices and arguments[0].indices <= term.indices
    return self.create_Copy(term, result, arguments, condition, add, scalar, prefetchName, routineCache, gemm_cfg)

  def create_Broadcast(self, term, result, arguments, condition, add, scalar, prefetchName, routineCache, gemm_cfg):
    assert arguments[0].indices <= term.indices
    return self.create_Copy(term, result, arguments, condition, add, scalar, prefetchName, routineCache, gemm_cfg)

  def create_Copy(self, term, result, arguments, condition, add, scalar, prefetchName, routineCache, gemm_cfg):
    resultTerm = self._formatTerm(result, term.indices)
    termTerm = self._formatTerm(arguments[0], arguments[0].indices)
    return self._conditional(condition, self._statement(
      result, arguments, add, scalar,
      lambda: self._simpleBody(resultTerm, termTerm, add, scalar, term.indices)))

  def create_Elementwise(self, term, result, arguments, condition, add, scalar, prefetchName, routineCache, gemm_cfg):
    # the loops below run over term.indices, so the address strings have to be
    # built from those very indices
    resultTerm = self._formatTerm(result, term.indices)

    argTerms = [self._formatTerm(operand, operand.indices) for operand in arguments]
    termTerm = term.optype.callstrAs(term.datatype, *term.fillTerms(argTerms))

    return self._conditional(condition, self._statement(
      result, arguments, add, scalar,
      lambda: self._simpleBody(resultTerm, termTerm, add, scalar, term.indices)))

  def create_Reduction(self, term, result, arguments, condition, add, scalar, prefetchName, routineCache, gemm_cfg):
    resultTerm = self._formatTerm(result, term.indices)
    termTerm = self._formatTerm(arguments[0], arguments[0].indices)
    datatype = term.datatype

    # the reference implementation folds the reduced index explicitly
    def body():
      sumIndex = term.sumIndex
      size = arguments[0].indices.indexSize(sumIndex)
      accumulator = '_acc'
      init = f'{datatype.ctype()} {accumulator} = {term.optype.neutralLiteral(datatype)};'
      inner = f'{accumulator} = {term.optype.callstr(accumulator, termTerm)};'
      return self._simpleBody(resultTerm, accumulator, add, scalar, term.indices,
                              reduceIdx=(sumIndex, size, init, inner))

    return self._conditional(condition, self._statement(result, arguments, add, scalar, body))

  def _simpleBody(self, resultTerm, termTerm, add, scalar, indices, reduceIdx = None):
    ranges = {idx: Range(0, indices.indexSize(idx)) for idx in indices}

    factor = self._factor(scalar)
    if factor is not None:
      # parenthesised: `*` binds tighter than the operators an operation may
      # spell itself with, so the factor would otherwise land on one operand
      termTerm = f'{factor} * ({termTerm})'

    assign = '+=' if add else '='

    class AssignBody(object):
      def __call__(s):
        if reduceIdx is not None:
          # own scope for the accumulator, as several rank-0 reductions may
          # share one enclosing scope
          sumIndex, size, init, inner = reduceIdx
          with self._cpp.AnonymousScope():
            self._cpp(init)
            with self._cpp.For(f'int {INDEX_PREFIX}{sumIndex} = 0; {INDEX_PREFIX}{sumIndex} < {size}; ++{INDEX_PREFIX}{sumIndex}'):
              self._cpp(inner)
            self._cpp(f'{resultTerm} {assign} {termTerm};')
        else:
          self._cpp(f'{resultTerm} {assign} {termTerm};')
        return 1 if add else 0

    return forLoops(self._cpp, indices, ranges, AssignBody(), pragmaSimd=False)

  def compare(self, ref, target, epsMult = 100.0):
    g = self._indices(ref)
    refTerm = self._formatTerm(ref, g)
    targetTerm = self._formatTerm(target, g)

    class CompareBody(object):
      def __call__(s):
        self._cpp( f'double ref = {refTerm};' )
        self._cpp( f'double diff = ref - {targetTerm};' )
        self._cpp( 'error += diff * diff;' )
        self._cpp( 'refNorm += ref * ref;' )
        return 0

    targetBBox = target.memoryLayout.bbox()
    ranges = {idx: Range(targetBBox[i].start, min(targetBBox[i].stop, g.indexSize(idx))) for i,idx in enumerate(g)}
    with self._cpp.AnonymousScope():
      self._cpp('double error = 0.0;')
      self._cpp('double refNorm = 0.0;')
      forLoops(self._cpp, g, ranges, CompareBody(), pragmaSimd=False)
      # an all-zero reference (bool results, comparison kernels) would make the
      # relative error 0/0 == NaN, and NaN compares false against any epsilon
      self._cpp('if (refNorm == 0.0) { refNorm = 1.0; }')
      self._cpp(self._testFramework.assertLessThan('sqrt(error/refNorm)', epsMult*self._arch.epsilon))

  def tensor(self, node, resultName, maxValue = 512, scale = 1 / 512,
             caseVar = None, caseBit = None, members = None):
    ml = node.memoryLayout()
    stored = ml.requiredReals()

    datatype = node.getDatatype(self._arch)
    span = self._valueSpan(datatype, maxValue)
    # What a tensor claims behind its data (`padded`) has to be there, as the
    # kernel may write over it.
    size = node.attributes().room(stored, datatype)

    if members is not None:
      # A number that chooses one of so many members: no other value means
      # anything. The next one chooses the next member.
      self.temporary(resultName, size, datatype, memory=[datatype.literal(self._rand % members)])
      self._rand += 1
      return

    if caseVar is not None:
      # A condition the kernel is guarded by. Its value is what distinguishes
      # one run of the test from the next, so it comes from the case index
      # rather than from the filling pattern -- which would pick one
      # assignment and never leave it. (A number has several conditions, by its
      # bits.)
      value = f'(({caseVar} >> {caseBit}) & 1) != 0'
      if isinstance(caseBit, dict):
        value = ' | '.join(f'(static_cast<{datatype.ctype()}>(({caseVar} >> {bit}) & 1) << {position})'
                           for position, bit in sorted(caseBit.items()))
      self.temporary(resultName, size, datatype)
      with self._cpp.For(f'int i = 0; i < {size}; ++i'):
        self._cpp(f'{resultName}[i] = {value};')
      self._rand += 1
      return

    values = node.values()
    spp = node.spp()
    isDense = spp.count_nonzero() == stored
    if values is not None:
      # The numbers a tensor carries are the same in every kernel that reads
      # it, so a generator is free to take them from the description instead
      # of the buffer -- as literals, or as an argument passed by value. Such
      # a kernel never looks at what the test put there, and testing it
      # against a pattern would compare two different operators: the reference
      # computes with the pattern, the kernel with the numbers. Filling the
      # buffer with those same numbers is the only way the two agree, and it
      # is what production passes anyway.
      memory = [datatype.literal(value) for value in ml.pack(values)]
      self.temporary(resultName, size, datatype, memory=memory)
    elif isDense:
      self.temporary(resultName, size, datatype)
      with self._cpp.For(f'int i = 0; i < {size}; ++i'):
        self._cpp(f'{resultName}[i] = {self._valueExpression(datatype, "i", span, scale)};')
    else:
      memory = [datatype.literal(0)]*size
      nz = spp.nonzero()
      for entry in zip(*nz):
        addr = ml.address(entry)
        memory[addr] = datatype.literal(self._value(datatype, addr, span, scale))
      self.temporary(resultName, size, datatype, memory=memory)
    self._rand += 1

  def _valueSpan(self, datatype, maxValue):
    """How many distinct values the filling pattern may cycle through.

    A narrow integer cannot hold `maxValue`, and the pattern would wrap into
    the negatives (or trap, depending on the conversion).
    """
    if datatype.isBool():
      return 2
    _, hi = datatype.limits()
    return maxValue if hi is None else min(maxValue, int(hi))

  #: The step from one entry to the next in the filling pattern, which goes
  #: through all values before it repeats one: it is coprime to the number of
  #: them. A step of one would fill a tensor with a ramp, a sum of a few smooth
  #: vectors along every axis, which an operator may well map to exactly zero --
  #: four derivatives of a polynomial whose Bernstein coefficients are a ramp
  #: do. What the kernel and the reference then leave is their rounding, and the
  #: relative error of the one against the other is of order one.
  VALUE_STEP = 197

  def _value(self, datatype, offset, span, scale):
    """The value the entry at `offset` is filled with, as a Python value."""
    if datatype.isBool():
      # alternate, so that both branches of a guard get exercised; a pattern
      # that is never zero would be all-true
      return ((offset + self._rand) % 2) == 0
    value = float((offset + self._rand) % span * self.VALUE_STEP % span) + 1.0
    if datatype.isFloat():
      # Keep the magnitude at or below one. A chain of contractions multiplies
      # the operand magnitude once per factor, while the reference is compared
      # against a fixed relative epsilon -- with values of order `span` the
      # single-precision runs of the longer examples sit close to that bound.
      return value * scale
    return value

  def _valueExpression(self, datatype, offsetVar, span, scale):
    """The same value as `_value`, as C++ over a loop variable."""
    ctype = datatype.ctype()
    if datatype.isBool():
      return f'(({offsetVar} + {self._rand}) % 2) == 0'
    value = (f'static_cast<{ctype}>(({offsetVar} + {self._rand}) % {span} '
             f'* {self.VALUE_STEP} % {span} + 1)')
    if datatype.isFloat():
      return f'{value} * static_cast<{ctype}>({scale})'
    return value

class ExportGenerator:
  """A code generator outside yateto, which gets each kernel as data.

  `INTERFACE_VERSION` counts what an exporter has to understand. Some things
  travel outside it, because an exporter that ignores them gets nothing
  wrong:

  - what an exporter answers -- `layout_offerings`, `flop_report` -- which it
    may leave unanswered, and yateto then does without (see
    `ExportFactory.layoutOfferings`);
  - a tensor's `attrs`: what the caller states about its data
    (`TensorAttributes`), present only where it states something. Every
    attribute in there permits an optimization and asks for none -- `temporal:
    'invariant'` permits computing what depends on such data alone once,
    ahead of the time loop, and `padded: 32` permits writing over what lies
    behind the data in whole blocks of 32 bytes -- so an exporter that does not
    read one builds the
    kernel it built before, which is correct. Being among `attrs` is what
    lists a key as safe to ignore: a reader skips the ones it does not know.
  - what an exporter declares about itself -- `DEVICE_LAYOUTS`, and with it
    the device layout rule it states (`device_layout_rule`) -- which an
    exporter that predates them does not declare, and yateto then treats it
    as it treated every exporter before. A rule is only followed by a build
    that opts into it, and its layouts reach the exporter in the fields every
    layout does; a stride the rule makes differ from the stored size of an
    element is stated in `binding`.
  - a reduction's `extents` -- how far the indices of its operand go, in the
    order of the operand's `indices`. An operand's shape and box are the ones
    of its storage, which may leave out entries that are zero in every
    element. A sum misses nothing there, but a minimum, a maximum or a
    product does: with `extents` an exporter knows that there are such
    entries. One that reads no `extents` folds what is stored, as every
    exporter did before.

  An attribute that changes what the stored numbers *mean* -- a scale, a
  storage precision, an inner layout -- cannot travel that way, since an
  exporter ignoring it computes with the wrong numbers. It gets a field of its
  own and raises `INTERFACE_VERSION`, as every such field has: an exporter
  that does not speak the new version is refused before it sees a kernel, and
  one that speaks it but cannot honor the field for some tensor refuses that
  tensor by name rather than builds around it.
  """

  #: What this yateto sends, raised whenever a field is added that an
  #: exporter ignoring it would get *wrong* rather than merely miss.
  #:
  #: 8: a tensor states its `binding`: where an element's data is, in numbers
  #:    the formula leaves at its default. `null` for a tensor whose formula
  #:    names no element (`'&'`, `''`, `null`); otherwise `stride` (null: the
  #:    stored size of one element, a number, or `'runtime'`), `offset` (a
  #:    number, added to the run-time `extraOffset`), `slots` and `slot` (a
  #:    number, or `'runtime'` for the slot). `'runtime'` is a kernel
  #:    argument, which the kernel struct has a member for (`stride_<name>`,
  #:    `slot_<name>`). Two formulas are new, `'i*N+o&'` (indexed) and
  #:    `'i*K+k&+o&'` (indexed pointer), over one index list per launch,
  #:    `elementIndices`, as long as the launch has elements. An exporter
  #:    ignoring the field reads a strided operand with a stride of its own
  #:    at the element size -- another element's data -- and has no reading
  #:    at all for an indexed one.
  #:
  #: 7: a tensor states its `residence`: `memory`, `argument` or `code`.
  #:    `code` means its data is nowhere at run time -- the exporter writes
  #:    the `values` the description carries into the kernel, nothing is
  #:    passed for the operand and no pool entry is bound for it. Its
  #:    `addressing` is `null`, so an exporter ignoring the field falls off
  #:    the end of its formula table, or addresses a parameter that no
  #:    kernel declares. And `alignment` is the storage's in every
  #:    occurrence, as version 2 states it: a slice along the leading axis
  #:    used to state its own, and two occurrences of one name disagreed.
  #:
  #: 6: a scale factor is stated once, as `linear.alpha`, for every kind of
  #:    operation. A multilinear one also listed it among its operands, so an
  #:    exporter honouring both -- which is the only way to be right about an
  #:    element-wise operation, where the factor is never an operand -- applied
  #:    it twice. An operation whose guard can never hold is no longer sent at
  #:    all, rather than sent with a null condition that reads like no guard.
  #:
  #: 5: an occurrence may state `offset_from`, a shift along an axis that is
  #:    only known once the kernel runs. An exporter that ignores it reads
  #:    the same slice every time.
  #:
  #: 4: `add` is a mask over the destination's axes rather than a bool. An
  #:    exporter reading it as one gets the common case right by accident and
  #:    a rank-0 destination wrong: the empty mask accumulates, and `bool([])`
  #:    says it does not.
  #:
  #: 3: a kernel arrives as one description rather than as a call per tensor
  #:    and per operation, and the description is data -- it survives
  #:    `json.dumps`, so it can be recorded, replayed and compared without
  #:    running yateto again.
  #:
  #: 2: an occurrence states the bounding box it touches, the shift a slicing
  #:    operand imposes and whether it is a slice at all, and a tensor states
  #:    the alignment its layout promises. An exporter that ignores the box
  #:    runs every operation over the whole storage; for an assignment that
  #:    writes over entries the operation was never meant to touch. Sparse
  #:    layouts are also described now, by their entries, rather than refused.
  INTERFACE_VERSION = 8

  #: The oldest version a kernel is still sent in, to an exporter that speaks
  #: no newer one. What version 8 added, a kernel may well make no use of: a
  #: binding that is the default everywhere is what version 7 has no word for
  #: because it knew no other. Such a kernel is sent as version 7 had it. One
  #: that states a binding is refused, by the name of the tensor.
  OLDEST_VERSION = 7

  #: The version of a kernel with a condition that is a bit of a number: there,
  #: a literal states `bit`, counted from the lowest one, and holds where that
  #: bit of its tensor is set (an i32 or i64 without axes). An exporter that
  #: ignores it takes the number for the condition, which holds wherever any bit
  #: is set. No other kernel states this version, so an exporter that does not
  #: speak it still gets those.
  BITS_VERSION = 11

  #: Whether the kernels this exporter generates for the device read the
  #: tensors as the device holds them (`Tensor.deviceLayout`) rather than as
  #: the host does (`Tensor.memoryLayout`).
  #:
  #: The description of a kernel states the layouts the kernel is generated
  #: against -- `storage`, `alignment`, `binding` -- so an exporter that reads
  #: device layouts reads them where it reads every layout, and needs no field
  #: of its own: hence no version. What it takes on is the agreement that the
  #: device holds the data that way, which is why it is declared rather than
  #: assumed. One that does not declare it gets the host layouts, which is
  #: what every exporter got before a tensor had two; so do the kernels for
  #: the host, whoever generates them, and those for the device that yateto
  #: generates itself.
  #:
  #: Read off what is registered (`ExportFactory.readsDeviceLayouts`), before
  #: any kernel is handed over.
  DEVICE_LAYOUTS = False

  def __init__(self, arch, attrs=None):
    self.arch = arch
    self.attrs = attrs or {}

  def generate(self, cpp, cache):
    pass

  def add_kernel(self, description):
    """The whole kernel, as data.

    ``{'version': int, 'tensors': [...], 'operations': [...]}``. Everything
    in it is a str, a number, a bool, None, a list or a dict, so it can be
    written out and read back.
    """
    pass

class ExportedStatement:
  """A statement the exporter takes away.

  It goes into whatever the exporter produces and not into this kernel, so
  once the region is lowered there is nothing standing in its place. Until
  then the statement stands there like any other, which is what lets the
  kernel be asked what it touches.
  """

  @staticmethod
  def lower():
    return ir.Region()


class ExportFactory(KernelFactory):
  def choose(self, member):
    """Not here: every occurrence states the family and the number, and the
    far side finds the member."""
    return False

  def acceptsImmediate(self, method, term=None, arguments=()):
    """Always: the description states the values, so the far side decides.

    Whether it can materialise them is its own question and it is asked
    there. Refusing here would answer it for every exporter, including the
    ones that can.
    """
    return True

  @classmethod
  def makeFactory(cls, generator):
    return lambda cpp, arch, target, attrs=None, dataCache=None: cls(
      cls._makeExporter(generator, arch, attrs), cpp, arch, target, attrs, dataCache)

  @staticmethod
  def _makeExporter(generator, arch, attrs):
    """The exporter, told which kernel it is about to generate.

    Its own interface decides what it gets. An exporter that takes ``attrs``
    generates the kernel those attributes describe. One that does not
    predates the channel and can only generate the interface that existed
    before it, which has a flags parameter on every kernel -- and since this
    side then emits no flags member for that call to name, saying so here is
    better than a compile error two repositories away.
    """
    params = inspect.signature(generator).parameters
    takesAttrs = ('attrs' in params
                  or any(p.kind is p.VAR_KEYWORD for p in params.values()))
    if not takesAttrs:
      raise RuntimeError(
        f'routine exporter {getattr(generator, "__name__", generator)} does not '
        f'accept kernel attributes: it cannot be told whether a kernel takes '
        f'batch flags, and this yateto no longer generates them unconditionally. '
        f'Update the exporter.')

    exporter = generator(arch, attrs=(attrs.as_dict() if attrs is not None else {}))

    # Asked of the exporter, not of whatever produced it: a factory function
    # is a perfectly good way to register one, and it carries no version.
    # An exporter that predates the field speaks the first one. A newer
    # exporter is fine -- the fields it knows and this yateto does not send
    # simply do not appear -- but an older one drops the ones it needs.
    # Whether a kernel needs what came after the oldest version sent is seen
    # once it is described (`post_generate`).
    if ExportFactory._spoken(exporter) < ExportGenerator.OLDEST_VERSION:
      raise RuntimeError(
        f'{ExportFactory._speaks(exporter)}, this yateto sends '
        f'{ExportGenerator.INTERFACE_VERSION}, and nothing before '
        f'{ExportGenerator.OLDEST_VERSION}. See the changelog on '
        f'ExportGenerator for what each version added and what an exporter '
        f'ignoring it gets wrong. Update the exporter rather than this check.')

    return exporter

  @staticmethod
  def _spoken(exporter):
    return getattr(exporter, 'INTERFACE_VERSION', 1)

  @staticmethod
  def _speaks(exporter):
    return (f'routine exporter {exporter.__class__.__name__} speaks interface '
            f'version {ExportFactory._spoken(exporter)}')

  @staticmethod
  def readsDeviceLayouts(generator):
    """Whether the kernels `generator` exports read the tensors' device
    layouts (`ExportGenerator.DEVICE_LAYOUTS`).

    Asked of what is registered rather than of an exporter it makes, unlike
    the version: the layouts a kernel reads are settled when its ASTs are
    optimized, before any exporter is made. An exporter class answers for
    its instances; a factory function says so by carrying the attribute
    itself, and one that does not carry it reads the host layouts. Nothing
    registered, nothing read. Only `True` declares it, not whatever is
    truthy: a stand-in that answers every attribute would otherwise.
    """
    return generator is not None and getattr(generator, 'DEVICE_LAYOUTS', False) is True

  @staticmethod
  def layoutRuleOf(generator, arch):
    """The device layout rule `generator` states for `arch` (`LayoutRule`),
    or None.

    Stated through `device_layout_rule(arch)`, a mapping with `columns` and
    `base` in bytes, beside `DEVICE_LAYOUTS`; asked of what is registered, as
    that is. An exporter that does not read device layouts states none, and
    neither does one without the method or one whose method answers None. A
    mapping with a key this yateto does not know is refused by name rather
    than read in part.

    Stating a rule does not make a build follow it: a build opts in by
    handing the rule to its architecture (`Architecture.setLayoutRule`).
    """
    if not ExportFactory.readsDeviceLayouts(generator):
      return None
    state = getattr(generator, 'device_layout_rule', None)
    if state is None:
      return None
    stated = state(arch)
    if stated is None:
      return None
    from ..arch import LayoutRule
    try:
      return LayoutRule.fromDict(stated)
    except ValueError as error:
      raise ValueError(f'{getattr(generator, "__name__", generator)} states a device layout '
                       f'rule yateto cannot read: {error}') from None

  def __init__(self, generator, cpp, arch, target, attrs=None, dataCache=None):
    super().__init__(cpp, arch, target, attrs, dataCache)
    self.generator = generator
    self.tensors = {}
    self.operations = []
    self.scalarcounter = 0
    # per temporary, the boxes of its storage the operations so far have written
    self.writtenBoxes = {}

  def flopReport(self):
    """What the exporter says it issued, where it says anything.

    Optional on its side and outside the interface version, as an offering
    is: an exporter that says nothing is one whose arithmetic yateto could
    not have counted anyway, and zero is what it reported before there was
    anywhere to say otherwise.
    """
    report = getattr(self.generator, 'flop_report', None)
    if report is None:
      return {}
    counts = report()
    if not counts:
      return {}
    if not isinstance(counts, dict):
      raise TypeError('{}.flop_report() must map a kind of arithmetic to a '
                      'count; got {}.'.format(type(self.generator).__name__,
                                              type(counts).__name__))
    return counts

  def layoutOfferings(self):
    """What the exporter asks for, where it asks for anything.

    Optional on the exporter's side, and deliberately not part of the
    interface version: one that does not offer gets the arrangement the
    tensor gives itself, which is what every exporter got before there was
    anywhere to say otherwise. A missing answer is therefore not a dropped
    field but no request, and that degrades to the right thing.

    The kinds of request are those `KernelFactory.layoutOfferings` lists. The
    direction is the reverse of a tensor's `attrs`, and so is the rule: an
    attribute only permits, so a reader may skip one it does not know, while
    an offering asks for something, so a kind this yateto does not know is
    refused by name rather than skipped.
    """
    offer = getattr(self.generator, 'layout_offerings', None)
    if offer is None:
      return {}
    offerings = offer()
    if not offerings:
      return {}
    if not isinstance(offerings, dict):
      raise TypeError('{}.layout_offerings() must map a tensor name to an '
                      'offering; got {}.'.format(type(self.generator).__name__,
                                                 type(offerings).__name__))
    return offerings

  def post_generate(self, routine_cache):
    description = {
      'version': ExportGenerator.INTERFACE_VERSION,
      # dict order is insertion order, and a tensor is inserted the first
      # time an operation names it, so this is the order they are met in
      'tensors': list(self.tensors.values()),
      'operations': self.operations,
    }
    numbers = {literal['tensor']['name'] for operation in self.operations
               for literal in operation['condition'] if 'bit' in literal}
    if numbers:
      if self._spoken(self.generator) < ExportGenerator.BITS_VERSION:
        raise RuntimeError(
          f'{self._speaks(self.generator)}, and would take a condition that is a bit of '
          f'{", ".join(sorted(numbers))} to hold wherever the number is not zero. That takes '
          f'version {ExportGenerator.BITS_VERSION}.')
      description['version'] = ExportGenerator.BITS_VERSION
    elif self._spoken(self.generator) < ExportGenerator.INTERFACE_VERSION:
      description = self._inVersionSeven(description)
    self.generator.add_kernel(description)
    self.generator.generate(self._cpp, routine_cache)

  #: What a tensor states whose formula says all there is to know.
  DEFAULT_BINDING = {'stride': None, 'offset': 0, 'slots': 1, 'slot': 0}

  def _inVersionSeven(self, description):
    """The same kernel, for an exporter that does not know of bindings."""
    tensors = []
    for tensor in description['tensors']:
      # an index list is a formula of version 8 also where its numbers are the default
      indexed = (tensor['addressing'] or '').startswith('i')
      if indexed or tensor['binding'] not in (None, self.DEFAULT_BINDING):
        raise RuntimeError(
          f'{self._speaks(self.generator)}, which has no word for where '
          f'{tensor["name"]} is: at {tensor["addressing"]!r} with '
          f'{tensor["binding"]}. That takes version 8.')
      tensors.append({key: value for key, value in tensor.items() if key != 'binding'})
    return {**description, 'version': 7, 'tensors': tensors}

  def _send(self, description):
    """Hand an operation over, unless it can never run.

    The C++ factory emits no action for a guard that can never hold either,
    and an operation the receiving side cannot tell from an unguarded one --
    both `None` and `[]` are falsy -- would run always.
    """
    if description['condition'] is None:
      return False
    self.operations.append(description)
    return True

  def _emit(self, description, condition, statement):
    # There is no flop count here: nothing is built yet at this point, so
    # there is nothing to count. The exporter that cares reports what it
    # issued (`flopReport`).
    if not self._send(description):
      return ir.Region()
    return self._conditional(condition, statement)

  def _checkGuardIsReadable(self, guard):
    """Nothing is decided here.

    The guard is handed over as data and read by whoever generates the
    statement from it, wherever that is. Whether this generator could read it
    on the host is not a question about the statement.
    """

  def allocateTemporary(self):
    return False

  def _varTensor(self, var, indices):
    return self._handleTensorDesc(IndexedTensorDescription.fromVar(var, indices))

  def _handleAddressing(self, desc):
    # Asked of the mode, not compared against it: a mode with parameters is
    # never equal to the bare one, and the parameters go out in `binding`.
    mode = BatchedOperationsAux.deduce_addresing(desc).mode

    # & == deref
    # n == current element
    # N == element size: the stride (binding.stride; the stored size of one
    #      element where that is null)
    # o == extraOffset (plus binding.offset, known when generating)
    # i == the current element's entry in the launch's index list
    # K == pointers per entry (binding.slots)
    # k == which of them (binding.slot)
    # *,+ == default add and mul
    # read left to right
    if mode == AddressingMode.DIRECT:
      return '&'
    elif mode == AddressingMode.STRIDED:
      return 'n*N+o&'
    elif mode == AddressingMode.INDIRECT:
      return 'n&+o&'
    elif mode == AddressingMode.INDEXED:
      return 'i*N+o&'
    elif mode == AddressingMode.INDEXED_POINTER:
      return 'i*K+k&+o&'
    elif mode == AddressingMode.SCALAR:
      return ''
    elif not mode.isPassedAsArgument():
      # There is no parameter to start from, so there is no formula. `null`
      # rather than the empty string: the empty string is a formula, the one
      # that says the parameter is the value.
      return None

    raise NotImplementedError(mode)

  @staticmethod
  def _binding(desc):
    """Where an element's data is, in the numbers the formula leaves at its
    default; `None` for a tensor whose formula names no element.

    Every key, with its default where it does not apply, so that the far side
    reads one shape for every mode rather than a different one per formula.
    `'runtime'` is a kernel argument: the struct has a member for it.

    The default stride is the stored size of one element, which the far side
    reads off the storage the description states -- the box, or the entries.
    Under a device layout rule an element's storage is rounded up past that
    (`MemoryLayout.roundsElements`), and the stride is then stated, as the
    number it is.
    """
    element = elementAddressing(BatchedOperationsAux.deduce_addresing(desc))
    if element is None:
      return None
    stride = element.stride
    if stride is None and element.mode in (AddressingMode.STRIDED, AddressingMode.INDEXED):
      storage = ExportFactory._storageOf(desc.memoryLayout)
      if storage.roundsElements():
        stride = int(storage.requiredReals())
    spelled = lambda value: str(RUNTIME) if value is RUNTIME else value
    return {
      'stride': spelled(stride),
      'offset': element.offset,
      'slots': element.slots,
      'slot': spelled(element.slot),
    }

  @staticmethod
  def _storageOf(memoryLayout):
    """The layout of the storage a view, or a view of a view, is a window into."""
    while isinstance(memoryLayout, MemoryLayoutView):
      memoryLayout = memoryLayout.base
    return memoryLayout.storage()

  @staticmethod
  def _residence(desc):
    """Where the operand's data is while the kernel runs.

    Not the same question as how it is addressed, which is why it is not the
    same field: `memory` leaves every address formula open, while `argument`
    and `code` each admit only one thing and it is not an address. Stated
    outright rather than left to be read off the formula, because a reader
    that has to infer it will infer it differently from the next one.
    """
    if desc.addressing is None or desc.addressing.hasStorage():
      return 'memory'
    if desc.addressing.isPassedAsArgument():
      return 'argument'
    return 'code'

  def _handleTensorDesc(self, tensorIndexed: IndexedTensorDescription):
    """Describe one occurrence of a tensor.

    Two coordinate systems meet here and they are not interchangeable. The
    *storage* is what the tensor actually occupies; an address is formed in
    it. The *logical* space is what the operand names, and for an operand
    that names a slice the two differ by a shift. The equivalent sparsity
    pattern lives in the logical space, so the bounding box derived from it
    does too, and the shift is stated separately rather than folded in --
    boxes are intersected across operands further down, which only means
    anything if every operand contributes its box in the same space.
    """
    ml = tensorIndexed.memoryLayout

    # A view names a slice. Peel the views off to reach the storage, adding
    # up the shift they impose on the way.
    sliced = isinstance(ml, MemoryLayoutView)
    offset = [0] * len(ml.shape())
    while isinstance(ml, MemoryLayoutView):
      offset = list(ml.relidx(offset))
      ml = ml.base
    indices = list(tensorIndexed.indices)
    box = self._logicalBox(tensorIndexed)
    if tensorIndexed.chosenFrom is None:
      return self._handleTensor(self._tensor(tensorIndexed), indices, box, offset, sliced)

    # A member of a family: the family, with an axis more that the operation
    # does not run over. The axis is as long as one entry and starts at the
    # number of the element.
    family, number = tensorIndexed.chosenFrom
    start, stop = box if box is not None else ([0] * len(offset), self._ints(tensorIndexed.memoryLayout.shape()))
    numbers = self._handleTensor(self._tensor(number), [])
    return self._handleTensor(self._tensor(family), indices + [number.name],
                              [start + [0], stop + [1]], offset + [0], True,
                              [None] * len(offset) + [numbers['name']])

  def _tensor(self, desc):
    """What there is to say about the tensor behind an operand, whichever part
    of it is read."""
    ml = self._storageOf(desc.memoryLayout)

    if isinstance(ml, DenseMemoryLayout):
      shape = list(ml.shape())
      # An aligned layout widens its box to whole vectors, at its start as
      # much as at its end: an intermediate whose entries begin inside a
      # column starts its box below them, and the box can end past the last
      # row of the tensor. The shape stated reaches to the end of the box,
      # which is where the storage ends.
      shapeXt = [max(rng.stop, shp) for rng, shp in zip(ml.bbox(), shape)]
      storage = {
        'shape': self._ints(shapeXt),
        'type': 'bbox',
        'start': self._ints(rng.start for rng in ml.bbox()),
        'sizes': self._ints(rng.stop - rng.start for rng in ml.bbox())
      }
    elif isinstance(ml, (CSCMemoryLayout, PatternMemoryLayout)):
      shape = list(ml.shape())
      entries = ml.entries(*[Range(0, extent) for extent in shape])
      # sorted by the address the layout gives them: the receiving side
      # numbers the entries in the order they arrive, and that numbering has
      # to be the storage order or every address disagrees
      entries.sort(key=ml.address)
      storage = {
        'shape': self._ints(shape),
        'type': 'spp',
        'entries': [self._ints(entry) for entry in entries]
      }
    else:
      raise NotImplementedError(
        f'{desc.name} has a {ml.__class__.__name__}, which the '
        f'description has no storage kind for.')

    values = self._values(desc.values)

    tensor = {
      'name': desc.name,
      'addressing': self._handleAddressing(desc),
      'binding': self._binding(desc),
      'residence': self._residence(desc),
      #'eqspp': spp,
      'datatype': str(desc.datatype),
      'storage': storage,
      'values': values,
      # What the layout guarantees about the address of a column, in bytes.
      # Zero is not "unaligned", it is "no promise" -- the receiving side
      # decides what to do with a promise, and can make none out of nothing.
      # The storage's promise, like everything else in here: a slice is an
      # occurrence, and its shift arrives with the reference. Asking the view
      # made the field differ between two occurrences of one tensor.
      'alignment': self._alignment(ml),
      'flags': {
        'temporary': desc.is_temporary,
        'constant': desc.is_compute_constant
      }
    }
    tensor.update(self._attributes(desc.attrs))
    return tensor

  @staticmethod
  def _attributes(attrs):
    """The `attrs` field of a tensor: what the caller states about its data.

    Present only where the tensor states something. No attribute is no
    claim, and a description that carries none is the one an exporter got
    before there was the field -- so recording one before and after compares
    equal, and nothing reads a key it did not ask for.
    """
    stated = attrs.as_dict() if attrs is not None else {}
    return {'attrs': stated} if stated else {}

  @classmethod
  def _values(cls, values):
    """The constant data a tensor carries, as coordinate-value pairs.

    A coordinate comes with every number because it is the only thing that
    says which entry the number belongs to. The description states a
    logical shape and a storage kind, and the receiving side is free to lay
    the entries out however it addresses them -- so a bare run of numbers
    would only be readable by someone who reproduces this side's packing.

    Only the entries the sparsity pattern admits are listed; everything else
    is zero by the pattern alone. Sorted by coordinate, because a
    description that is read back, recorded or hashed has to come out the
    same twice.
    """
    if values is None:
      return None
    return {'kind': 'entries',
            'data': [[cls._ints(index), float(value)]
                     for index, value in sorted(values.items())]}

  @staticmethod
  def _ints(values):
    """Plain integers.

    Indices and bounds arrive as numpy scalars, which are numbers everywhere
    except where the description is written out -- `json` refuses an
    `int64` -- so they are made ordinary here rather than at every use.
    """
    return [int(value) for value in values]

  @staticmethod
  def _alignment(memoryLayout):
    """The alignment the layout promises for a column, in bytes.

    Read from the layout and not from the architecture this run was
    configured with, because they need not be the same one: a tensor laid out
    for one target and described while generating for another would otherwise
    be handed a promise nothing had made.

    A tensor without axes has no column and promises nothing; asking the
    layout would read a bounding box that has no first dimension.
    """
    if len(memoryLayout.shape()) == 0:
      return 0
    arch = memoryLayout.alignmentArch()
    if arch is None or not memoryLayout.alignedStride():
      return 0
    return arch.alignment

  @staticmethod
  def _logicalBox(tensorIndexed):
    """The box this occurrence touches, in the space the operand names.

    Derived from the equivalent sparsity pattern, which is what the whole
    optimisation upstream of here computed: it is the range the operation
    actually runs over, and it is regularly a good deal smaller than the
    storage. A pattern with no non-zeros at all has no box; the pair is None
    then, and whoever receives it falls back on the storage.
    """
    eqspp = tensorIndexed.eqspp
    if eqspp is None or eqspp.ndim == 0 or eqspp.count_nonzero() == 0:
      return None
    box = BoundingBox.fromSpp(eqspp)
    return [ExportFactory._ints(rng.start for rng in box),
            ExportFactory._ints(rng.stop for rng in box)]

  @staticmethod
  def _boxDifference(outer, inner):
    """`outer` without `inner`, as boxes that do not overlap.

    Both are lists of `(start, stop)`, one per axis. Axis by axis, what lies
    before and what lies after `inner` on that axis is a box of its own, within
    what the axes before it left; what is left after the last axis is the part
    of `outer` that `inner` covers. A box without entries is no box.
    """
    if any(start >= stop for start, stop in outer):
      return []
    boxes = []
    remaining = list(outer)
    for axis in range(len(remaining)):
      start, stop = remaining[axis]
      lower = max(inner[axis][0], start)
      upper = min(inner[axis][1], stop)
      if lower >= upper:
        # disjoint along this axis: all that is left lies outside
        boxes.append(list(remaining))
        return boxes
      if start < lower:
        boxes.append(remaining[:axis] + [(start, lower)] + remaining[axis + 1:])
      if upper < stop:
        boxes.append(remaining[:axis] + [(upper, stop)] + remaining[axis + 1:])
      remaining[axis] = (lower, upper)
    return boxes

  @staticmethod
  def _unwrittenBoxes(desc, declared):
    """What an assignment to the occurrence `desc` leaves of it unwritten.

    An operation runs over the box of the equivalent sparsity pattern of its
    result (see `_logicalBox`), and an exporter writes that box and nothing
    else. The host writes more: before it computes, it clears every address of
    the result that the box leaves out (`ir.zero`), so that whoever reads the
    tensor afterwards finds the zeros the assignment means there -- the
    caller, or a later operation whose box reaches past this one. These are
    the entries of that rest that a reader can reach, in the coordinates of
    the occurrence, as boxes that do not overlap: those in the box of the
    pattern the tensor declares (`declared`, in its own coordinates), which
    holds the box of every operand that reads it, inside the shape of the
    occurrence and where there is storage. The rows an aligned layout adds to
    that box are left as they are, as is what it stores past the shape.

    An operation whose pattern is empty runs over the storage (there is no
    box), and an accumulation writes nothing of its own outside its box, so
    neither leaves anything here; the caller asks for assignments.
    """
    eqspp = desc.eqspp
    if eqspp is None or eqspp.ndim == 0 or eqspp.count_nonzero() == 0:
      return []
    written = [(rng.start, rng.stop) for rng in BoundingBox.fromSpp(eqspp)]

    # A view names a slice: peel it off to reach the storage, adding up the
    # shift, as `_handleTensorDesc` does.
    ml = desc.memoryLayout
    shape = list(ml.shape())
    offset = [0] * len(shape)
    while isinstance(ml, MemoryLayoutView):
      offset = list(ml.relidx(offset))
      ml = ml.base
    ml = ml.storage()

    reach = None
    if declared is not None and declared.ndim == len(offset):
      if declared.count_nonzero() == 0:
        return []
      reach = [(rng.start - shift, rng.stop - shift)
               for rng, shift in zip(BoundingBox.fromSpp(declared), offset)]

    if isinstance(ml, DenseMemoryLayout):
      stored = [(max(0, rng.start - shift), min(extent, rng.stop - shift))
                for rng, shift, extent in zip(ml.bbox(), offset, shape)]
      if reach is not None:
        stored = [(max(start, lower), min(stop, upper))
                  for (start, stop), (lower, upper) in zip(stored, reach)]
      return ExportFactory._boxDifference(stored, written)

    # A sparse storage keeps entries, not a box, and a box of zeros would
    # address the ones it does not keep. Where it keeps none outside the
    # written box, there is nothing to clear.
    for entry in ml.entries(*[Range(0, extent) for extent in ml.shape()]):
      logical = [index - shift for index, shift in zip(entry, offset)]
      inside = all(0 <= index < extent for index, extent in zip(logical, shape))
      if reach is not None:
        inside = inside and all(lower <= index < upper for index, (lower, upper) in zip(logical, reach))
      covered = all(start <= index < stop for index, (start, stop) in zip(logical, written))
      if inside and not covered:
        raise NotImplementedError(
          f'{desc.name} is assigned the box {written} of it, which is all an '
          f'exporter writes, and its storage ({ml.__class__.__name__}) keeps '
          f'entries outside it: they would keep what they held before, where '
          f'the host clears them, and the description has no way to clear the '
          f'entries of a sparse storage alone.')
    return []

  def _result(self, desc, add, condition):
    """The occurrence of the result of an operation, described by `desc`.

    For an assignment, after the zeros it owes outside the box it writes
    (`_clearUnwritten`), as the host clears before it computes.
    """
    ref = self._handleTensorDesc(desc)
    if not add:
      # the pattern the tensor declares, which a view takes in its window
      tensor = desc.viewed().tensor
      self._clearUnwritten(desc, ref, condition, tensor.spp() if tensor is not None else None)
    if desc.is_temporary:
      self._recordWritten(ref)
    return ref

  @staticmethod
  def _inStorage(ref, box):
    """`box`, of the occurrence `ref`, in the coordinates of its storage."""
    return [(start + shift, stop + shift) for (start, stop), shift in zip(box, ref['offset'])]

  def _recordWritten(self, ref):
    """Remember the box that an operation writes of the temporary `ref`; one
    without a box runs over the storage."""
    if ref['bbox'] is None:
      box = [(0, extent) for extent in self.tensors[ref['name']]['storage']['shape']]
    else:
      box = self._inStorage(ref, zip(*ref['bbox']))
    self.writtenBoxes.setdefault(ref['name'], []).append(box)

  def _owedZeros(self, desc, ref, declared):
    """The boxes of `_unwrittenBoxes` that an assignment has to clear.

    Of an argument, all of them: it holds what the caller left in it. A
    temporary holds what this kernel has put there and zeros elsewhere. An
    assignment to the temporary as a whole starts it over, and its value is
    read where it is nonzero and nowhere else. One to a window of it takes the
    place of what the window held, while the rest of the temporary stays, and
    with it whatever reads the temporary as a whole: it clears the boxes that
    an operation before it has written to.
    """
    if not desc.is_temporary:
      return self._unwrittenBoxes(desc, declared)
    before = self.writtenBoxes.get(desc.name, []) if ref['sliced'] else []
    if not before:
      return []

    def met(box):
      stored = self._inStorage(ref, box)
      return any(all(start < last and first < stop
                     for (start, stop), (first, last) in zip(stored, other))
                 for other in before)

    return [box for box in self._unwrittenBoxes(desc, declared) if met(box)]

  def _clearUnwritten(self, desc, ref, condition, declared):
    """The zeros an assignment to `desc` owes outside the box it writes.

    One operation per box of `_owedZeros`, under the guard of the
    assignment and before it: an assignment of zero, which a multilinear
    states as one operand over no axis, broadcast over the box. `ref` is the
    occurrence of the result, which the zeros take with its shift, so that
    they land in the same slice.
    """
    for box in self._owedZeros(desc, ref, declared):
      self._send({
        'type': 'multilinear',
        'result': dict(ref, bbox=[self._ints(start for start, _ in box),
                                  self._ints(stop for _, stop in box)]),
        'args': [self._scalarTensor(0.0)],
        'condition': self._handleCondition(condition),
        'permute': [[]],
        'target': [[]],
        'linear': {
          'alpha': self._scalarTensor(1.0),
          'add': False,
        },
      })

  def _scalarTensor(self, scalar):
    if isinstance(scalar, (int, float)): # TODO numpy types
      name = f'_scalar{self.scalarcounter}'
      self.scalarcounter += 1

      tensor = {
        'name': name,
        'addressing': '',
        'binding': None,
        'residence': 'argument',
        'datatype': str(self._arch.datatype),
        'storage': {
          'shape': [],
          'type': 'full'
        },
        # a scalar is passed by value; there is no address to promise anything about
        'alignment': 0,
        'values': {'kind': 'entries', 'data': [[[], scalar]]},
        'flags': {
          'temporary': False,
          'constant': True
        }
      }
    elif isinstance(scalar, Tensor):
      tensor = {
        'name': scalar.name(),
        'addressing': '',
        'binding': None,
        'residence': 'argument',
        'datatype': str(scalar.getDatatype(self._arch)),
        'storage': {
          'shape': [],
          'type': 'full'
        },
        # a scalar is passed by value; there is no address to promise anything about
        'alignment': 0,
        'values': None,
        'flags': {
          'temporary': False,
          'constant': True
        }
      }
      tensor.update(self._attributes(scalar.attributes()))
    else:
      assert False

    return self._handleTensor(tensor, [])

  def _handleTensor(self, tensor, indices, bbox=None, offset=None,
                    sliced=False, offsetFrom=None):
    if tensor['name'] not in self.tensors:
      self.tensors[tensor['name']] = tensor
    elif tensor != self.tensors[tensor['name']]:
      # One name is one declaration on the far side, so two occurrences have
      # to describe the same tensor. That they do not is a real ambiguity --
      # and a message that does not say which tensor and which field leaves
      # the one who has to resolve it to instrument this line.
      known = self.tensors[tensor['name']]
      differences = '; '.join(f'{path}: {_brief(mine)} here, {_brief(theirs)} before'
                              for path, mine, theirs in _differences(tensor, known))
      raise ValueError(
        f"Two occurrences of {tensor['name']!r} describe different tensors "
        f"({differences}). A name is one tensor to the exporter; give the "
        f"second its own name, or make the two agree.")

    # `bbox`, `offset` and `sliced` belong to this occurrence, not to the
    # tensor: two operands may name two different slices of the same thing.
    # NOTE: the full list of non-zero indices used to travel with every
    #       reference and nothing ever read it -- the bounding box is what
    #       narrows a loop, and a sparse layout states its entries once, on
    #       the tensor. For the `indices` example that list was 25 MiB of the
    #       25.7 MiB description.
    #
    # `offset_from` is the same shift, for an axis whose slice is only known
    # once the kernel runs: an entry names a rank-0 integer tensor whose value
    # is added to `offset` on that axis. That is how one of several matrices
    # gets selected -- a family is a tensor with one axis more, and that axis
    # is addressed rather than iterated, which is what an offset already is.
    return {
      'name': tensor['name'],
      'indices': [str(index) for index in indices],
      'bbox': bbox,
      'offset': self._ints(offset) if offset is not None else None,
      'offset_from': offsetFrom,
      'sliced': sliced
    }

  @staticmethod
  def _addMask(dest, add):
    """Which of the destination's axes the accumulated value spans.

    `False` for an operation that overwrites. Otherwise the axes, stated the
    way `target` states an operand's, because that is the same question: a
    value spanning fewer axes than the destination is broadcast over the rest,
    and indexing it by an axis it does not have reads somewhere else entirely.
    A bare `True` could not say which, so it had to mean "all of them".
    """
    if not add or dest is None:
      return False
    return list(range(len(dest['indices'])))

  def _handleCondition(self, condition):
    """A guard exports as a flat conjunction of literals.

    `version` distinguishes successive values of the same condition tensor; two
    literals over the same tensor at different versions are different values.
    `bit` is there only where the condition is a bit of the tensor.
    """
    guard = Guard.coerce(condition)
    if guard.isNever():
      return None
    return [{
      'tensor': self._varTensor(Bit.variableOf(condition), ()),
      'version': version,
      'negated': not polarity,
      **({'bit': condition.position} if isinstance(condition, Bit) else {}),
    } for condition, version, polarity in guard.literals()]

  def create_Elementwise(self, term, result, arguments, condition, add, scalar, prefetchName, routineCache, gemm_cfg):
    dest = self._result(result, add, condition)
    operands = [self._handleTensorDesc(operand) for operand in arguments]
    # immediate (non-Node) operands have to be exported as scalars, not raw values
    args = [arg if isinstance(arg, dict) else self._scalarTensor(arg)
            for arg in term.fillTerms(operands)]

    description = {
      'type': 'elementwise',
      'result': dest,
      'args': args,
      'condition': self._handleCondition(condition),
      'linear': {
        'alpha': self._scalarTensor(scalar),
        'add': self._addMask(dest, add),
      },
      'optype': str(term.optype)
    }
    return self._emit(description, condition,
                      self._statement(result, term.fillTerms(arguments), add, scalar))

  def create_Reduction(self, term, result, arguments, condition, add, scalar, prefetchName, routineCache, gemm_cfg):
    assert len(arguments) == 1
    dest = self._result(result, add, condition)
    args = [self._handleTensorDesc(arguments[0])]

    indices = arguments[0].indices
    description = {
      'type': 'reduction',
      'result': dest,
      'args': args,
      # how far the operand's indices go, in the order of its `indices`; the
      # one that counts the members of a family stands for the chosen one
      'extents': [int(indices.indexSize(index)) if index in indices else 1
                  for index in args[0]['indices']],
      'condition': self._handleCondition(condition),
      'linear': {
        'alpha': self._scalarTensor(scalar),
        'add': self._addMask(dest, add),
      },
      'optype': str(term.optype)
    }
    return self._emit(description, condition,
                      self._statement(result, arguments, add, scalar))

  def create_LoopOverGEMM(self, term, result, arguments, condition, add, scalar, prefetchName, routineCache, gemm_cfg):
    assert len(arguments) == 2
    # NOTE: no transposition flags. Which axis of an operand goes where is
    #       already in `target`, and a flag saying it again could disagree.
    args = [self._handleTensorDesc(operand) for operand in arguments]
    dest = self._result(result, add, condition)
    return self._linear(dest, args, condition, add, scalar,
                        self._statement(result, arguments, add, scalar))

  # (a copy covers all that its destination is read for, so that the entries its
  # operand does not have are zeros there; hence not `result`)
  def create_Permute(self, term, result, arguments, condition, add, scalar, prefetchName, routineCache, gemm_cfg):
    return self.create_Copy(term, term.result, arguments, condition, add, scalar, prefetchName, routineCache, gemm_cfg)

  def create_Broadcast(self, term, result, arguments, condition, add, scalar, prefetchName, routineCache, gemm_cfg):
    return self.create_Copy(term, term.result, arguments, condition, add, scalar, prefetchName, routineCache, gemm_cfg)

  def create_Copy(self, term, result, arguments, condition, add, scalar, prefetchName, routineCache, gemm_cfg):
    dest = self._result(result, add, condition)
    return self._linear(dest, [self._handleTensorDesc(arguments[0])], condition, add, scalar,
                        self._statement(result, arguments, add, scalar))

  @staticmethod
  def _statement(result, terms, add, scalar):
    """The statement, at the level the exporter is handed it.

    Which kind of statement it is, is what the exported description says, in
    the words the receiving side reads it in; here it is a destination,
    operands with their index maps, a factor and an accumulation, which is
    what every one of them has in common.
    """
    return ir.TensorOp(result, terms, alpha=scalar, add=add,
                       generator=ExportedStatement)

  def getIndices(self, dest, ops):
    if dest is None:
      target_indices = []
    else:
      target_indices = dest['indices']

    indexindex = {index:i for i, index in enumerate(target_indices)}
    contract_counter = -1

    for op in ops:
      for index in op['indices']:
        if index not in indexindex:
          indexindex[index] = contract_counter
          contract_counter -= 1

    target = [[indexindex[index] for index in op['indices']] for op in ops]
    permute = [[i for i,_ in enumerate(op['indices'])] for op in ops]

    return target, permute

  def _linear(self, dest, ops, condition, add, scalar, statement):
    # convert indices to loop numbers
    target, permute = self.getIndices(dest, ops)

    # NOTE: the factor belongs in `linear.alpha` and nowhere else. Listing it
    #       among the operands as well made every exporter that also reads
    #       alpha -- as it must, since an element-wise operation states its
    #       factor there and cannot state it as an operand -- scale twice.
    description = {
      'type': 'multilinear',
      'result': dest,
      'args': ops,
      'condition': self._handleCondition(condition),
      'permute': permute,
      'target': target,
      'linear': {
        'alpha': self._scalarTensor(scalar),
        'add': self._addMask(dest, add),
      },
      # 'optype': term.optype
    }
    return self._emit(description, condition, statement)
