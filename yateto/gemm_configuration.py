from typing import List
from abc import ABC, abstractmethod
from .type import Datatype, TypeFlavor
from enum import IntEnum
import operator

class Sparsity:
  """How much structure a GEMM operand's sparsity pattern has.

  Not an enum. The granularities a consumer may ask about form a lattice of
  tile shapes ordered componentwise, not a linear scale: a pattern that is
  complete in 8x1 blocks (good enough for an AVX-512 double kernel) and one
  that is complete in 4x4 tiles (good enough for a small matrix-unit fragment)
  are incomparable. Collapsing that into an ordered enum would force an
  arbitrary total order and lose the shape, which is exactly the information
  the next consumer needs.

  `blockShape` is per-dimension and measured from the pattern the layout
  actually stores, never from an `alignStride` request. A dense operand has no
  restriction and reports `None`.

  `outside` says whether the layout stores entries in the columns a GEMM reads
  but outside the rows it multiplies. A GEMM takes its rows from where its
  operands overlap, and a layout that keeps whole columns keeps those entries
  as well: their values lie among the ones the GEMM reads, so a tool has to
  step over them by the pattern the layout stores.

  `scattered` says that the values of a column do not lie one behind the other,
  as in a slice through a sparse tensor of a higher rank. A tool that knows the
  pattern of an operand and counts its values does not find them.

  `constant` says whether the values of a sparse operand are known when the
  code is generated. A tool that builds them into its routine reads nothing of
  the operand, so neither the tiles of its pattern nor how it is stored are
  any concern of it.
  """

  __slots__ = ('blockShape', 'outside', 'constant', 'scattered')

  def __init__(self, blockShape=None, outside=False, constant=False, scattered=False):
    self.blockShape = blockShape
    self.outside = outside
    self.constant = constant
    self.scattered = scattered

  @classmethod
  def of(cls, memoryLayout, rows=None, cols=None, constant=False):
    """The sparsity of an operand stored in `memoryLayout`; given the rows and
    columns of it a GEMM multiplies, also whether it stores entries outside
    them (see `outside`) or their values apart (see `scattered`), and whether
    its values are known (see `constant`)."""
    if not memoryLayout.isSparse():
      return cls(None)
    window = rows is not None and cols is not None
    return cls(tuple(memoryLayout.sparsityBlockShape()),
               outside=window and memoryLayout.storesOutside(rows, cols),
               constant=bool(constant),
               scattered=window and memoryLayout.countedEntries(rows, cols) is None)

  @property
  def dense(self):
    return self.blockShape is None

  def respects(self, tile):
    """Can a kernel treat this operand as tiles of shape `tile`?"""
    if self.dense:
      return True
    return all(t <= b for t, b in zip(tile, self.blockShape))

  def __bool__(self):
    # keeps historical `if sparseA:` checks in external GemmTool subclasses working
    return not self.dense

  def __repr__(self):
    if self.dense:
      return 'Sparsity(dense)'
    return 'Sparsity{}{}{}{}'.format(self.blockShape,
                                     ', entries outside' if self.outside else '',
                                     ', constant' if self.constant else '',
                                     ', scattered' if self.scattered else '')

  def __eq__(self, other):
    return isinstance(other, Sparsity) and self.blockShape == other.blockShape \
      and self.outside == other.outside and self.constant == other.constant \
      and self.scattered == other.scattered

  def __hash__(self):
    return hash((self.blockShape, self.outside, self.constant, self.scattered))

DENSE = Sparsity(None)

class Preference(object):
  HIGHEST = 4
  HIGH = 3
  MODERATE = 2
  LOW = 1
  LOWEST = 0

class GemmTool(ABC):
  def __init__(self, operation_name: str, includes: List[str] = []):
    self.operation_name = operation_name
    self.includes = includes

  def archSupported(self):
    return True

  @abstractmethod
  def preference(self, m, n, k, sparseA, sparseB, transA, transB, alpha, beta, alignedA, alignedC, datatypeA, datatypeB, datatypeC, target):
    pass

  @abstractmethod
  def supported(self, m, n, k, sparseA, sparseB, transA, transB, alpha,
                beta, alignedA, alignedC, datatypeA, datatypeB, datatypeC, target):
    pass

  # shortcut for legacy reasons
  @classmethod
  def _equalType(cls, datatypeA, datatypeB, datatypeC, types=(Datatype.F32, Datatype.F64)):
    return datatypeA == datatypeC and datatypeB == datatypeC and datatypeC in types

class BLASlike(GemmTool):
  def __init__(self, prefix, includes: List[str], c_code_init: str = ''):
    super().__init__(prefix, includes)
    self.c_code_init = c_code_init
    self.prefix = prefix

  def preference(self, m, n, k, sparseA, sparseB, transA, transB, alpha, beta, alignedA, alignedC, datatypeA, datatypeB, datatypeC, target):
    return Preference.MODERATE

  def supported(self, m, n, k, sparseA, sparseB, transA, transB, alpha,
                beta, alignedA, alignedC, datatypeA, datatypeB, datatypeC, target):
    return (sparseA.dense and sparseB.dense and target == 'cpu' and self._equalType(datatypeA, datatypeB, datatypeC))

  def bool2Trans(self, trans):
    return 'Cblas{}Trans'.format('' if trans else 'No')

  def call(self, transA, transB, M, N, K, alpha, A, ldA, B, ldB, beta, C, ldC,
           alignedA, alignedC, datatypeA, datatypeB, datatypeC, prefetchName):
    precision = {
      Datatype.F32: 's',
      Datatype.F64: 'd'
    }[datatypeC]
    parameters = [
      'CblasColMajor',
      self.bool2Trans(transA),
      self.bool2Trans(transB),
      M, N, K,
      alpha, A, ldA,
      B, ldB,
      beta, C, ldC]
    return '{}_{}gemm({});'.format(self.prefix, precision, ', '.join(str(p) for p in parameters))

class MKL(BLASlike):
  def __init__(self, arch):
    self._arch = arch
    super().__init__('cblas', ['mkl_cblas.h'])

  def archSupported(self):
    return self._arch.host_name.lower() in {'snb', 'hsw', 'skx', 'knl'} or self._arch.host_name.lower().startswith('avx')

class OpenBLAS(BLASlike):
  def __init__(self, arch):
    super().__init__('cblas', ['cblas.h'])

class BLIS(BLASlike):
  def __init__(self, arch):
    super().__init__('bli', ['blis.h'])

  def bool2Trans(self, trans):
    return 'BLIS{}TRANSPOSE'.format('_' if trans else '_NO_')

  def call(self, transA, transB, M, N, K, alpha, A, ldA, B, ldB, beta, C, ldC,
           alignedA, alignedC, datatypeA, datatypeB, datatypeC, prefetchName):
    precision = {
      Datatype.F32: 's',
      Datatype.F64: 'd'
    }[datatypeC]
    initA = f'{datatypeC.ctype()} _blis_alpha = {alpha};'
    initB = f'{datatypeC.ctype()} _blis_beta = {beta};'
    parameters = [
      self.bool2Trans(transA),
      self.bool2Trans(transB),
      M, N, K,
      '&_blis_alpha', f'const_cast<{datatypeA.ctype()}*>({A})', 1, ldA,
      f'const_cast<{datatypeB.ctype()}*>({B})', 1, ldB,
      '&_blis_beta', C, 1, ldC]
    return '{{ {}{} {}_{}gemm({}); }}'.format(initA, initB, self.prefix, precision, ', '.join(str(p) for p in parameters))

class Eigen(BLASlike):
  def __init__(self, arch):
    super().__init__(None, ['Eigen/Eigen'])
    self._arch = arch

  def supported(self, m, n, k, sparseA, sparseB, transA, transB, alpha,
                beta, alignedA, alignedC, datatypeA, datatypeB, datatypeC, target):
    # Eigen::Map needs one scalar type across A, B and C
    return (sparseA.dense and sparseB.dense and target == 'cpu'
            and datatypeA == datatypeB == datatypeC
            and datatypeC.isFloat())

  def bool2Trans(self, trans):
    return '.transpose()' if trans else ''

  def sizeTrans(self, rows, cols, trans):
    return (cols,rows) if trans else (rows,cols)

  def align(self, ld, allow):
    # The width the host kernels may take an aligned operand to have: the
    # run's own, or the host's under a device layout rule
    # (`Architecture.cpuAlignment`).
    width = self._arch.cpuAlignment() if hasattr(self._arch, 'cpuAlignment') else self._arch
    aligned = 'Unaligned'
    if width.checkAlignment(ld) and width.alignment in [16,32,64,128] and allow:
      aligned = f'Aligned{width.alignment}'
    return aligned

  def matrixType(self, prec, dims, ld, aligned):
    # write an Eigen matrix map

    m, n = dims

    # importent to note: the Eigen outer stride is correct, unless we're dealing with a vector.
    # meaning: at least one matrix dim is 1. Then, we need the inner stride instead.
    # cf. https://libeigen.gitlab.io/eigen/docs-5.0.1/classEigen_1_1Stride.html
    # meaning: if m == 1, we need to take care of potential padding.

    if m == 1:
      stride = f"Stride<{ld}, {ld}>"
    else:
      stride = f"Stride<{ld}, 1>"

    align = self.align(ld, aligned)

    return f"Map<Matrix<{prec}, {m}, {n}>, Eigen::{align}, {stride}>"

  def call(self, transA, transB, M, N, K, alpha, A, ldA, B, ldB, beta, C, ldC,
           alignedA, alignedC, datatypeA, datatypeB, datatypeC, prefetchName):
    AxB = '{alpha}_mapA{transA}*_mapB{transB}'.format(
            alpha=str(alpha) + '*' if alpha != 1.0 else '',
            transA=self.bool2Trans(transA), transB=self.bool2Trans(transB),
          )
    code = ''
    if beta == 1.0:
      code = '_mapC.noalias() += {AxB};'.format(AxB=AxB)
    elif beta == 0.0:
      code = '_mapC = {AxB};'.format(AxB=AxB)
    else:
      code = '_mapC *= {beta}; _mapC.noalias() += {AxB};'.format(AxB=AxB, beta=beta)

    code = """{{
  using Eigen::Matrix;
  using Eigen::Map;
  using Eigen::Stride;
  {matA} _mapA(const_cast<{precA}*>({A}));
  {matB} _mapB(const_cast<{precB}*>({B}));
  {matC} _mapC({C});
  {code}
}}
    """.format(precA=datatypeA.ctype(TypeFlavor.EIGEN),
               precB=datatypeB.ctype(TypeFlavor.EIGEN),
               matA=self.matrixType(datatypeA.ctype(TypeFlavor.EIGEN), self.sizeTrans(M,K,transA), ldA, alignedA),
               matB=self.matrixType(datatypeB.ctype(TypeFlavor.EIGEN), self.sizeTrans(K,N,transB), ldB, False),
               matC=self.matrixType(datatypeC.ctype(TypeFlavor.EIGEN), (M, N), ldC, alignedC),
               A=A, B=B, C=C, code=code)
    return code


class CodeGenerator(GemmTool):
  def __init__(self, operation_name: str,
               includes: List[str],
               cmd: str,
               arch,
               is_internal=False):
    super().__init__(operation_name, includes)
    self.cmd = cmd
    self._arch = arch
    self._is_internal = is_internal

  def is_internal(self):
    return self._is_internal


def _refusedUnderRule(arch, alignedA, alignedC):
  """Whether LIBXSMM is kept off a GEMM: under a device layout rule, wherever
  A or C is not aligned to the host's width.

  The rule pads the columns of a layout to less than the host's vectors, and
  LIBXSMM does not take such operands; PSpaMM and the generic code do, and
  the collection falls through to them. The flags are the host's
  (`gemm.Description` asks them of `Architecture.cpuAlignment`), so a sparse
  A, which is not taken to be aligned for the host, keeps LIBXSMM off too. A
  build without a rule refuses nothing here.
  """
  return getattr(arch, 'layoutRule', None) is not None and not (alignedA and alignedC)


class LIBXSMM_JIT(CodeGenerator):
  def __init__(self, arch, cmd: str = 'libxsmm_gemm_generator', threshold: int = 128):
    super().__init__('libxsmm_jit',
                     ['libxsmm.h'],
                     cmd,
                     arch,
                     is_internal=True)
    self._threshold = threshold
    self._arch = arch

  def preference(self, m, n, k, sparseA, sparseB, transA, transB, alpha, beta, alignedA, alignedC, datatypeA, datatypeB, datatypeC, target):
    if (m*n*k)**(1./3.) <= self._threshold:
      return Preference.HIGH
    return Preference.LOW

  def archSupported(self):
    supported_set = {'noarch', 'power9', 'power10', 'power11', 'rvv128', 'rvv256', 'rvv512', 'rvv1024', 'rvv2048', 'rvv4096', 'wsm', 'snb', 'hsw', 'skx', 'knc', 'knl', 'naples', 'rome', 'milan', 'bergamo', 'turin', "a64fx", "thunderx2t99", 'neon', 'sve128', 'sve256', 'sve512', 'apple-m1', "apple-m2", "apple-m3", "apple-m4", 'avx2-128', 'avx2-256', 'avx10-128', 'avx10-256', 'avx10-512'}
    return self._arch.host_name.lower() in supported_set

  def supported(self, m, n, k, sparseA, sparseB, transA, transB, alpha,
                beta, alignedA, alignedC, datatypeA, datatypeB, datatypeC, target):
    # Note:
    # Libxsmm falls back to blas for transA and more general alpha/beta
    # See e.g. here:
    # https://libxsmm.readthedocs.io/en/latest/libxsmm_qna/#what-is-a-small-matrix-multiplication
    # https://github.com/hfp/libxsmm/issues/396#issuecomment-674741063
    if _refusedUnderRule(self._arch, alignedA, alignedC):
      return False
    return self.archSupported() and sparseA.dense and sparseB.dense and (not transA) and alpha == 1.0 and beta in [0.0, 1.0] and target == 'cpu' and self._equalType(datatypeA, datatypeB, datatypeC) # TODO: no, there's more

class LIBXSMM(CodeGenerator):
  def __init__(self, arch, cmd: str = 'libxsmm_gemm_generator', threshold: int = 128):
    super().__init__('libxsmm', [], cmd, arch)
    self._threshold = threshold

  def archSupported(self):
    supported_set = {'noarch', 'wsm', 'snb', 'hsw', 'skx', 'knc', 'knl', 'naples', 'rome', 'milan', 'bergamo', 'turin', 'avx2-256', 'avx10-512'}
    return self._arch.host_name.lower() in supported_set

  def supported(self, m, n, k, sparseA, sparseB, transA, transB, alpha,
                beta, alignedA, alignedC, datatypeA, datatypeB, datatypeC, target):
    # The generator takes the pattern of a sparse operand as all of it, within
    # the rows of the GEMM: it rejects entries outside them, and could not
    # step over their values either.
    if sparseA.outside or sparseB.outside or sparseA.scattered or sparseB.scattered:
      return False
    if _refusedUnderRule(self._arch, alignedA, alignedC):
      return False
    return self.archSupported() and not (sparseA and sparseB) and (not transA and not transB) and alpha == 1.0 and beta in [0.0, 1.0] and target == 'cpu' and (self._equalType(datatypeA, datatypeB, datatypeC) or (self._equalType(datatypeA, datatypeB, datatypeC, (Datatype.I16,)) and not sparseA and not sparseB))

  def preference(self, m, n, k, sparseA, sparseB, transA, transB, alpha, beta, alignedA, alignedC, datatypeA, datatypeB, datatypeC, target):
    if sparseA:
      return Preference.LOW
    if sparseB:
      return Preference.MODERATE
    if (m*n*k)**(1./3.) <= self._threshold:
      return Preference.HIGH
    return Preference.LOW

class PSpaMM(CodeGenerator):
  def __init__(self, arch, cmd: str = 'pspamm-generator', threshold: int = 128):
    super().__init__('pspamm', [], cmd, arch)
    self._threshold = threshold

  def capabilities(self):
    """What the PSpaMM run as `cmd` supports beyond the GEMM itself, as it
    says (pspamm-generator --capabilities); nothing for one that does not."""
    from .codegen.gemm.gemmgen import pspammCapabilities
    return pspammCapabilities(self.cmd)

  def bakes(self, sparseA):
    """Whether a routine takes the values of the sparse A into its code: PSpaMM
    builds them in where it says it can, with --abake, and lays out A
    itself."""
    return not sparseA.dense and sparseA.constant and bool(self.capabilities().get('abake'))

  def masked(self, baked, sparseB, datatype):
    """The architectures on which a routine takes rows that fill a part of a
    vector even where there are no masks for whole kernels. For an A whose
    values it builds in (`baked`), PSpaMM has a kernel of its own (ELLPACK),
    for a dense B in single and double precision, whose loads and stores of the
    last rows are masked on AVX2 as well."""
    if not baked or sparseB or datatype not in [Datatype.F32, Datatype.F64]:
      return ()
    return tuple(self.capabilities().get('ellpack', ()))

  def tiled(self, baked, sparseB):
    """Whether PSpaMM has to be told to work through A in tiles: left to
    itself, it may take the kernel above for an A whose values it builds in
    (`baked`), and stops there where B is sparse as well."""
    return baked and sparseB and 'blocked' in self.capabilities().get('aformat', ())

  def anyRows(self):
    """Whether PSpaMM says that it takes any number of rows on all of its
    architectures, and operands that lie anywhere in memory. An older one does
    where it has masks, and with a kernel of its own (see `masked`)."""
    return bool(self.capabilities().get('anyrows'))

  def architecture(self, m, datatype, baked, sparseB, tile):
    """How PSpaMM calls the host for a product with `m` rows, or None where it
    cannot do one. It builds the values of A in (`baked`), or reads an A that
    is dense or whose entries come in `tile` rows, see `pspammArch`."""
    from .codegen.gemm.gemmgen import PSPAMM_PRECISIONS, pspammArch
    if datatype not in PSPAMM_PRECISIONS:
      return None
    arch = pspammArch(self._arch.host_name.lower(), None if self.anyRows() else m, datatype,
                      self.masked(baked, sparseB, datatype), tile)
    precisions = self.capabilities().get('precisions')
    if arch is None or precisions is None:
      return arch
    # PSpaMM lists them without the width of the vectors
    known = precisions.get(arch.rstrip('0123456789'), ())
    return arch if PSPAMM_PRECISIONS[datatype].lower() in known else None

  def tiny(self, m, n, k, datatype):
    """Whether the loops that yateto writes itself are as fast as a call of
    PSpaMM's routine. They are for up to six steps, unless a column takes more
    than ten registers, as the compiler joins them with what comes before and
    after them. And they are for up to 36 steps if a column fills one register,
    or a half or less of it. You may override this function for a compiler or
    a host where that is different."""
    from .codegen.gemm.gemmgen import pspammVectors
    (_, register), *_ = pspammVectors(self._arch.host_name.lower())[0]
    column = m * datatype.size()
    one = m & (m - 1) == 0 and column <= register
    return n * k <= 6 and column <= 10 * register or one and n * k <= 36

  def archSupported(self):
    supported_set = {'rvv128', 'rvv256', 'rvv512', 'rvv1024', 'rvv2048', 'rvv4096', 'thunderx2t99', 'knl', 'skx', 'a64fx', 'hsw', 'naples', 'rome', 'milan', 'bergamo', 'turin', 'neon', 'sve128', 'sve256', 'sve512', 'sve1024', 'sve2048', 'apple-m1', 'apple-m2', "apple-m3", "apple-m4", 'avx2-128', 'avx2-256', 'avx10-128', 'avx10-256', 'avx10-512', 'lsx', 'lasx'}
    return self._arch.host_name.lower() in supported_set

  def supported(self, m, n, k, sparseA, sparseB, transA, transB, alpha,
                beta, alignedA, alignedC, datatypeA, datatypeB, datatypeC, target):
    if target != 'cpu' or not self.archSupported() or not (datatypeA == datatypeB == datatypeC):
      return False
    if self.anyRows() and self.tiny(m, n, k, datatypeC):
      return False
    baked = self.bakes(sparseA)
    # NOTE: PSpaMM vectorizes over rows of A: it needs whole vectors of a sparse
    # A, and move_register_block() raises NotImplementedError otherwise, but for
    # an A whose values it builds in, which it lays out itself.
    tile = None if sparseA.dense or baked else sparseA.blockShape[0]
    if self.architecture(m, datatypeC, baked, not sparseB.dense, tile) is None:
      return False
    # NOTE: PSpaMM 0.3.0+ supports SIMD-aligned block sparsity in A (which is currently covered by sparseA + alignedA)
    # also, it supports for AVX512/10 and SVE unaligned matmuls in 0.3.1
    noAlign = self.anyRows() or self._arch.host_name.lower() in {'thunderx2t99', 'knl', 'skx', 'a64fx', 'bergamo', 'turin', 'sve128', 'sve256', 'sve512', 'sve1024', 'sve2048', 'avx10-128', 'avx10-256', 'avx10-512'}
    # it finds the values of a sparse operand that it reads by counting
    if sparseB.scattered or (sparseA.scattered and not baked):
      return False
    alignment = (not sparseA.dense) and (alignedA or baked) \
             or sparseA.dense and (noAlign or alignedA)
    transposition = not transA and (not transB or bool(self.capabilities().get('btranspose')))
    return (alignedC or noAlign) and alignment and transposition

  def preference(self, m, n, k, sparseA, sparseB, transA, transB, alpha, beta, alignedA, alignedC, datatypeA, datatypeB, datatypeC, target):
    if sparseB:
      return Preference.HIGH
    if sparseA and (alignedA or self.bakes(sparseA)):
      return Preference.HIGH
    if (m*n*k)**(1./3.) <= self._threshold:
      return Preference.HIGH
    return Preference.LOW

  """ You may choose application-specific block-size parameters by overriding this function.
      Return empty dict for automatic block-size.
      Add entries bm,bn,bk to set specific block-sizes.
  """
  def blockSize(self, m, n, k):
    return dict()


class GemmForge(CodeGenerator):
  def __init__(self, arch, threshold: int = 256):
    super().__init__('', ['gemmforge_aux.h'], '', arch)
    self._threshold = threshold

  def archSupported(self):
    return self._arch.backend.lower() in {'cuda', 'hip', 'oneapi', 'acpp', 'hipsycl'}

  def supported(self, m, n, k, sparseA, sparseB, transA, transB, alpha,
                beta, alignedA, alignedC, datatypeA, datatypeB, datatypeC, target):
    return self.archSupported() and not (sparseA or sparseB) and target == 'gpu' and self._equalType(datatypeA, datatypeB, datatypeC)

  def preference(self, m, n, k, sparseA, sparseB, transA, transB, alpha, beta, alignedA, alignedC, datatypeA, datatypeB, datatypeC, target):
    if sparseA and sparseB:
      return Preference.LOWEST
    if not transA:
      return Preference.HIGHEST
    if m < 16:
      return Preference.LOWEST
    return Preference.HIGH

class tinytc(CodeGenerator):
  def __init__(self, arch):
    super().__init__('', [], '', arch)
    self._arch = arch

  def preference(self, m, n, k, sparseA, sparseB, transA, transB, alpha, beta, alignedA, alignedC, datatypeA, datatypeB, datatypeC, target):
    return Preference.HIGHEST

  def archSupported(self):
      return self._arch.backend.lower() in {'oneapi'}

  def supported(self, m, n, k, sparseA, sparseB, transA, transB, alpha,
                beta, alignedA, alignedC, datatypeA, datatypeB, datatypeC, target):
    return self.archSupported() and not (sparseA or sparseB) and alpha == 1.0 and beta in [0.0, 1.0] and target == 'gpu' and self._equalType(datatypeA, datatypeB, datatypeC) # TODO: really?


class GeneratorCollection(object):
  def __init__(self, gemmTools: List[GemmTool]):
    self.gemmTools = gemmTools
    #: The tools that have taken a product, in the order they first took one.
    #: An order and not a set because it reaches the generated file: the
    #: headers a tool asks for are written in it, and a set enumerates by
    #: hash, which is to say differently from one run to the next.
    self.selected = dict()

  def getGemmTool(self, m, n, k, sparseA, sparseB, transA, transB, alpha,
                  beta, alignedA, alignedC, datatypeA, datatypeB, datatypeC, target):
    tools = dict()
    for gemmTool in reversed(self.gemmTools):
      if gemmTool.supported(m, n, k, sparseA, sparseB, transA, transB, alpha,
                            beta, alignedA, alignedC, datatypeA, datatypeB, datatypeC, target):
        tools[gemmTool.preference(m, n, k, sparseA, sparseB, transA, transB, alpha, beta,
                                  alignedA, alignedC, datatypeA, datatypeB, datatypeC, target)] = gemmTool

    select = None
    if tools:
      select = max(tools.items(), key=operator.itemgetter(0))[1]

    if select:
      self.selected[select] = None

    return select

class DefaultGeneratorCollection(GeneratorCollection):
  def __init__(self, arch):
    super().__init__([])

    # CPU/GemmGen
    libxsmm = LIBXSMM(arch)
    libxsmm_jit = LIBXSMM_JIT(arch)
    pspamm = PSpaMM(arch)

    # CPU/BlasLike
    mkl = MKL(arch)
    blis = BLIS(arch)
    openblas = OpenBLAS(arch)
    eigen = Eigen(arch)

    # GPU
    forge = GemmForge(arch)

    # GPU/Intel
    ttc = tinytc(arch)

    order = [libxsmm_jit, libxsmm, pspamm, mkl, openblas, blis, eigen, forge, ttc]

    generators = [gen for gen in order if gen.archSupported()]

    self.gemmTools = generators
