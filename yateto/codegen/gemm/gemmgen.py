import contextlib
import functools
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
from abc import ABC
import numpy as np
from collections import namedtuple

from ..cache import RoutineGenerator, GpuRoutineGenerator, TinytcWriter
from .descriptor import GemmDescriptor
from ...gemm_configuration import BLASlike, CodeGenerator, GemmForge, tinytc
from ..common import BatchedOperationsAux, KernelAttributes, TinytcKernelArgument, TinytcScalarKernelArgument, TinytcWrapper, toTinyTCType, toTinyTCImmediate, immediateValue
from ..tiny_tensor_language import *
from ...type import AddressingMode, Datatype


# Optional modules
import importlib.util
gf_spec = importlib.util.find_spec('gemmforge')

class _ForgeFactor(str):
  """A scale factor gemmforge takes as an argument of the routine.

  gemmforge takes a factor it is not given the value of by the name of that
  argument, and it spells the name of the routine from the value -- which a
  name has none of. Zero stands in for it there; the digest gemmforge adds to
  the name still tells the routines apart.

  A negative factor is handed over this way as well: its value would spell a
  minus into the name of the routine, which no identifier has.
  """

  def __int__(self):
    return 0

class GemmGen(object):
  def __init__(self, arch, descr, gemm_cfg, attrs=None):
    self._arch = arch
    self._descr = descr
    self._gemm_cfg = gemm_cfg
    self._mode = gemm_cfg.operation_name
    self._attrs = attrs if attrs is not None else KernelAttributes()

  def _is_special(self, value, specials):
    result = 'generic'
    try:
      candidate = float(value)
      for special in specials:
        if abs(candidate - special) < 1e-10:
          result = special
          break
    except:
      pass
    result = str(result).replace('-', 'm').replace('.', 'd')
    return result

  def _alpha(self, alpha):
    specials = {-1,1} if self._mode == 'pspamm' else {1}
    return self._is_special(alpha, specials)

  def _beta(self, beta):
    return self._is_special(beta, {0,1})

  def describe(self, gemm, sppA, sppB, valuesA=None):
    """The identity of the routine this GEMM needs, as data."""
    return GemmDescriptor.create(self._gemm_cfg.operation_name, self._arch.name,
                                 gemm, sppA, sppB, valuesA)

  def _bakedA(self, d, m, k, sppA):
    """The pattern and the values of a sparse A that PSpaMM builds into its
    routine, or None where it reads A.

    The routine reads nothing of A then, so the entries the layout stores
    beyond the rows of the GEMM do not concern it; the others take their
    values from the tensor, by where they are in it.
    """
    if self._mode != 'pspamm' or not d.isACsc or d.transA \
       or not self._gemm_cfg.bakes(d.sparsityA):
      return None
    inside = [(r, c) for r, c in sppA if r < m.size()]
    values = [float(immediateValue(d.leftTerm, (r + m.start, c + k.start)))
              for r, c in inside]
    return inside, values

  def _offset(self, term, offset2, transpose):
    if transpose:
      # swaps elements of tuple if transpose
      offset2 = offset2[::-1]
    return term.memoryLayout.subtensorOffset(topLeftEntry=offset2)

  @staticmethod
  def _at(term, position):
    if position > 0:
      return '{} + {}'.format(term.name, position)
    return term.name

  def _pointer(self, term, offset2, transpose):
    return self._at(term, self._offset(term, offset2, transpose))

  def generate(self, cpp, routineCache):
    d = self._descr
    m, n, k = d.mnk()
    ldA = 0 if d.isACsc else d.leftTerm.memoryLayout.stridei(1)
    ldB = 0 if d.isBCsc else d.rightTerm.memoryLayout.stridei(1)
    ldC = d.result.memoryLayout.stridei(1)

    assert d.isACsc or (d.transA and (k,m) in d.leftTerm.memoryLayout) or (not d.transA and (m,k) in d.leftTerm.memoryLayout)
    assert d.isBCsc or (d.transB and (n,k) in d.rightTerm.memoryLayout) or (not d.transB and (k,n) in d.rightTerm.memoryLayout)
    assert (m,n) in d.result.memoryLayout

    sppA = None
    sppARows = None
    sppB = None
    sppBRows = None
    flops = 0
    if d.isACsc:
      sppA = d.leftTerm.memoryLayout.entries(m, k)
      sppARows = d.leftTerm.memoryLayout.shape()[0]
    rangesB = (n, k) if d.transB else (k, n)
    if d.isBCsc:
      sppB = d.rightTerm.memoryLayout.entries(*rangesB)
      sppBRows = d.rightTerm.memoryLayout.shape()[0]

      # where the entries of B lie along k, but for those that are not multiplied
      # (a column layout lists the entries in all rows, not just in those of the window)
      inB = [entry[1 if d.transB else 0] for entry in sppB if 0 <= entry[0] < rangesB[0].size()]

    if d.isACsc and d.isBCsc:
      # count the flops by splitting into outer products (i.e. partition by k)
      # for each outer product, we need to compute all-by-all nonzero entries for m and n
      # in essence: flops = 2 * sum(1 for ae in sppA for be in sppB if ae[1] == be[0]); then simplify this calculation

      mcount = np.bincount(np.array([kk for _,kk in sppA], dtype=int), minlength=k.size())
      ncount = np.bincount(np.array(inB, dtype=int), minlength=k.size())
      flops = 2 * int(np.dot(ncount, mcount))
    elif d.isACsc:
      flops = 2 * n.size() * len(sppA)
    elif d.isBCsc:
      flops = 2 * m.size() * len(inB)
    else:
      flops = 2 * m.size() * n.size() * k.size()

    if isinstance(self._gemm_cfg, BLASlike):
      ptr_a = self._pointer(term=d.leftTerm, offset2=(m.start, k.start), transpose=d.transA)
      ptr_b = self._pointer(term=d.rightTerm, offset2=(k.start, n.start), transpose=d.transB)
      ptr_c = self._pointer(term=d.result, offset2=(m.start, n.start), transpose=False)

      cpp(  self._gemm_cfg.call(d.transA,
                                d.transB,
                                m.size(), n.size(), k.size(),
                                d.alpha,
                                ptr_a, ldA,
                                ptr_b, ldB,
                                d.beta, ptr_c, ldC,
                                alignedA=d.alignedA,
                                alignedC=d.alignedC,
                                prefetchName=d.prefetchName,
                                datatypeA=d.leftTerm.datatype,
                                datatypeB=d.rightTerm.datatype,
                                datatypeC=d.result.datatype))
    elif isinstance(self._gemm_cfg, GemmForge):

      assert d.result.datatype == d.leftTerm.datatype
      assert d.result.datatype == d.rightTerm.datatype
      ctype = d.result.datatype.ctype()

      if gf_spec:
        import gemmforge as gf

        aux = BatchedOperationsAux()

        def matrix(term, ranges, transpose):
          bbox, region = aux.forge_region(term.memoryLayout, ranges, transpose)
          return gf.YatetoInterface.produce_dense_matrix(region,
                                                         bbox,
                                                         addressing=aux.forge_addressing(term),
                                                         transpose=transpose)

        matrix_a = matrix(d.leftTerm, (m, k), d.transA)
        matrix_b = matrix(d.rightTerm, (k, n), d.transB)
        matrix_c = matrix(d.result, (m, n), False)

        try:
          vm = gf.vm_factory(self._arch.name, self._arch.backend, fp_type=ctype)
          forge_generator = gf.GemmGenerator(vm)
          # a factor known only at run time, or a negative one, is an argument;
          # the call hands it over
          byArgument = not isinstance(d.alpha, (int, float)) or int(d.alpha) < 0
          alpha = _ForgeFactor('alpha') if byArgument else float(d.alpha)
          forge_generator.set(d.transA, d.transB, matrix_a, matrix_b, matrix_c, alpha, d.beta)
          routine_name = forge_generator.get_base_name()

          args = [aux.deduce_ptr_arg(d.leftTerm, as_const=True),
                  aux.deduce_offset_arg(d.leftTerm),
                  aux.deduce_ptr_arg(d.rightTerm, as_const=True),
                  aux.deduce_offset_arg(d.rightTerm),
                  aux.deduce_ptr_arg(d.result, as_const=False),
                  aux.deduce_offset_arg(d.result),
                  BatchedOperationsAux.NUM_ELEMENTS_NAME,
                  BatchedOperationsAux.flags_arg(self._attrs),
                  BatchedOperationsAux.STREAM_PTR_NAME]
          args_str = ', '.join(args)

          if byArgument:
            args_str = f'{d.alpha}, {args_str}'

          cpp(f'{routine_name}({args_str});')

          routineCache.addRoutine(routine_name, GemmForgeWriter(forge_generator, vm.get_headers()))

        except gf.GenerationError as err:
          print(f'ERROR from GemmForge: {err}')
          raise err
      else:
        raise RuntimeError('gemmforge module is not found. You can install it with pip3. '
                           'e.g., pip3 install gemmforge')
    elif isinstance(self._gemm_cfg, tinytc):
      aux = BatchedOperationsAux()
      gemm = {
        'M':            m.size(),
        'N':            n.size(),
        'K':            k.size(),
        'LDA':          ldA,
        'addrA':        aux.classicAddressing(d.leftTerm, 'tinytc'),
        'distA':        d.leftTerm.memoryLayout.requiredReals(),
        'LDB':          ldB,
        'addrB':        aux.classicAddressing(d.rightTerm, 'tinytc'),
        'distB':        d.rightTerm.memoryLayout.requiredReals(),
        'LDC':          ldC,
        'addrC':        aux.classicAddressing(d.result, 'tinytc'),
        'distC':        d.result.memoryLayout.requiredReals(),
        'alpha':        self._alpha(d.alpha),
        'beta':         self._beta(d.beta),
        'transA':       d.transA,
        'transB':       d.transB,
        'datatypeA':    d.leftTerm.datatype,
        'datatypeB':    d.rightTerm.datatype,
        'datatypeC':    d.result.datatype,
      }

      kernel = tinytcGemmGen(self._arch, gemm)

      def call_arg(name, term, modified, offset):
          return TinytcKernelArgument(name, term.datatype, term.name, term.is_compute_constant, term.is_temporary, modified, offset)
      offset_a = self._offset(term=d.leftTerm, offset2=(m.start, k.start), transpose=d.transA)
      offset_b = self._offset(term=d.rightTerm, offset2=(k.start, n.start), transpose=d.transB)
      offset_c = self._offset(term=d.result, offset2=(m.start, n.start), transpose=False)
      args = [TinytcScalarKernelArgument('alpha', d.result.datatype, str(gemm['alpha'])),
              call_arg('A', d.leftTerm, False, offset_a),
              call_arg('B', d.rightTerm, False, offset_b),
              call_arg('C', d.result, True, offset_c)]
      routine_name = 'tinytc_wrapper_{datatypeA}_{datatypeB}_{datatypeC}_m{M}_n{N}_k{K}_ldA{LDA}_{addrA}_{distA}_ldB{LDB}_{addrB}_{distB}_ldC{LDC}_{addrC}_{distC}_alpha{alpha}_beta{beta}_tA{transA}_tB{transB}'.format(**gemm)
      wrapper = TinytcWrapper(kernel, args, routine_name)

      cpp(wrapper.call())
      prototype = wrapper.prototype()
      routineCache.addRoutine(prototype, TinytcWriter(prototype, wrapper.definition()))
    else:
      gemm = {
        'M':            m.size(),
        'N':            n.size(),
        'K':            k.size(),
        'LDA':          ldA,
        'LDB':          ldB,
        'LDC':          ldC,
        'alpha':        self._alpha(d.alpha),
        'beta':         self._beta(d.beta),
        'alignedA':     int(d.alignedA),
        'alignedC':     int(d.alignedC),
        'prefetch':     'BL2viaC' if self._arch.enablePrefetch and d.prefetchName is not None else 'nopf',
        'transA': d.transA,
        'transB': d.transB,
        'datatypeA': d.leftTerm.datatype,
        'datatypeB': d.rightTerm.datatype,
        'datatypeC': d.result.datatype,
      }

      # A routine finds the values of a sparse operand by counting them, column by
      # column, from the first one of the window on -- but for an A whose values
      # it has built in, of which it reads nothing.
      valuesA = None
      baked = self._bakedA(d, m, k, sppA)
      if baked is not None:
        sppA, valuesA = baked
        pointerA = d.leftTerm.name
      elif sppA is not None:
        firstA, sppA = d.leftTerm.memoryLayout.countedEntries(m, k)
        pointerA = self._at(d.leftTerm, firstA)
      else:
        pointerA = self._pointer(d.leftTerm, (m.start, k.start), d.transA)
      if sppB is not None:
        firstB, sppB = d.rightTerm.memoryLayout.countedEntries(*rangesB)
        pointerB = self._at(d.rightTerm, firstB)
      else:
        pointerB = self._pointer(d.rightTerm, (k.start, n.start), d.transB)
      pointerC = self._pointer(d.result, (m.start, n.start), False)

      routineName = self.describe(gemm, sppA, sppB, valuesA).routineName()

      if self._mode == 'pspamm':
        cpp( '{}({}, {}, {}, {}, {}, {});'.format(
          routineName,
          pointerA,
          pointerB,
          pointerC,
          str(d.alpha),
          str(d.beta),
          d.prefetchName if d.prefetchName is not None else 'nullptr'
        ))
      elif gemm['prefetch'] != 'nopf' or self._gemm_cfg.is_internal():
        cpp( '{}({}, {}, {}, nullptr, {}, nullptr);'.format(
          routineName,
          pointerA,
          pointerB,
          pointerC,
          d.prefetchName if d.prefetchName is not None else 'nullptr'
        ))
      else:
        cpp( '{}({}, {}, {});'.format(
          routineName,
          pointerA,
          pointerB,
          pointerC
        ))

      if self._gemm_cfg.is_internal():
        routineCache.addRoutine(routineName, LibxsmmGemmGen(
          self._arch, gemm, sppA, sppARows, sppB, sppBRows, self._gemm_cfg))
      else:
        tileA = d.sparsityA.blockShape[0] if sppA is not None and valuesA is None else None
        routineCache.addRoutine(routineName, ExecuteGemmGen(
          self._arch, gemm, sppA, sppARows, sppB, sppBRows, self._gemm_cfg, valuesA, tileA))

    return flops

def _isSameInterpreter(a, b):
  """Whether two paths name one interpreter in one environment.

  An interpreter has several names in its directory: the script of PSpaMM may
  ask for python3 where CMake has found python3.12. The directory has to be the
  same, though, since a virtual environment links to the interpreter it was
  made from, and is an environment of its own.
  """
  directories = {os.path.realpath(os.path.dirname(os.path.abspath(path))) for path in (a, b)}
  return len(directories) == 1 and os.path.realpath(a) == os.path.realpath(b)

@functools.lru_cache(maxsize=None)
def _pspammInProcess(cmd):
  """Runs the command line of PSpaMM in this process, if the program `cmd`
  is that command line run by the interpreter running this code; None if not.

  The program PSpaMM installs is a script that runs the command line of its
  package. Started by this interpreter, in this environment, it imports what
  an import here imports, so the command line run here writes the routine the
  program writes -- without starting an interpreter and importing the
  dependencies of PSpaMM anew for every routine, which is most of the time a
  routine takes.
  """
  path = shutil.which(cmd)
  if path is None:
    return None
  try:
    with open(path, 'rb') as file:
      shebang, _, script = file.read(1 << 16).partition(b'\n')
  except OSError:
    return None
  if not shebang.startswith(b'#!') or b'from pypspamm.cli import main' not in script:
    return None
  interpreter = shebang[2:].decode(errors='replace').split()
  if len(interpreter) == 2 and os.path.basename(interpreter[0]) == 'env':
    interpreter = [shutil.which(interpreter[1]) or interpreter[1]]
  if len(interpreter) != 1 or not _isSameInterpreter(interpreter[0], sys.executable):
    return None
  try:
    import pypspamm.cli
  except ImportError:
    return None
  # PSpaMM says whether its command line may run in one process any number of
  # times. One that does not say so numbers the loops it writes through the life
  # of its process, and a run of the program starts from zero. So does every
  # routine here, which keeps its code the code the program writes, whatever
  # came before it.
  numbered = None
  if not getattr(pypspamm.cli, 'capabilities', dict)().get('inprocess'):
    try:
      from pypspamm.codegen.forms import Loop as numbered
    except ImportError:
      return None
    if not isinstance(getattr(numbered, '_labels', None), list):
      return None

  def run(cmd, argList):
    if numbered is not None:
      numbered._labels.clear()
    output = io.StringIO()
    argv = sys.argv
    sys.argv = argList
    error = None
    try:
      with contextlib.redirect_stdout(output), contextlib.redirect_stderr(output):
        # the program exits with what the command line returns
        status = pypspamm.cli.main()
    except SystemExit as stop:
      status = stop.code
    except Exception as exception:
      status, error = 1, exception
    finally:
      sys.argv = argv
    if status not in (None, 0):
      raise RuntimeError(f"""GEMM code generator "{cmd}" failed (run in-process). Thus, the kernel generation may be incomplete.
Given command: {' '.join(argList)}
Output: {output.getvalue()}""") from error
    return output.getvalue()
  return run

@functools.lru_cache(maxsize=None)
def pspammCapabilities(cmd):
  """What the PSpaMM run as `cmd` supports beyond the GEMM itself, as its
  --capabilities says, in this process where it can run here; nothing for a
  PSpaMM that does not say, or that is not there."""
  argList = [cmd, '--capabilities']
  inProcess = _pspammInProcess(cmd)
  if inProcess is not None:
    try:
      output = inProcess(cmd, argList)
    except RuntimeError:
      return {}
  else:
    try:
      result = subprocess.run(argList, capture_output=True, text=True)
    except OSError:
      return {}
    if result.returncode != 0:
      return {}
    output = result.stdout
  try:
    capabilities = json.loads(output)
  except ValueError:
    return {}
  return capabilities if isinstance(capabilities, dict) else {}

def pspammVectors(host, masked=()):
  """What PSpaMM calls the architecture `host`, by the vectors that it may take
  there, the longest ones first, as pairs of a name and a number of bytes; and
  whether the kernels mask a vector that the last rows do not fill. For
  `masked`, see `pspammArch`."""
  if host in ['hsw', 'naples', 'rome', 'milan', 'avx2-256']:
    # names are Zen1, Zen2, Zen3, respectively
    # no explicit support for these archs yet, but they have the same instruction sets (AVX2+FMA3) that HSW also needs
    return [('hsw', 32), ('hsw128', 16)], 'hsw' in masked
  if host == 'avx2-128':
    return [('hsw128', 16)], 'hsw' in masked
  if host == 'lasx':
    return [('lasx', 32), ('lsx', 16)], False
  if host == 'lsx':
    return [('lsx', 16)], False
  if host in ['thunderx2t99', 'neon'] or host.startswith('apple-m'):
    return [('arm', 16)], False
  if host == 'a64fx':
    return [('arm_sve512', 64)], True
  if host.startswith('sve'):
    return [(f'arm_{host}', int(host[3:]) // 8)], True # TODO(David): rename to sveLEN only
  if host in ['bergamo', 'turin']:
    return [('skx', 64)], True
  if host.startswith('avx10'):
    return [('knl' + host[6:], int(host[6:]) // 8)], True
  if host.startswith('rvv'):
    return [(host, int(host[3:]) // 8)], True
  return [(host, 64)], True # knl, skx

def pspammArch(host, rows, datatype, masked=(), tile=None):
  """How PSpaMM calls the architecture `host` for a product with `rows` rows of
  `datatype`, or None where it cannot do one.

  Without masks, PSpaMM only takes whole vectors of rows. The rows fill those of
  the host, unless the build aligns to less: with two fused simulations in
  double precision, say, whose rows are the simulations. AVX2 and LASX have
  vectors of half the width as well, and the widest ones that fit are taken.

  `masked` lists the architectures (hsw for AVX2) on which the routine of this
  product takes any number of rows all the same, see `PSpaMM.masked`. Where all
  do, `rows` is None.

  Of a sparse A, a routine reads whole vectors: `tile` is the number of rows, a
  power of two, that the pattern of A has all entries of or none, in every
  column (`Sparsity.blockShape`). None stands for an A that is dense, or that
  the routine does not read.
  """
  vectors, masks = pspammVectors(host, masked)
  size = datatype.size()
  for name, vector in vectors:
    if (masks or rows is None or rows * size % vector == 0) and (tile is None or tile * size >= vector):
      return name
  return None

#: What PSpaMM calls the datatypes that it has kernels for on some architecture.
PSPAMM_PRECISIONS = {
  Datatype.BF16: 'BF16',
  Datatype.F16: 'H',
  Datatype.F32: 'S',
  Datatype.F64: 'D',
}

class ExecuteGemmGen(RoutineGenerator):
  def __init__(self, arch, gemmDescr, sppA, sppARows, sppB, sppBRows, gemm_cfg, valuesA=None, tileA=None):
    """valuesA, by the entries of sppA, are the values of a sparse A for the
    generator to build into the routine (PSpaMM's --abake); None where the
    routine reads A. tileA is the number of rows in which the entries of a
    sparse A come that it reads, see `pspammArch`."""
    self._arch = arch
    self._gemmDescr = gemmDescr
    self._sppA = sppA
    self._sppARows = sppARows
    self._sppB = sppB
    self._sppBRows = sppBRows
    self._valuesA = None if valuesA is None else [float(value) for value in valuesA]
    self._mode = gemm_cfg.operation_name
    self._cmd = gemm_cfg.cmd
    self._blockSize = gemm_cfg.blockSize(gemmDescr['M'], gemmDescr['N'], gemmDescr['K']) if hasattr(gemm_cfg, 'blockSize') else dict()
    self._pspammArch = None
    if hasattr(gemm_cfg, 'architecture'):
      self._pspammArch = gemm_cfg.architecture(gemmDescr['M'], gemmDescr['datatypeC'], valuesA is not None, sppB is not None, tileA)
    self._tiled = gemm_cfg.tiled(valuesA is not None, sppB is not None) if hasattr(gemm_cfg, 'tiled') else False

  def __eq__(self, other):
    return self._arch == other._arch and \
           self._gemmDescr == other._gemmDescr and \
           self._sppA == other._sppA and \
           self._sppB == other._sppB and \
           self._valuesA == other._valuesA

  def identity(self):
    """What `__eq__` compares -- the architecture, the GEMM, the sparsity
    patterns of its operands and the values built in -- as a digest that is
    the same in every process."""
    def pattern(spp):
      return None if spp is None else [[int(i) for i in entry] for entry in spp]
    described = [self._arch.name, self._arch.host_name,
                 sorted([key, str(value)] for key, value in self._gemmDescr.items()),
                 pattern(self._sppA), pattern(self._sppB)]
    if self._valuesA is not None:
      described.append([repr(value) for value in self._valuesA])
    return hashlib.sha256(json.dumps(described).encode()).hexdigest()

  def header(self, cpp):
    with cpp.PPIfndef('NDEBUG'):
      cpp('extern long long libxsmm_num_total_flops;')
      cpp('extern long long pspamm_num_total_flops;')
    with cpp.PPIf('defined( __SSE3__) || defined(__MIC__)'):
      cpp.includeSys('immintrin.h')

  def _callGenerator(self, argList):
    strcmd = [str(arg) for arg in argList]
    inProcess = _pspammInProcess(self._cmd) if self._mode == 'pspamm' else None
    if inProcess is not None:
      inProcess(self._cmd, strcmd)
      return
    try:
      result = subprocess.run(strcmd, capture_output=True, text=True)
    except OSError:
      raise RuntimeError(f'GEMM code generator executable "{self._cmd}" not found. (Make sure to add the folder containing the executable to your PATH environment variable.)')
    if result.returncode != 0:
      raise RuntimeError(f"""GEMM code generator executable "{self._cmd}" failed. Thus, the kernel generation may be incomplete.
Given command: {' '.join(strcmd)}
Stdout: {result.stdout}
Stderr: {result.stderr}""")

  def __call__(self, routineName, fileName):
    cpu_arch = self._arch.host_name

    assert self._gemmDescr['datatypeC'] == self._gemmDescr['datatypeA']
    assert self._gemmDescr['datatypeC'] == self._gemmDescr['datatypeB']

    if self._mode == 'pspamm':
      precision = PSPAMM_PRECISIONS[self._gemmDescr['datatypeC']]

      assert self._pspammArch is not None, 'PSpaMM.supported tells which products it can do'
      argList = [
        self._cmd,
        self._gemmDescr['M'],
        self._gemmDescr['N'],
        self._gemmDescr['K'],
        self._gemmDescr['LDA'],
        self._gemmDescr['LDB'],
        self._gemmDescr['LDC'],
        self._gemmDescr['alpha'],
        self._gemmDescr['beta'],
        '--arch',
        self._pspammArch,
        '--output_funcname',
        routineName,
        '--output_filename',
        fileName,
        '--precision',
        precision
      ]
      if self._gemmDescr['prefetch'] != 'nopf':
        argList.extend(['--prefetching', self._gemmDescr['prefetch']])
      if self._gemmDescr['transA']:
        argList.extend(['--atranspose', 'true'])
      if self._gemmDescr['transB']:
        argList.append('--btranspose')
      for key, val in self._blockSize.items():
        argList.extend(['--' + key, val])
    else:
      assert self._gemmDescr['datatypeC'] in [Datatype.I16, Datatype.F32, Datatype.F64]

      precision = {
        Datatype.I16: 'I16',
        Datatype.F32: 'SP',
        Datatype.F64: 'DP'
      }[self._gemmDescr['datatypeC']]

      libxsmm_arch = cpu_arch
      if cpu_arch in ['naples', 'rome', 'milan', 'avx2-256']:
        # names are Zen1, Zen2, Zen3, respectively
        # no explicit support for these archs yet, but they have the same instruction sets (AVX2+FMA3) that HSW also needs
        libxsmm_arch = 'hsw'
      elif cpu_arch in ['bergamo', 'turin', 'avx10-512']:
        libxsmm_arch = 'skx'
      argList = [
        self._cmd,
        'dense',
        fileName,
        routineName,
        self._gemmDescr['M'],
        self._gemmDescr['N'],
        self._gemmDescr['K'],
        self._gemmDescr['LDA'],
        self._gemmDescr['LDB'],
        self._gemmDescr['LDC'],
        self._gemmDescr['alpha'],
        self._gemmDescr['beta'],
        self._gemmDescr['alignedA'],
        self._gemmDescr['alignedC'],
        libxsmm_arch, # libxsmm has no support for rome, hsw works well in practice
        self._gemmDescr['prefetch'],
        precision
      ]
    class SparsityWrapper:
      def __init__(self, shape, spp, values=None):
        self._shape = shape
        self._spp = spp
        # the pattern alone, unless the generator builds the values in: one
        # that reads them would take an entry of value zero for none
        self._values = values
        self._temp = None

      def __enter__(self):
        if self._spp is not None:
          # The generator opens the file by its name. Windows lets no other process
          # open it while it is open here, so it is closed before the generator
          # runs, and removed on exit.
          self._temp = tempfile.NamedTemporaryFile(delete=False)
          try:
            with self._temp:
              self._temp.write('%%MatrixMarket matrix coordinate real general\n'.encode())
              self._temp.write('%\n'.encode())
              self._temp.write('{} {} {}\n'.format(self._shape[0], self._shape[1], len(self._spp)).encode())
              values = self._values if self._values is not None else [1.0] * len(self._spp)
              for (r,c), value in zip(self._spp, values):
                self._temp.write('{} {} {!r}\n'.format(r+1,c+1,value).encode())
          except BaseException:
            os.remove(self._temp.name)
            raise
          return self._temp.name
        return None

      def __exit__(self, exc_type, exc_val, exc_tb):
        if self._spp is not None:
          os.remove(self._temp.name)

    def rows(least, spp):
      # a pattern may have entries below the rows of the GEMM: values between
      # those that the routine reads
      return max([least] + [row + 1 for row, _ in spp or []])

    # the pattern of a transposed B is the one that is stored
    columnsB = self._gemmDescr['K' if self._gemmDescr['transB'] else 'N']
    with SparsityWrapper((rows(self._gemmDescr['M'], self._sppA), self._gemmDescr['K']), self._sppA, self._valuesA) as afile:
      with SparsityWrapper((rows(self._sppBRows if self._mode=='pspamm' else self._gemmDescr['K'], self._sppB), columnsB), self._sppB) as bfile:
        if self._mode == 'libxsmm':
          assert afile is None or bfile is None
          if afile is not None:
            argList[1] = 'sparse'
            argList.append(afile)
          if bfile is not None:
            argList[1] = 'sparse'
            argList.append(bfile)
        if self._mode == 'pspamm':
          if afile is not None:
            argList.extend(['--amtx_filename', afile])
            if self._valuesA is not None:
              argList.append('--abake')
              if self._tiled:
                argList.extend(['--aformat', 'blocked'])
          if bfile is not None:
            # actually bmtx_filename
            # take mtx_filename (alias) instead for backwards compatibility
            argList.extend(['--mtx_filename', bfile])
        self._callGenerator(argList)

    if self._mode == 'pspamm':
      return 'void {name}(const {atype}* A, const {btype}* B, {ctype}* C, {ctype} alpha, {ctype} beta, const {ctype}* prefetch);'.format(name=routineName,
        atype=self._gemmDescr['datatypeA'].ctype(),
        btype=self._gemmDescr['datatypeB'].ctype(),
        ctype=self._gemmDescr['datatypeC'].ctype(),
        )

    # LIBXSMM header
    datatype = self._gemmDescr['datatypeC'].ctype()
    if self._gemmDescr['prefetch'] == 'nopf':
      return 'void {name}(const {type}* A, const {type}* B, {type}* C);'.format(name=routineName, type=datatype)
    else:
      return 'void {name}(const {type}* A, const {type}* B, {type}* C, const {type}* A_prefetch, const {type}* B_prefetch, const {type}* C_prefetch);'.format(name=routineName, type=datatype)

class GemmForgeWriter(GpuRoutineGenerator):
  def __init__(self, forge_generator, headers):
    self._generator = forge_generator
    self._basename = forge_generator.get_base_name()
    self._headers = headers

  def __eq__(self, other):
    if isinstance(other, GemmForgeWriter):
      return self._basename == other._basename
    else:
      return False

  def header(self, cpp):
    cpp.includes(self._headers)

  def __call__(self, routineName, fileName):
    self._generator.generate()
    declaration = self._generator.get_launcher_header()
    launcher = self._generator.get_launcher()
    kernel = self._generator.get_kernel()

    with open(fileName, "a") as file:
      file.write(kernel)
      file.write(launcher)

    return declaration


class LibxsmmGemmGen(ExecuteGemmGen):
  def __init__(self,
               arch,
               gemm_descr,
               sppA, sppARows, sppB, sppBRows,
               gemm_cfg):
    super().__init__(arch, gemm_descr, sppA, sppARows, sppB, sppBRows, gemm_cfg)

  def header(self, cpp):
    super().header(cpp)
    cpp.include('libxsmm.h')

  def _kernel(self, routine_name):
    M = self._gemmDescr['M']
    N = self._gemmDescr['N']
    K = self._gemmDescr['K']
    ldA = self._gemmDescr['LDA']
    ldB = self._gemmDescr['LDB']
    ldC = self._gemmDescr['LDC']
    alpha = self._gemmDescr['alpha']
    beta = self._gemmDescr['beta']
    transA = self._gemmDescr['transA']
    transB = self._gemmDescr['transB']
    datatypeC = self._gemmDescr['datatypeC']

    flags = ["LIBXSMM_GEMM_FLAG_NONE"]
    if transA:
      flags += ['LIBXSMM_GEMM_FLAG_TRANS_A']
    if transB:
      flags += ['LIBXSMM_GEMM_FLAG_TRANS_B']

    # Note: Alignment is currently a bit buggy.
    # Enabling alignedC leads to wrong results currenty.
    # See:
    # https://github.com/SeisSol/yateto/issues/15
    #if self._gemmDescr['alignedA']:
    #flags += ["LIBXSMM_GEMM_FLAG_ALIGN_A"]
    #if self._gemmDescr['alignedC']:
    #flags += ["LIBXSMM_GEMM_FLAG_ALIGN_C"]
    libxsmm_flag_str = " | ".join(flags)

    # broken: "LIBXSMM_GEMM_PREFETCH_NONE" if not self._arch.enablePrefetch else "LIBXSMM_GEMM_PREFETCH_BL2_VIA_C"
    prefetch_flag = "LIBXSMM_GEMM_PREFETCH_NONE"

    kernel_var_name = f'{routine_name}_var'
    return """
static auto {kernel_var_name} = libxsmm_mmfunction<{prec}>(
  {flag}, // flag
  {M}, // M
  {N}, // N
  {K}, // K
  {ldA}, // lda
  {ldB}, // ldb
  {ldC}, // ldc
  {alpha}, // alpha
  {beta}, // beta
  {prefetch_flag} // prefetch
);
""".format(kernel_var_name=kernel_var_name,
           prec=datatypeC.ctype(), M=M, N=N, K=K,
           ldA=ldA, ldB=ldB, ldC=ldC,
           alpha=alpha, beta=beta,
           flag=libxsmm_flag_str,
           prefetch_flag=prefetch_flag,
 )

  def _call(self, routineName):
    # See: https://github.com/libxsmm/libxsmm/blob/180aae45a74731c3f8fb697b62dcb6c336c218ac/src/generator_gemm_common.c#L1971
    #flops=2*M*N*K
    M = self._gemmDescr['M']
    N = self._gemmDescr['N']
    K = self._gemmDescr['K']
    flops = 2 * M * N * K;
    return f"""
{{
    {routineName}_var(A, B, C, A_prefetch, B_prefetch, C_prefetch);
#ifndef NDEBUG
#ifdef _OPENMP
#pragma omp atomic
#endif
    libxsmm_num_total_flops += {flops}; // 2 * {M} * {N} * {K}
#endif
}}
"""

  def _functionSignature(self, routineName):
    datatypeC = self._gemmDescr['datatypeC'].ctype()
    return 'void {routineName}(const {type}* A, const {type}* B, {type}* C, const {type}* A_prefetch, const {type}* B_prefetch, const {type}* C_prefetch)'.format(routineName=routineName, type=datatypeC)

  def __call__(self, routineName, fileName):
    func_signature = self._functionSignature(routineName)
    with open(fileName, "a") as file:
      file.write(self._kernel(routineName))
      file.write(f"{func_signature}")
      file.write(self._call(routineName))
    return func_signature + ";"

def tinytcGemmGen(arch, gd):
  Operand = namedtuple('Operand', ['name', 'addr', 'rows', 'cols', 'ld', 'dist', 'datatype'])
  def scalar_type(op):
    return toTinyTCType(op.datatype)
  def data_type(op):
    scalar_ty = scalar_type(op)
    if op.addr == AddressingMode.INDIRECT:
      return GroupType(MemrefType(scalar_ty, (op.rows, op.cols), (1, op.ld)), DYNAMIC)
    elif op.addr == AddressingMode.STRIDED:
      return MemrefType(scalar_ty, (op.rows, op.cols, DYNAMIC), (1, op.ld, op.dist))
    elif op.addr == AddressingMode.DIRECT:
      return MemrefType(scalar_ty, (op.rows, op.cols), (1, op.ld))
    else:
      raise NameError(op.addr)
  def load_inst(op, batch, gid):
    zero = IntImmValue(IntegerType.index, 0)
    dyn = IntImmValue(IntegerType.index, DYNAMIC)
    if op.addr == AddressingMode.INDIRECT:
      return LoadInst(batch, [gid])
    elif op.addr == AddressingMode.STRIDED:
      return SubviewInst(batch, [zero,zero,gid], [dyn,dyn,None])
    elif op.addr == AddressingMode.DIRECT:
      return SubviewInst(batch, [zero,zero], [dyn,dyn])
    else:
      raise NameError(op.addr)

  opA = Operand('A', gd['addrA'], gd['M'], gd['K'], gd['LDA'], gd['distA'], gd['datatypeA'])
  opB = Operand('B', gd['addrB'], gd['K'], gd['N'], gd['LDB'], gd['distB'], gd['datatypeB'])
  opC = Operand('C', gd['addrC'], gd['M'], gd['N'], gd['LDC'], gd['distC'], gd['datatypeC'])

  T = lambda x: Transpose.t if x else Transpose.n
  tA = T(gd['transA'])
  tB = T(gd['transB'])

  alpha = LocalValue(scalar_type(opC), 'alpha')
  Abatch = LocalValue(data_type(opA), 'Abatch')
  Bbatch = LocalValue(data_type(opB), 'Bbatch')
  Cbatch = LocalValue(data_type(opC), 'Cbatch')
  kernel = Function('gemm', [alpha, Abatch, Bbatch, Cbatch], None)
  bb = RegionBuilder()
  gid = bb.add(GroupIdInst())
  A = bb.add(load_inst(opA, Abatch, gid))
  B = bb.add(load_inst(opB, Bbatch, gid))
  C = bb.add(load_inst(opC, Cbatch, gid))
  beta = bb.add(ConstantInst(toTinyTCImmediate(opC.datatype, gd['beta'])))
  bb.add(GemmInst(tA, tB, alpha, A, B, beta, C))
  kernel.body = bb.get_product()
  AssignIdentifiers().visit(kernel)

  return kernel
