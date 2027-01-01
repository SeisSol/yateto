import collections
import copy
import itertools
import re
import os
from functools import wraps
from yateto import Tensor
from .ast.cost import BoundingBoxCostEstimator
from .ast.node import Node
from .ast.visitor import ComputeOptimalFlopCount, FindIndexPermutations, FindPrefetchCapabilities, ListTensors, UseDeviceLayouts
from .ast.transformer import *
from .codegen.cache import *
from .codegen.datacache import DataCache
from .codegen.common import KernelAttributes
from .codegen.conditional import ConditionalCount
from .codegen.factory import ExportFactory
from .codegen.code import Cpp
from .codegen.test_framework import *
from .codegen.visitor import *
from .controlflow.visitor import AST2ControlFlow
from .controlflow.reuse import ReuseComputations
from .controlflow.transformer import *
from .controlflow.verify import verify
from .controlflow.visitor import ScalarsSet
from .gemm_configuration import GeneratorCollection, DefaultGeneratorCollection, BLASlike
from typing import List
from io import StringIO


class Kernel(object):
  BASE_NAME = r'[a-zA-Z]\w*'
  VALID_NAME = r'^{}$'.format(BASE_NAME)
  VALID_TARGETS = ['cpu', 'gpu']

  def __init__(self, name, ast, prefetch=None, namespace=None, target='cpu',
               attrs=None):
    self.name = name
    # The passes from prepareUntilUnitTest on rewrite the AST in place, and a
    # LoopOverGEMM fixes its transposition flags against the index order its
    # operands have when it is built. Statements handed to several kernels --
    # once per target, say -- would be optimized once per kernel, and a later
    # kernel would permute the operands of GEMMs an earlier one has built,
    # leaving flags, index orders and layouts that disagree. So each kernel
    # works on its own copy; IndexedTensor.__deepcopy__ keeps the tensors.
    asts = ast if isinstance(ast, list) else [ast]
    self.ast = [copy.deepcopy(a) for a in asts]
    self._prefetch = None
    if prefetch is not None:
      if isinstance(prefetch, Tensor):
        self._prefetch = [prefetch]
      elif isinstance(prefetch, list) and all([isinstance(p, Tensor) for p in prefetch]):
        self._prefetch = prefetch
      else:
        raise ValueError('Prefetch must either be a Tensor (without indices) or a list of Tensors.')
    if namespace is None:
      self.namespace = ''
    else:
      self.namespace = namespace

    if not target in self.VALID_TARGETS:
      raise ValueError(f'target platform is incorrect. '
                       f'Given: {target}. Allowed: {", ".join(self.VALID_TARGETS)}')
    self.target = target

    #: Per-kernel switches that change the generated interface; see
    #: KernelAttributes. Validated here so a typo is reported against the
    #: `add` call that made it, not against generated C++ much later.
    self.attrs = KernelAttributes(attrs)
    self.checkViews(name, self.target, self._prefetch is not None, self.attrs)

    self.cfg = None
    self.nonZeroFlops = -1
    #: The same count by the conditions its statements are under.
    self.guardedFlops = None
    #: Per graph pass, how often it rewrote something.
    self.rewrites = collections.Counter()

  @classmethod
  def isValidName(cls, name):
    return re.match(cls.VALID_NAME, name) is not None

  @staticmethod
  def checkViews(name, target, prefetches, attrs):
    """Refuses views as operands of a kernel that cannot take them."""
    if attrs.runtimeOperands and target != 'cpu':
      raise ValueError('{} is to take its operands as views, which only a kernel on the host '
                       'can: its target is {}.'.format(name, target))
    if attrs.runtimeOperands and prefetches:
      raise ValueError('{} is to take its operands as views, and a view cannot say what to '
                       'prefetch.'.format(name))

  def prepareUntilUnitTest(self, arch):
    self.ast = [FoldAccumulate().visit(ast) for ast in self.ast]
    self.ast = [DeduceIndices().visit(ast) for ast in self.ast]
    dtd = SetDatatype(arch)
    for ast in self.ast:
      dtd.visit(ast)
    ast2cf = AST2ControlFlow(simpleMemoryLayout=True)
    for ast in self.ast:
      ast2cf.visit(ast)
    self.cfg = ast2cf.cfg()

  def prepareUntilCodeGen(self, cost_estimator, productsAsGemms: bool = False,
                          deviceLayouts: bool = False, reuse: bool = False):
    """`productsAsGemms`: the generators for this kernel do products as
    GEMMs and know nothing element-wise, see ast.cost.ProductsAsGemms.
    `deviceLayouts`: the generator for this kernel reads the tensors as the
    device holds them (`Tensor.deviceLayout`), and the kernel is optimized
    and generated against those layouts.
    `reuse`: what the kernel has computed once it does not compute again, see
    controlflow.reuse."""
    if deviceLayouts:
      for ast in self.ast:
        UseDeviceLayouts().visit(ast)
    estimator = costEstimatorFor(cost_estimator, self.target)
    nonZeroFlops = []
    for a in self.ast:
      ast = copy.deepcopy(a)
      ast = EquivalentSparsityPattern(groupSpp=False).visit(ast)
      ast = StrengthReduction(estimator).visit(ast)
      ast = SetSparsityPattern().visit(ast)
      nonZeroFlops.append(ComputeOptimalFlopCount().visit(ast))
    self.nonZeroFlops = sum(nonZeroFlops)

    # a device generator looks for the points itself
    pointwise = self.target == 'cpu'

    tmpASTs = list()
    prefetch = copy.copy(self._prefetch)
    for ast in self.ast:
      ast = EquivalentSparsityPattern().visit(ast)
      ast = StrengthReduction(estimator, productsAsGemms).visit(ast)
      ast = FindContractions().visit(ast)
      ast = ComputeMemoryLayout().visit(ast)
      permutationVariants = FindIndexPermutations(pointwise).visit(ast)
      ast = SelectIndexPermutations(permutationVariants).visit(ast)
      ast = ImplementContractions(pointwise).visit(ast)
      ast = SetDatatype().visit(ast)
      if self._prefetch is not None:
        prefetchCapabilities = FindPrefetchCapabilities().visit(ast)
        assignPf = AssignPrefetch(prefetchCapabilities, prefetch)
        ast = assignPf.visit(ast)
        prefetch = [pf for pf in prefetch if pf not in assignPf.assigned()]
      tmpASTs.append(ast)
    self.ast = tmpASTs

    ast2cf = AST2ControlFlow()
    self.guardedFlops = ConditionalCount()
    for ast, flops in zip(self.ast, nonZeroFlops):
      ast2cf.visit(ast)
      self.guardedFlops.add([ast2cf.lastGuard()], flops)
    self.cfg = ast2cf.cfg()
    self._reportGraph('as it is built')
    self.rewrites = collections.Counter()
    passes = [ReuseComputations()] if reuse else []
    passes += [MergeScalarMultiplications(), SubstituteForward(), SubstituteBackward(),
               MergeActions()]
    for graphPass in passes:
      self.cfg = graphPass.visit(self.cfg)
      name = type(graphPass).__name__
      self.rewrites[name] += graphPass.rewrites
      if graphPass.rewrites > 0:
        self._reportGraph(f'after {name}', reuse)
    self._reportUnreachable()

  def _reportGraph(self, when, reuse=False):
    """Say where the graph is not shaped the way the passes take it to be.

    Nothing downstream checks; propagating a copy and dropping a dead one
    read the graph as though a temporary had one definition, no views and one
    guard. Where that is not so, the answer they arrive at is not wrong in a
    way that shows.
    """
    for finding in verify(self.cfg, reuse):
      print(f'Note: in kernel "{self.name}" {when}, {finding}.')

  def _reportUnreachable(self):
    """Say which statements can never run, and what leaves with them.

    A guard that can never hold is written as such: a condition that is a
    plain false rather than something the kernel reads. The statement is
    generated nowhere, and a tensor no other statement names goes out of the
    kernel's interface with it -- which is either what was asked for, or a
    condition that came out contradictory somewhere it was not meant to.
    """
    unreachable = [action for action in self.cfg if action.getGuard().isNever()]
    if not unreachable:
      return
    named = lambda action: action.result.variables() | action.allVariables()
    reached = set()
    for action in self.cfg:
      if not action.getGuard().isNever():
        reached |= named(action)
    dropped = sorted({str(var) for action in unreachable for var in named(action)
                      if var.isGlobal() and var not in reached})
    what = f', and with them {", ".join(dropped)}' if dropped else ''
    print(f'Note: {len(unreachable)} statement(s) of kernel "{self.name}" can never '
          f'run and are not generated{what}.')

  def prefetch(self):
    return self._prefetch

class KernelFamily(object):
  GROUP_INDEX = r'\((0|[1-9]\d*)\)'
  VALID_NAME = r'^{}({})$'.format(Kernel.BASE_NAME, GROUP_INDEX)

  def __init__(self, namespace=None):
    self._kernels = dict()
    self.name = None
    self._stride = None
    if namespace:
      self.namespace = namespace
    else:
      self.namespace = ''

  def items(self):
    return self._kernels.items()

  def __len__(self):
    return max(self._kernels.keys()) + 1

  @classmethod
  def baseName(self, name):
    return re.match(Kernel.BASE_NAME, name).group(0)

  @classmethod
  def isValidName(cls, name):
    return re.match(cls.VALID_NAME, name) is not None

  @classmethod
  def group(cls, name):
    m = re.search(cls.GROUP_INDEX, name)
    return int(m.group(1))

  def setStride(self, stride):
    self._stride = stride

  def stride(self):
    if self._stride is not None:
      return self._stride
    return (1,)

  @classmethod
  def linear(cls, stride, group):
    assert len(stride) == len(group)
    index = 0
    for i,p in enumerate(group):
      index += p*stride[i]
    return index

  def add(self, name, ast, prefetch=None, namespace=None, target='cpu',
          attrs=None):
    baseName = self.baseName(name)
    if not self.name:
      self.name = baseName
    assert baseName == self.name

    group = self.group(name)
    internalName = '_{}_{}'.format(baseName, group)
    self._kernels[group] = Kernel(internalName, ast, prefetch, namespace, target,
                                  attrs)

    if namespace is None:
      self.namespace = ''
    else:
      self.namespace = namespace

  def kernels(self):
    return self._kernels.values()

  def prepareUntilUnitTest(self, arch):
    for kernel in self._kernels.values():
      kernel.prepareUntilUnitTest(arch)

  def prepareUntilCodeGen(self, costEstimator, productsAsGemms=lambda target: False,
                          deviceLayouts=lambda target: False, reuse=lambda target: False):
    for kernel in self._kernels.values():
      kernel.prepareUntilCodeGen(costEstimator, productsAsGemms(kernel.target),
                                 deviceLayouts(kernel.target), reuse(kernel.target))

def costEstimatorFor(costEstimator, target):
  """Which estimator a kernel for this target is reassociated with.

  One estimator covers every target. A mapping from target to estimator
  covers them apart, for where what is worth reassociating differs: a machine
  that runs one contraction at a time and one that runs thousands of them do
  not agree about which of two orderings is cheaper, and there is no reason
  they should be made to.

  A mapping that names targets and not the one in hand is refused rather than
  filled in: the caller has said the targets differ, so which one this is
  cannot be guessed.
  """
  if not isinstance(costEstimator, dict):
    return costEstimator
  if target not in costEstimator:
    raise ValueError('No cost estimator given for target {}; there are ones for '
                     '{}.'.format(target, ', '.join(sorted(costEstimator))))
  return costEstimator[target]


def simpleParameterSpace(*args):
  return list(itertools.product(*[list(range(i)) for i in args]))

def parameterSpaceFromRanges(*args):
  return list(itertools.product(*[list(i) for i in args]))

class GlobalRoutineCache:
  """The routines of several generators, written once for all of them.

  The routines can come from other processes as well: `export` gives what a
  process generated as plain data, which `merge` adds to the cache of the
  process that writes them.
  """

  def __init__(self):
    self.cache = RoutineCache()
    self.dirs = []

  def register(self, outputDir):
    self.dirs += [outputDir]

  @staticmethod
  def sources(outputDir, shards=None):
    """Per target ('cpu', 'gpu'), the files `generate` writes its routines into.

    `shards` maps a target to the number of files its routines are spread
    over; one by default, which is `subroutine.cpp` and
    `gpulike_subroutine.cpp`. More are numbered, from `subroutine_0.cpp` on.
    """
    shards = shards or {}
    names = {'cpu': Generator.ROUTINES_FILE_NAME, 'gpu': Generator.GPULIKE_ROUTINES_FILE_NAME}
    files = {}
    for target, name in names.items():
      count = shards.get(target, 1)
      if count < 1:
        raise ValueError(f'The routines of {target} need at least one file, not {count}.')
      stems = [name] if count == 1 else [f'{name}_{index}' for index in range(count)]
      files[target] = [Generator.FileNames(outputDir, stem).cpp for stem in stems]
    return files

  def export(self, root=None):
    """The routines added so far, written, and the directories registered so
    far, as plain data -- what `merge` takes.

    With `root`, the directories are relative to it, and so is the data:
    the same wherever the directories are.
    """
    return {
      'dirs': [outputDir if root is None else os.path.relpath(outputDir, root)
               for outputDir in self.dirs],
      'routines': [[name, GeneratedRoutine.of(name, generator).asDict()]
                   for name, generator in self.cache.routines()],
    }

  def merge(self, exported, root=None):
    """Adds what `export` gave, of this process or of another one; `root` as
    there."""
    for outputDir in exported['dirs']:
      if root is not None:
        outputDir = os.path.join(root, outputDir)
      if outputDir not in self.dirs:
        self.register(outputDir)
    for name, routine in exported['routines']:
      self.cache.addRoutine(name, GeneratedRoutine.fromDict(routine))

  def generate(self, outputDir, namespace='yateto', shards=None):
    """Writes the routines, into the files `sources` names for `shards`."""
    print('Calling external code generators...')
    files = self.sources(outputDir, shards)
    fRoutines = Generator.FileNames(outputDir, Generator.ROUTINES_FILE_NAME)
    with Cpp(fRoutines.h) as header:
      with header.HeaderGuard(Generator._headerGuardName(namespace, Generator.ROUTINES_FILE_NAME)):
        self.cache.generate(header, files['cpu'], files['gpu'])

    for subdir in self.dirs:
      relpath = os.path.relpath(outputDir, subdir)
      rfRoutines = Generator.FileNames(subdir, Generator.ROUTINES_FILE_NAME)
      with Cpp(rfRoutines.h) as header:
        # (with forward slashes, which an include takes on every platform)
        header.include(os.path.join(relpath, fRoutines.hName).replace(os.sep, '/'))

class Generator(object):
  INIT_FILE_NAME = 'init'
  POOL_FILE_NAME = 'pool'
  TENSORS_FILE_NAME = 'tensor'
  KERNELS_FILE_NAME = 'kernel'
  ROUTINES_FILE_NAME = 'subroutine'
  GPULIKE_ROUTINES_FILE_NAME = 'gpulike_subroutine'
  CXXTEST_FILE_NAME = 'KernelTest.t'
  DOCTEST_FILE_NAME = 'test-kernel'
  #: What `generate` can write unit tests of the kernels for: the doctest
  #: source DOCTEST_FILE_NAME.cpp and the CxxTest header CXXTEST_FILE_NAME.h.
  UNIT_TEST_FRAMEWORKS = ('doctest', 'cxxtest')
  HEADER_GUARD_SUFFIX = 'H_'
  SUPPORT_LIBRARY_HEADER = 'yateto.h'
  MARKER_HEADER = 'yateto/Marker.h'

  class FileNames(object):
    HEADER = 'h'
    CPP = 'cpp'

    def __init__(self, outputDir, name):
      self.hName = '{}.{}'.format(name, self.HEADER)
      self.cppName = '{}.{}'.format(name, self.CPP)
      self.h = os.path.join(outputDir, self.hName)
      self.cpp = os.path.join(outputDir, self.cppName)

  def __init__(self, arch):
    self._kernels = list()
    self._kernelFamilies = dict()
    self._arch = arch

  def arch(self):
    return self._arch

  def add(self, name: str, ast: Node, prefetch=None, namespace=None, target='cpu',
          attrs=None):
    if KernelFamily.isValidName(name):
      baseName = KernelFamily.baseName(name)
      if baseName not in self._kernelFamilies:
        self._kernelFamilies[baseName] = KernelFamily()
      self._kernelFamilies[baseName].add(name, ast, prefetch, namespace, target,
                                         attrs)
    else:
      if not Kernel.isValidName(name):
        raise ValueError(f'Kernel name invalid (must match regexp {Kernel.VALID_NAME}): {name}')
      kernel = Kernel(name, ast, prefetch, namespace=namespace, target=target,
                      attrs=attrs)
      self._kernels.append(kernel)

  def kernels(self):
    return [kernel for kernel in self._kernels] + [kernel for family in self._kernelFamilies.values() for kernel in family.kernels()]

  def addFamily(self,
                name: str,
                parameterSpace,
                astGenerator,
                prefetchGenerator=None,
                namespace=None,
                target='cpu',
                attrs=None):

    # Checked under the name of the family rather than of its first member.
    Kernel.checkViews(name, target, prefetchGenerator is not None, KernelAttributes(attrs))
    if name not in self._kernelFamilies:
      self._kernelFamilies[name] = KernelFamily(namespace=namespace)
    family = self._kernelFamilies[name]
    pmax = max(parameterSpace)
    rank = len(pmax)
    stride = []
    if rank > 0:
      stride = [1]
      for i in range(rank - 1):
        stride.append(stride[i] * (pmax[i] + 1))
      stride = tuple(stride)
    family.setStride(stride)
    for p in parameterSpace:
      indexedName = f'{name}({KernelFamily.linear(stride, p)})'
      ast = astGenerator(*p)
      prefetch = prefetchGenerator(*p) if prefetchGenerator is not None else None
      family.add(indexedName, ast, prefetch, namespace, target=target,
                 attrs=attrs)

  def _reportRewrites(self):
    """How often each graph pass rewrote something, over every kernel.

    One line, because the answer is what decides whether a pass is worth
    keeping: one that never rewrote anything here is one the others have
    taken over on this input, and moving it anywhere would be moving nothing.
    """
    rewrites = collections.Counter()
    for kernel in self._allKernels():
      rewrites.update(kernel.rewrites)
    if not rewrites:
      return
    print('Graph passes: ' + ', '.join(f'{name} {rewrites[name]}'
                                       for name in sorted(rewrites)))

  def _allKernels(self):
    return list(self._kernels) + [kernel
                                  for family in self._kernelFamilies.values()
                                  for kernel in family.kernels()]

  @classmethod
  def _headerGuardName(self, namespace, fileBaseName):
    partlist = namespace.upper().split('::') + [fileBaseName.upper(), self.HEADER_GUARD_SUFFIX]
    return '_'.join(partlist)

  def generate(self,
               outputDir: str,
               namespace='yateto',
               gemm_cfg: GeneratorCollection = None,
               # One estimator, or a mapping from target to estimator where
               # what is worth reassociating differs between them.
               cost_estimator=BoundingBoxCostEstimator,
               include_tensors=set(),
               routine_cache=None,
               routine_exporters={},
               # The frameworks to write unit tests of the kernels for, by the
               # names of UNIT_TEST_FRAMEWORKS.
               unit_tests=None,
               # Write the regions of every kernel next to it, after each pass
               # that changed them (kernel.trace).
               trace=False,
               # Whether a kernel keeps what it has computed for whoever needs
               # it again, instead of computing it again (controlflow.reuse):
               # yes or no, or a mapping from target to that.
               reuse=False
               ):

    if not gemm_cfg:
      gemm_cfg = DefaultGeneratorCollection(self._arch)

    # Which kernels read the tensors as the device holds them: those for the
    # device that an exporter generates which says it reads device layouts
    # (`ExportGenerator.DEVICE_LAYOUTS`). Every other kernel -- on the host,
    # or for the device through the generators yateto drives itself -- reads
    # the host layouts. Settled here, before anything is optimized: the
    # layouts a kernel reads are fixed from then on.
    deviceLayouts = lambda target: (target == 'gpu' and
                                    ExportFactory.readsDeviceLayouts(routine_exporters.get(target)))

    # A build whose tensors are laid out by a device layout rule follows the
    # rule of its device code generator, and of no other: the rule is what
    # that generator reads its operands in, and the host, which shares the
    # layouts, is laid out for it. A build with a generator that states none
    # -- gemmforge, chainforge, no exporter at all -- keeps the layouts there
    # always were.
    rule = getattr(self._arch, 'layoutRule', None)
    if rule is not None:
      stated = ExportFactory.layoutRuleOf(routine_exporters.get('gpu'), self._arch)
      if stated != rule:
        raise ValueError(
          f'The tensors of this build are laid out by {rule}, and its device code generator '
          f'states {"no rule" if stated is None else stated}: a build follows the device '
          f'layout rule of the generator that reads its device kernels, and only that one.')

    reuses = lambda target: reuse.get(target, False) if isinstance(reuse, dict) else reuse

    print('Deducing indices...')
    for kernel in self._kernels:
      kernel.prepareUntilUnitTest(self._arch)
    for family in self._kernelFamilies.values():
      family.prepareUntilUnitTest(self._arch)

    fUTdoctest = self.FileNames(outputDir, self.DOCTEST_FILE_NAME)
    fUTcxxtest = self.FileNames(outputDir, self.CXXTEST_FILE_NAME)
    fKernels = self.FileNames(outputDir, self.KERNELS_FILE_NAME)
    fTensors = self.FileNames(outputDir, self.TENSORS_FILE_NAME)
    fInit = self.FileNames(outputDir, self.INIT_FILE_NAME)
    fPool = self.FileNames(outputDir, self.POOL_FILE_NAME)
    fRoutines = self.FileNames(outputDir, self.ROUTINES_FILE_NAME)
    fGpulikeRoutines = self.FileNames(outputDir, self.GPULIKE_ROUTINES_FILE_NAME)

    if unit_tests is None:
      unit_tests = self.UNIT_TEST_FRAMEWORKS
    elif isinstance(unit_tests, str):
      unit_tests = (unit_tests,)
    unknown = set(unit_tests) - set(self.UNIT_TEST_FRAMEWORKS)
    if unknown:
      raise ValueError(f'Unknown unit test frameworks: {", ".join(sorted(unknown))} '
                       f'(known are {", ".join(self.UNIT_TEST_FRAMEWORKS)}).')

    if unit_tests:
      print('Generating unit tests...')
    def unit_test_body(cpp, testFramework):
        for kernel in self._kernels:
            UnitTestGenerator(self._arch).generate(cpp, kernel.namespace, kernel.name, kernel.name, kernel.cfg, kernel.target, gemm_cfg, testFramework, attrs=kernel.attrs,
                                                   deviceLayouts=deviceLayouts(kernel.target))
        for family in self._kernelFamilies.values():
            for group, kernel in family.items():
                UnitTestGenerator(self._arch).generate(cpp, kernel.namespace, kernel.name, family.name, kernel.cfg, kernel.target, gemm_cfg, testFramework, group, attrs=kernel.attrs,
                                                       deviceLayouts=deviceLayouts(kernel.target))
    if 'doctest' in unit_tests:
      with Cpp(fUTdoctest.cpp) as cpp:
          Doctest(self._arch).generate(cpp, namespace, fKernels.hName, fInit.hName, unit_test_body)
    if 'cxxtest' in unit_tests:
      with Cpp(fUTcxxtest.h) as cpp:
          with cpp.HeaderGuard(self._headerGuardName(namespace, self.CXXTEST_FILE_NAME.replace('.', '_'))):
              CxxTest(self._arch).generate(cpp, namespace, fKernels.hName, fInit.hName, unit_test_body)


    # A device kernel no exporter takes is generated here, from GEMMs and
    # copy-scale-add alone; its products have to be GEMMs, then.
    productsAsGemms = lambda target: target == 'gpu' and target not in routine_exporters

    print('Optimizing ASTs...')
    for kernel in self._kernels:
      print(f'{kernel.name} ({len(kernel.ast)} AST(s))')
      kernel.prepareUntilCodeGen(cost_estimator, productsAsGemms(kernel.target),
                                 deviceLayouts(kernel.target), reuses(kernel.target))
    for family in self._kernelFamilies.values():
      print(f'{family.name} ({sum(len(kernel.ast) for kernel in family.kernels())} AST(s))')
      family.prepareUntilCodeGen(cost_estimator, productsAsGemms, deviceLayouts, reuses)
    self._reportRewrites()

    # Create mapping from namespace to kernel/family
    kernel_dict = {}
    for kernel in self._kernels:
      if kernel.namespace in kernel_dict:
        kernel_dict[kernel.namespace].append(kernel)
      else:
        kernel_dict[kernel.namespace] = [kernel]

    kernel_family_dict = {}
    for family in self._kernelFamilies.values():
      if family.namespace in kernel_family_dict:
        kernel_family_dict[family.namespace].append(family)
      else:
        kernel_family_dict[family.namespace] = [family]

    # Mapping name -> tensor. A name stands for one definition and one table of
    # values in the generated code. The kernels may each have built an object
    # of their own for it, but where these differ, all but one of the kernels
    # would work with what belongs to another.
    tensors = dict()
    users = dict()
    def addTensor(tensor, user):
      name = tensor.nameWithNamespace()
      known = tensors.get(name)
      if known is not None and known is not tensor:
        conflict = known.conflictWith(tensor, self._arch)
        if conflict is not None:
          where = f'in {users[name]}' if users[name] == user else f'in {users[name]} and in {user}'
          raise ValueError(f'Two different tensors have the name {name}, with {conflict} ({where}). '
                           f'Give one of them another name.')
      tensors[name] = tensor
      users.setdefault(name, user)
    scalars = set()

    for tensor in include_tensors:
      addTensor(tensor, 'include_tensors')
    for kernel in self._kernels:
      for tensor in ListTensors().visit(kernel.ast):
        addTensor(tensor, f'the kernel {kernel.name}')
      scalars.update(ScalarsSet().visit(kernel.cfg))
    for family in self._kernelFamilies.values():
      for group, kernel in family.items():
        for tensor in ListTensors().visit(kernel.ast):
          addTensor(tensor, f'the kernel {kernel.name}')
        scalars.update(ScalarsSet().visit(kernel.cfg))

    # Which members a tensor family has, before a line of it is written: how a
    # family is held is a fact about the family, so a kernel that reads one
    # member of it still has to say how the whole of it is held.
    families = collections.OrderedDict()
    for tensor in tensors.values():
      families.setdefault(tensor.baseNameWithNamespace(),
                          collections.OrderedDict())[tensor.group()] = tensor

    print('Generating kernels...')
    if routine_cache is None:
      cache = RoutineCache()
    else:
      cache = routine_cache.cache
    # One cache for the whole run, reachable from here on: the pool is filled
    # after the kernels are written, and a generator that wants an operand in
    # it decides that while its kernel is being written.
    dataCache = DataCache()
    optKernelGenerator = OptimizedKernelGenerator(self._arch, cache, dataCache,
                                                 routine_exporters, namespace,
                                                 families=families,
                                                 deviceLayouts=deviceLayouts)
    optKernelGenerator.trace = trace

    # Immediate operands some generator read from memory after all:
    # tensor name -> (operations that did, {kernel or family: how many kernels})
    inMemory = collections.OrderedDict()
    def recordInMemory(kernelName, tensors):
      for tensorName, operations in tensors.items():
        ops, kernels = inMemory.setdefault(tensorName, (set(), collections.OrderedDict()))
        ops.update(operations)
        kernels[kernelName] = kernels.get(kernelName, 0) + 1

    # What the metagen needs to bind views to the kernels that are to take
    # their operands as views. The tensor families under a name of their
    # own, since the loop over the kernel families below takes `families` for
    # itself.
    interfaces = []
    tensorFamilies = families

    kernelSource = StringIO()
    kernelSourceContent = ''
    with Cpp(kernelSource) as cpp:
      cpp.includeSys('cassert')
      cpp.includeSys('cmath')
      cpp.includeSys('cstring')
      cpp.includeSys('cstdlib')
      cpp.includeSys('limits')
      cpp.includeSys('new')

      cpp.include(fRoutines.hName)
      with Cpp(fKernels.h) as header:
        with header.HeaderGuard(self._headerGuardName(namespace, self.KERNELS_FILE_NAME)):
          header.include(self.MARKER_HEADER)
          header.includeSys('cassert')
          header.includeSys('cmath')
          header.includeSys('cstdint')
          header.includeSys('limits')
          header.include('yateto.h')
          header.include(fTensors.hName)
          header.include(fPool.hName)
          cpp.include(fKernels.hName)
          with cpp.Namespace(namespace), header.Namespace(namespace):
              # Group kernels by namespace
              for kernel_namespace, kernels in kernel_dict.items():
                for kernel in kernels:
                  kernelOutline = optKernelGenerator.generateKernelOutline(kernel.nonZeroFlops,
                                                                           kernel.cfg,
                                                                           gemm_cfg,
                                                                           kernel.target,
                                                                           kernel.attrs,
                                                                           kernel.guardedFlops)
                  recordInMemory(kernel.name, kernelOutline.inMemory)
                  if kernel.attrs.runtimeOperands:
                    interfaces.append(OptimizedKernelGenerator.interface(
                      kernel.name, kernel_namespace, [kernelOutline], tensorFamilies))
                  with cpp.Namespace(kernel_namespace), header.Namespace(kernel_namespace):
                    optKernelGenerator.generate(cpp, header, kernel.name, [kernelOutline])

              # Group families by namespace
              for family_namespace, families in kernel_family_dict.items():
                for family in families:
                  kernelOutlines = [None] * len(family)
                  for group, kernel in family.items():
                    kernelOutlines[group] = optKernelGenerator.generateKernelOutline(kernel.nonZeroFlops,
                                                                                     kernel.cfg,
                                                                                     gemm_cfg,
                                                                                     kernel.target,
                                                                                     kernel.attrs,
                                                                                     kernel.guardedFlops)
                    recordInMemory(family.name, kernelOutlines[group].inMemory)

                  if any(kernel.attrs.runtimeOperands for kernel in family.kernels()):
                    interfaces.append(OptimizedKernelGenerator.interface(
                      family.name, family_namespace, kernelOutlines, tensorFamilies, family.stride()))
                  with cpp.Namespace(family_namespace), header.Namespace(family_namespace):
                    optKernelGenerator.generate(cpp, header, family.name, kernelOutlines, family.stride())
      kernelSourceContent = kernelSource.getvalue()

    # An immediate operand is a request, and a generator that reads through an
    # address declines it for its own occurrence. That is not an error, but it
    # is not what was asked for either, so it is said.
    for tensorName, (operations, kernels) in inMemory.items():
      where = ', '.join(name if count == 1 else f'{name} ({count}x)'
                        for name, count in kernels.items())
      print(f'Note: {tensorName} is read from memory in {where}; '
            f'{", ".join(sorted(operations))} cannot take it as immediate.')

    with Cpp(fKernels.cpp) as cpp:
      for gemm_tool in gemm_cfg.selected:
        for inc in gemm_tool.includes:
          cpp.include(inc)
        if isinstance(gemm_tool, BLASlike):
          cpp(gemm_tool.c_code_init)
      cpp.out.write(kernelSourceContent)

    if routine_cache is None:
      print('Calling external code generators...')
      with Cpp(fRoutines.h) as header:
        with header.HeaderGuard(self._headerGuardName(namespace, self.ROUTINES_FILE_NAME)):
          cache.generate(header, fRoutines.cpp, fGpulikeRoutines.cpp)
    else:
      routine_cache.register(outputDir)

    print('Generating initialization code...')
    # Sort order: Namespace, base name of group, idx of tensor in group
    sort_key = lambda x: (x.namespace, x.name())
    initGen = InitializerGenerator(self._arch, sorted(tensors.values(), key=sort_key), sorted(scalars, key=sort_key),
                                   inMemory=set(inMemory), namespace=namespace)

    # Before the initialisation code, not after: init binds references into the
    # pool where it can, so it has to know which entries exist.
    print('Generating constant pool...')
    # Filled from the arrangements the kernels were written against, so that
    # a tensor two of them read differently is stored once for each.
    poolMap = initGen.collectPool(dataCache, optKernelGenerator.arrangements())
    with Cpp(fTensors.h) as header:
      with header.HeaderGuard(self._headerGuardName(namespace, self.TENSORS_FILE_NAME)):
        header.include(self.MARKER_HEADER)
        header.includeSys('cassert')
        with header.Namespace(namespace):
          initGen.generateTensorsH(header)
    with Cpp(fTensors.cpp) as cpp:
      cpp.include(fTensors.hName)
      with cpp.Namespace(namespace):
        initGen.generateTensorsCpp(cpp)
    with Cpp(fInit.h) as header:
      with header.HeaderGuard(self._headerGuardName(namespace, self.INIT_FILE_NAME)):
        header.includeSys('cstdint')
        header.includeSys('limits')
        header.include(fTensors.hName)
        header.include(fPool.hName)
        header.include(self.SUPPORT_LIBRARY_HEADER)
        with header.Namespace(namespace):
          initGen.generateInitH(header)
          initGen.generateTableH(header)
    with Cpp(fInit.cpp) as cpp:
      cpp.includeSys('limits')
      cpp.include(fInit.hName)
      with cpp.Namespace(namespace):
        initGen.generateInitCpp(cpp)
        initGen.generateTableCpp(cpp)

    poolGen = PoolGenerator(self._arch, dataCache, poolMap)
    with Cpp(fPool.h) as header:
      with header.HeaderGuard(self._headerGuardName(namespace, self.POOL_FILE_NAME)):
        header.includeSys('cstddef')
        header.includeSys('cstdint')
        header.includeSys('limits')
        header.include(fTensors.hName)
        with header.Namespace(namespace):
          poolGen.generateH(header)
    with Cpp(fPool.cpp) as cpp:
      cpp.include(fPool.hName)
      cpp.includeSys('cstddef')
      cpp.includeSys('limits')
      with cpp.Namespace(namespace):
        poolGen.generateCpp(cpp)

    prefixnsp = lambda a: a.name if a.namespace == '' else f'{a.namespace}::{a.name}'
    return {
      'namespace': namespace,
      'tensors': set(tensor.baseNameWithNamespace() for tensor in tensors.values()) | set(scalar.baseNameWithNamespace() for scalar in scalars),
      'kernels': set(prefixnsp(kernel) for kernel in self._kernels) | set(prefixnsp(family) for family in self._kernelFamilies.values()),
      # What init::tensorTable() lists, in its order: name and number of
      # group indices of every tensor that has a descriptor.
      'tensorTable': initGen.tableEntries(),
      # The kernels that are to take their operands as views, and what a
      # caller sets on them.
      'runtime': interfaces,
    }

class NamespacedGenerator(object):
  def __init__(self, generator, namespace):
    self.generator = generator
    self.namespace = namespace


  def _add_ns(func):
    """Decorator that passes self.namespace to func."""
    @wraps(func)
    def wrapper_add_ns(self, *args, **kwargs):
      if 'namespace' in kwargs:
        kwargs['namespace'] = '{}::{}'.format(self.namespace, kwargs['namespace'])
      else:
        kwargs['namespace'] = self.namespace
      return func(self, *args, **kwargs)
    return wrapper_add_ns

  @_add_ns
  def add(self, *args, **kwargs):
    return self.generator.add(*args, **kwargs)

  @_add_ns
  def addFamily(self, *args, **kwargs):
    return self.generator.addFamily(*args, **kwargs)
