import collections
import copy
import itertools
import re
import os
from functools import wraps
from yateto import Tensor
from .ast.cost import BoundingBoxCostEstimator
from .ast.node import Node
from .ast.visitor import ComputeOptimalFlopCount, FindIndexPermutations, FindTensors, FindPrefetchCapabilities
from .ast.transformer import *
from .codegen.cache import *
from .codegen.datacache import DataCache
from .codegen.common import KernelAttributes
from .codegen.code import Cpp
from .codegen.test_framework import *
from .codegen.visitor import *
from .controlflow.visitor import AST2ControlFlow
from .controlflow.transformer import *
from .gemm_configuration import GeneratorCollection, DefaultGeneratorCollection, BLASlike, tinytc, GemmForge
from typing import List
from io import StringIO
import importlib.util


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
    self.cfg = LivenessAnalysis().visit(self.cfg)

  def prepareUntilCodeGen(self, cost_estimator, enableFusedGemm: bool, productsAsGemms: bool = False):
    """`productsAsGemms`: the generators for this kernel do products as
    GEMMs and know nothing element-wise, see ast.cost.ProductsAsGemms."""
    estimator = costEstimatorFor(cost_estimator, self.target)
    self.nonZeroFlops = 0
    for a in self.ast:
      ast = copy.deepcopy(a)
      ast = EquivalentSparsityPattern(groupSpp=False).visit(ast)
      ast = StrengthReduction(estimator).visit(ast)
      ast = SetSparsityPattern().visit(ast)
      self.nonZeroFlops += ComputeOptimalFlopCount().visit(ast)

    tmpASTs = list()
    prefetch = copy.copy(self._prefetch)
    for ast in self.ast:
      ast = EquivalentSparsityPattern().visit(ast)
      ast = StrengthReduction(estimator, productsAsGemms).visit(ast)
      ast = FindContractions().visit(ast)
      ast = ComputeMemoryLayout().visit(ast)
      permutationVariants = FindIndexPermutations().visit(ast)
      ast = SelectIndexPermutations(permutationVariants).visit(ast)
      ast = ImplementContractions().visit(ast)
      ast = SetDatatype().visit(ast)
      if self._prefetch is not None:
        prefetchCapabilities = FindPrefetchCapabilities().visit(ast)
        assignPf = AssignPrefetch(prefetchCapabilities, prefetch)
        ast = assignPf.visit(ast)
        prefetch = [pf for pf in prefetch if pf not in assignPf.assigned()]
      tmpASTs.append(ast)
    self.ast = tmpASTs

    ast2cf = AST2ControlFlow()
    for ast in self.ast:
      ast2cf.visit(ast)
    self.cfg = ast2cf.cfg()
    self.cfg = MergeScalarMultiplications().visit(self.cfg)
    self.cfg = LivenessAnalysis().visit(self.cfg)
    self.cfg = SubstituteForward().visit(self.cfg)
    self.cfg = SubstituteBackward().visit(self.cfg)
    self.cfg = RemoveEmptyStatements().visit(self.cfg)
    self.cfg = MergeActions().visit(self.cfg)
    if self.target == 'gpu' and enableFusedGemm:
      self.cfg = FindFusedGemms().visit(self.cfg)
      self.cfg = LivenessAnalysis().visit(self.cfg)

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

  def prepareUntilCodeGen(self, costEstimator, enableFusedGemm: bool, productsAsGemms=lambda target: False):
    for kernel in self._kernels.values():
      kernel.prepareUntilCodeGen(costEstimator, enableFusedGemm, productsAsGemms(kernel.target))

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

  @classmethod
  def _headerGuardName(self, namespace, fileBaseName):
    partlist = namespace.upper().split('::') + [fileBaseName.upper(), self.HEADER_GUARD_SUFFIX]
    return '_'.join(partlist)

  def _planDeviceFormats(self, tensors, families, routine_exporters, gemm_cfg, namespace):
    """The plan pass: one device format for every tensor whose caller takes one
    (`format: 'device'`), decided before a kernel is written.

    Every device kernel that reads or writes such a tensor is handed to its
    exporter, which says what it offers (`planKernel`): per format kind a cost
    relative to `element` (1.0, the memory layout, which every kernel can
    read). A kernel without an exporter offers nothing but `element`. The
    format chosen is the kind every kernel offers with the least total cost,
    `element` on a tie; the kernels offering it must state the same
    parameters. A family whose members take the `members` kind holds them in
    one run; if one member stays `element`, so does the family. Returns
    {tensor name: kind}; the tensors' device layouts are set.
    """
    offerable = collections.OrderedDict(
      (name, t) for name, t in tensors.items()
      if isinstance(t, Tensor) and t.attributes().deviceFormat)
    decided = collections.OrderedDict((name, 'element') for name in offerable)
    if not offerable:
      return decided
    print('Planning device formats...')
    planner = OptimizedKernelGenerator(self._arch, RoutineCache(), DataCache(), routine_exporters, namespace,
                                       families=families)
    offers = collections.defaultdict(list)
    def planOne(kernel):
      if kernel.target == 'cpu':
        return   # the host's kernels read the memory layout
      touched = [name for name in FindTensors().visit(kernel.ast) if name in offerable]
      if not touched:
        return
      got = planner.planKernel(kernel.nonZeroFlops, kernel.cfg, gemm_cfg, kernel.target, kernel.attrs)
      for name in touched:
        offers[name].append((kernel.name, got.get(name, {})))
    for kernel in self._kernels:
      planOne(kernel)
    for family in self._kernelFamilies.values():
      for group, kernel in family.items():
        planOne(kernel)

    def cost(offer, kind):
      if kind in offer:
        return float(offer[kind].get('cost', 1.0))
      return 1.0   # element, unstated
    def params(offer, kind):
      return {k: v for k, v in offer[kind].items() if k != 'cost'}
    choice = {}
    for name, tensor in offerable.items():
      lst = offers.get(name, [])
      if not lst:
        continue   # no device kernel touches it: nothing to decide
      common = None
      for _, offer in lst:
        kinds = set(offer) | {'element'}
        common = kinds if common is None else common & kinds
      best = min(sorted(common), key=lambda k: (sum(cost(o, k) for _, o in lst), k != 'element'))
      if best != 'element':
        stated = [params(o, best) for _, o in lst if best in o]
        if any(p != stated[0] for p in stated[1:]):
          raise ValueError(f'the kernels offer {best} for {name} with different parameters.')
        choice[name] = (best, stated[0])
      total = {k: sum(cost(o, k) for _, o in lst) for k in sorted(common)}
      print(f'  {name}: {best} ({", ".join(f"{k} {v:.3g}" for k, v in total.items())}, {len(lst)} kernel(s))')
    # a family shares a run only as a whole
    for baseName, members in families.items():
      names = [t.name() for t in members.values() if t.name() in offerable]
      kinds = {choice.get(n, ('element', None))[0] for n in names}
      if 'members' in kinds and kinds != {'members'}:
        print(f'  {baseName}: not every member takes the shared run; the family stays element')
        for n in names:
          choice.pop(n, None)
      runs = {choice[n][1].get('run') for n in names if n in choice and choice[n][0] == 'members'}
      if len(runs) > 1:
        raise ValueError(f'the members of {baseName} are offered runs of different lengths: {sorted(runs)}')
    from .memory import PatternMemoryLayout
    from .ast.indices import Range
    for name, (kind, p) in choice.items():
      tensor = offerable[name]
      entries = [tuple(int(i) for i in e) for e in p['entries']]
      addresses = [int(a) for a in p['addresses']]
      if len(entries) != len(addresses) or len(set(entries)) != len(entries):
        raise ValueError(f'{name}: a {kind} offer states {len(entries)} entries and {len(addresses)} addresses.')
      ml = tensor.memoryLayout()
      held = set(tuple(int(i) for i in e) for e in ml.entries(*[Range(0, n) for n in tensor.shape()])) \
        if ml.isSparse() else None
      if held is not None and not held <= set(entries):
        raise ValueError(f'{name}: the {kind} format drops entries the memory layout stores.')
      layout = PatternMemoryLayout.fromAddresses(tensor.shape(), dict(zip(entries, addresses)))
      run = int(p.get('run', 0)) if kind == 'members' else 0
      if run and layout.requiredReals() > run:
        raise ValueError(f'{name}: addresses beyond the family run of {run}.')
      tensor.setDeviceLayout(layout, run)
      decided[name] = kind
    return decided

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
               unit_tests=None
               ):

    if not gemm_cfg:
      gemm_cfg = DefaultGeneratorCollection(self._arch)

    hasGemmforge = any([isinstance(tool, GemmForge) for tool in gemm_cfg.gemmTools])
    hasTinytc = any([isinstance(tool, tinytc) for tool in gemm_cfg.gemmTools])

    chainforge_spec = importlib.util.find_spec('chainforge')
    enableFusedGemm = (hasGemmforge and bool(chainforge_spec)) or hasTinytc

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
            UnitTestGenerator(self._arch).generate(cpp, kernel.namespace, kernel.name, kernel.name, kernel.cfg, kernel.target, gemm_cfg, testFramework, attrs=kernel.attrs)
        for family in self._kernelFamilies.values():
            for group, kernel in family.items():
                UnitTestGenerator(self._arch).generate(cpp, kernel.namespace, kernel.name, family.name, kernel.cfg, kernel.target, gemm_cfg, testFramework, group, attrs=kernel.attrs)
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
      kernel.prepareUntilCodeGen(cost_estimator, enableFusedGemm, productsAsGemms(kernel.target))
    for family in self._kernelFamilies.values():
      print(f'{family.name} ({sum(len(kernel.ast) for kernel in family.kernels())} AST(s))')
      family.prepareUntilCodeGen(cost_estimator, enableFusedGemm, productsAsGemms)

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

    # Mapping basename -> tensor
    tensors = dict()
    scalars = set()

    # Mapping namespace -> (basename -> tensor)
    tensors_dict = collections.defaultdict(dict)

    for tensor in include_tensors:
      tensors[tensor.name()] = tensor
      tensors_dict[tensor.namespace][tensor.name()] = tensor
    for kernel in self._kernels:
        tensors.update( FindTensors().visit(kernel.ast) )
        tensors_dict[''].update( FindTensors().visit(kernel.ast) )
        scalars.update(ScalarsSet().visit(kernel.cfg))
    for family in self._kernelFamilies.values():
      for group, kernel in family.items():
        tensors.update( FindTensors().visit(kernel.ast) )
        tensors_dict[''].update( FindTensors().visit(kernel.ast) )
        scalars.update(ScalarsSet().visit(kernel.cfg))

    # Which members a tensor family has, before a line of it is written: how a
    # family is held is a fact about the family, so a kernel that reads one
    # member of it still has to say how the whole of it is held.
    families = collections.OrderedDict()
    for tensor in tensors.values():
      families.setdefault(tensor.baseNameWithNamespace(),
                          collections.OrderedDict())[tensor.group()] = tensor

    decidedFormats = self._planDeviceFormats(tensors, families, routine_exporters, gemm_cfg, namespace)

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
                                                 families=families)
    optKernelGenerator.decidedFormats = decidedFormats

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
                                                                           kernel.attrs)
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
                                                                                     kernel.attrs)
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
