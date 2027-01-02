import numpy as np
from numpy import ndindex, arange, float64, add, einsum, apply_along_axis
import math
import collections
import itertools
import re
import os.path
from .. import ops
from .node import Op
from .indices import LoGCost
from .log import LoG
from functools import reduce

# Similar as ast.NodeVisitor
class Visitor(object):
  def visit(self, node, **kwargs):
    method = 'visit_' + node.__class__.__name__
    visitor = getattr(self, method, self.generic_visit)
    return visitor(node, **kwargs)

  def generic_visit(self, node, **kwargs):
    for child in node:
      self.visit(child, **kwargs)

class CachedVisitor(Visitor):
  def __init__(self):
    self._cache = dict()

  def visit(self, node, **kwargs):
    if node in self._cache:
      return self._cache[node]
    result = super().visit(node, **kwargs)
    self._cache[node] = result
    return result

def addIndent(string, indent):
  return '\n'.join(indent + line for line in string.splitlines())

class PrettyPrinter(Visitor):
  def __init__(self):
    self._indent = 0

  def generic_visit(self, node):
    print('  ' * self._indent + str(node))
    self._indent = self._indent + 1
    super().generic_visit(node)
    self._indent = self._indent - 1

class ComputeSparsityPattern(Visitor):
  def __init__(self, useAvailable):
    self._useAvailable = useAvailable

  def generic_visit(self, node):
    if self._useAvailable:
      spps = [child.eqspp() if child.eqspp() is not None else self.visit(child) for child in node]
    else:
      spps = [self.visit(child) for child in node]
    return node.computeSparsityPattern(*spps)

  def visit_IndexedTensor(self, node):
    return node.eqspp()

class ComputeOptimalFlopCount(Visitor):
  def generic_visit(self, node):
    childFlops = 0
    for child in node:
      childFlops += self.visit(child)
    return childFlops + node.nonZeroFlops()

class ListTensors(Visitor):
  """The tensors an AST refers to, one entry per reference (cf. FindTensors, which goes by name)."""

  def generic_visit(self, node):
    return [tensor for child in node for tensor in self.visit(child)]

  def visit_IndexedTensor(self, node):
    return list(FindTensors().visit_IndexedTensor(node).values())

class FindTensors(Visitor):
  def generic_visit(self, node):
    tensors = dict()
    for child in node:
      tensors.update( self.visit(child) )
    return tensors

  def visit_IndexedTensor(self, node):
    # by-value operands are scalars, not tensor arguments; they are collected
    # separately by ScalarsSet
    if node.tensor is None or node.tensor.temporary or node.tensor.isPassedByValue():
      return {}
    return {tensor.name(): tensor for tensor in node.tensor.sources()}

class UseDeviceLayouts(Visitor):
  """Marks every tensor an AST reads to be read as the device holds it.

  For the kernels of a generator that reads device layouts
  (`ExportGenerator.DEVICE_LAYOUTS`); an occurrence reads the host layout
  otherwise. Before anything asks a node for its layout, because the layouts
  of the intermediate results are derived from those of the operands, and the
  kernel is generated against what those say.
  """

  def visit_IndexedTensor(self, node):
    node.onDevice = True

class FindIndexPermutations(Visitor):
  """`pointwise`: the generator writes the products at points as loops over
  the points, see ast.node.LoopOverGEMM."""

  class Variant(object):
    def __init__(self, cost, choices):
      self._cost = cost
      self._choices = choices

  def __init__(self, pointwise=False):
    self._pointwise = pointwise

  def findVariants(self, node):
    permutationVariants = dict()
    for child in node:
      permutationVariants.update( self.visit(child) )
    return permutationVariants

  def variantsFixedRootPermutation(self, node, fixedPerm, permutationVariants):
    variants = dict()
    minCost = LoGCost.addIdentity()
    minInd = list()
    for child in node:
      childMinCost = LoGCost()
      childMinInd = None
      for ind in sorted(permutationVariants[child]):
        transpose = int(fixedPerm != ind)
        cost = permutationVariants[child][ind]._cost + LoGCost(0,transpose,0,0)
        if cost < childMinCost:
          childMinCost = cost
          childMinInd = ind
      assert childMinInd is not None
      minCost = minCost + childMinCost
      minInd.append(childMinInd)
    assert minInd is not None
    variants[fixedPerm] = self.Variant(minCost, minInd)
    return variants

  def allPermutationsNoCostNAryOp(self, node):
    permutationVariants = self.findVariants(node)
    V = [permutationVariants[child] for child in node]
    minCost = LoGCost()
    minInd = None

    for ind in itertools.product(*V):

      cost = sum((V[i][Vind]._cost for i,Vind in enumerate(ind)),
                  LoGCost.addIdentity())

      if cost < minCost:
        minCost = cost
        minInd = ind

    assert minInd is not None

    iterator = itertools.permutations(node.indices)
    permutationVariants[node] = {''.join(Cs): self.Variant(minCost, list(minInd)) for Cs in iterator}
    return permutationVariants

  def generic_visit(self, node):
    permutationVariants = self.findVariants(node)
    variants = self.variantsFixedRootPermutation(node, str(node.indices), permutationVariants)
    assert variants, f'Could not find implementation for {node}.'
    permutationVariants[node] = variants
    return permutationVariants

  def visit_Accumulate(self, node):
    if node.optype != ops.Add():
      return self.allPermutationsNoCostNAryOp(node)
    # a sum is lowered into a chain of accumulating stores, so the root and
    # every operand may carry their own permutation
    permutationVariants = self.findVariants(node)
    iterator = itertools.permutations(node.indices)
    variants = dict()
    for Cs in iterator:
      variants.update( self.variantsFixedRootPermutation(node, ''.join(Cs), permutationVariants) )
    assert variants, f'Could not find implementation for {node}.'
    permutationVariants[node] = variants
    return permutationVariants

  def visit_Elementwise(self, node):
    scaling = node.scalingOperands()
    if scaling is None:
      return self.allPermutationsNoCostNAryOp(node)

    # a scaling keeps the permutation of the term it scales; the rank-0 operand
    # has only the empty one, but still needs an entry, since the choices are
    # handed back to the children in order
    term = scaling[1]
    permutationVariants = self.findVariants(node)
    variants = dict()
    for key, variant in permutationVariants[term].items():
      choices = [key if child is term else str(child.indices) for child in node]
      variants[key] = self.Variant(variant._cost, choices)
    assert variants, f'Could not find implementation for {node}.'
    permutationVariants[node] = variants
    return permutationVariants

  def visit_Reduction(self, node):
    permutationVariants = self.findVariants(node)
    tV = permutationVariants[node.term()]
    minCost = LoGCost()
    minTind = None
    for Tind in sorted(tV):
        cost = tV[Tind]._cost
        if cost < minCost:
            minCost = cost
            minTind = Tind
    assert minTind is not None
    iterator = itertools.permutations(node.indices)
    permutationVariants[node] = {''.join(Cs): self.Variant(minCost, [minTind]) for Cs in iterator}
    return permutationVariants

  def visit_Contraction(self, node):
    permutationVariants = self.findVariants(node)

    variants = dict()
    iterator = itertools.permutations(node.indices)
    for Cs in iterator:
      C = ''.join(Cs)
      minCost = LoGCost()
      minAind = None
      minBind = None
      lV = permutationVariants[node.leftTerm()]
      rV = permutationVariants[node.rightTerm()]
      for Aind in sorted(lV):
        for Bind in sorted(rV):
          log = LoG(node, Aind, Bind, C, self._pointwise)
          if log is not None:
            cost = log.cost() + lV[Aind]._cost + rV[Bind]._cost
            if cost < minCost:
              minCost = cost
              minAind = Aind
              minBind = Bind
      if minAind is not None and minBind is not None:
        variants[C] = self.Variant(minCost, [minAind, minBind])
    assert variants, 'Could not find implementation for Contraction.'
    permutationVariants[node] = variants
    return permutationVariants

class PrintEquivalentSparsityPatterns(Visitor):
  colors = None
  plt = None
  pltSpec = None
  colorsSpec = None
  mpl_load_attempt = False

  @classmethod
  def load_mpl(cls):
    if not cls.mpl_load_attempt:
      # Optional modules
      import importlib.util
      mplSpec = importlib.util.find_spec('matplotlib')
      pltSpec = importlib.util.find_spec('matplotlib.pylab') if mplSpec else None
      colorsSpec = importlib.util.find_spec('matplotlib.colors') if mplSpec else None
      try:
        if pltSpec:
          cls.plt = importlib.util.module_from_spec(pltSpec)
          pltSpec.loader.exec_module(cls.plt)
      except:
        print('An exception occured trying to load matplotlib. This can be ignored in most cases')
        cls.plt = None
      if colorsSpec:
        cls.colors = importlib.util.module_from_spec(colorsSpec)
        colorsSpec.loader.exec_module(cls.colors)
      cls.mpl_load_attempt = True

  def __init__(self, directory):
    self.load_mpl()
    if not (self.pltSpec and self.colorsSpec):
      raise NotImplementedError('Missing modules matplotlib')
    self._directory = directory
    self._cmap = self.colors.ListedColormap(['white', 'black'])
    self._norm = self.colors.BoundaryNorm([0.0, 0.5, 1.0], 2, clip=True)

  def generic_visit(self, node):
    nameFun = getattr(node, 'name', None)
    name = nameFun() if nameFun else '_result'
    baseDirectory = self._directory
    counter = 0
    for child in node:
      if len(child) > 0:
        self._directory = os.path.join(baseDirectory, '{}_{}'.format(counter, type(child).__name__))
      else:
        self._directory = baseDirectory
      os.makedirs(self._directory, exist_ok=True)
      self.visit(child)
      counter = counter + 1
    fileName = os.path.join(baseDirectory, name + '.pdf')
    file_name_mm = os.path.join(baseDirectory, name + '.mtx')
    eqspp = node.eqspp()
    pattern = eqspp.as_ndarray()
    with open(file_name_mm, 'w') as f:
      f.write('%%TensorMarket tensor coordinate real general\n')
      nzs = pattern.nonzero()
      if nzs:
        f.write('{} {}\n'.format(' '.join(str(s) for s in pattern.shape), len(nzs[0])))
        for idx in zip(*nzs):
          f.write('{} {}\n'.format(' '.join(str(i) for i in idx), float(pattern[idx])))
    nSubplots = 1
    for dim in range(2, eqspp.ndim):
      nSubplots *= eqspp.shape[dim]
    nrows = math.ceil(math.sqrt(nSubplots))
    ncols = math.ceil(nSubplots / nrows)
    fig, axs = self.plt.subplots(nrows, ncols)
    if ncols > 1:
      axs = [y for x in axs for y in x]
    if nSubplots == 1:
      axs.imshow(pattern.astype(bool), cmap=self._cmap, norm=self._norm)
    else:
      nSubplot = 0
      for index in ndindex(*list(eqspp.shape)[2:]):
        sl = pattern[(slice(None, None), slice(None, None)) + index]
        axs[nSubplot].imshow(sl.astype(bool), cmap=self._cmap, norm=self._norm)
        axs[nSubplot].set_title('(:,:,{})'.format(','.join(str(i) for i in index)), y=1.2)
        nSubplot = nSubplot + 1
    # self.plt.setp(axs, xticks=arange(eqspp.shape[1]), yticks=arange(eqspp.shape[0]))
    fig.tight_layout()
    fig.savefig(fileName, bbox_inches='tight')
    self.plt.close()
    self._directory = baseDirectory


class FindPrefetchCapabilities(Visitor):
  def generic_visit(self, node):
    sizes = collections.OrderedDict()
    for child in node:
      sizes.update( self.visit(child) )
    return sizes

  def visit_LoopOverGEMM(self, node):
    sizes = self.generic_visit(node)
    sizes[node] = node.memoryLayout().requiredReals()
    return sizes

class ComputeConstantExpression(Visitor):
  def __init__(self, dtype = float64):
    self._dtype = dtype

  def generic_visit(self, node):
    return [self.visit(child) for child in node]

  def visit_Einsum(self, node):
    terms = self.generic_visit(node)
    childIndices = [child.indices for child in node]
    assert None not in childIndices and node.indices is not None, f'Use DeduceIndices before {self.__class__.__name__}.'
    einsumDescription = ','.join(indices.tostring() for indices in childIndices)
    einsumDescription = '{}->{}'.format(einsumDescription, node.indices.tostring())
    return einsum(einsumDescription, *terms)

  def visit_IndexedTensor(self, node):
    term = node.tensor.values_as_ndarray(self._dtype)
    assert term is not None, f'{self.__class__.__name__} may only be used when all involved tensors are constant.'
    return term

  def visit_Reduction(self, node):
    terms = self.generic_visit(node)
    assert len(terms) == 1
    # find() wants a single index name, not the Indices object reductionIndex() returns
    indexpos = node.term().indices.find(node.sumIndexName())
    return apply_along_axis(lambda x: reduce(node.optype.call, x), indexpos, terms[0])

  def visit_Elementwise(self, node):
    terms = self.generic_visit(node)
    target = node.indices.tostring()

    def align(indices, tensor):
      # reorder the operand's own indices into the node's order, then give it a
      # length-1 axis for every index it does not carry, so numpy broadcasts it
      own = indices.tostring()
      order = ''.join(idx for idx in target if idx in own)
      tensor = np.einsum(f'{own}->{order}', tensor)
      shape = tuple(tensor.shape[order.index(idx)] if idx in order else 1 for idx in target)
      return tensor.reshape(shape)

    aligned = [align(child.indices, terms[i]) for i,child in enumerate(node)]
    return node.optype.call(*node.fillTerms(aligned))

  def visit_Accumulate(self, node):
    terms = self.generic_visit(node)
    permute = lambda indices, tensor: tensor.transpose(tuple(indices.find(idx) for idx in node.indices))
    return reduce(node.optype.call, [permute(child.indices, terms[i]) for i,child in enumerate(node)])

class ComputeIndexSet(CachedVisitor):
  def generic_visit(self, node):
    union = set()
    for child in node:
      union = union | super().visit(child)
    return union

  def visit_IndexedTensor(self, node):
    return set(node.indices)
