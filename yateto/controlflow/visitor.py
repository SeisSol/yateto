from ..ast.visitor import Visitor
from yateto import Scalar
from .graph import *
from ..memory import DenseMemoryLayout
from ..ast.node import Permute, Broadcast

class AST2ControlFlow(Visitor):
  TEMPORARY_RESULT = '_tmp'
  
  def __init__(self, simpleMemoryLayout=False):
    self._tmp = 0
    self._cfg = []
    self._writable = set()
    self._simpleMemoryLayout = simpleMemoryLayout
  
  def cfg(self):
    return self._cfg + [ProgramPoint(None)]

  def _ml(self, node):
    return DenseMemoryLayout(node.shape()) if self._simpleMemoryLayout else node.memoryLayout()
  
  def _addTransformOp(self, permute, variable):
    if not self._simpleMemoryLayout:
      permute.setEqspp( permute.computeSparsityPattern() )
      permute.computeMemoryLayout()
    result = self._nextTemporary(permute)
    action = ProgramAction(result, Expression(permute, self._ml(permute), [variable]), False)
    self._addAction(action)
    return result

  def _addPermuteIfRequired(self, indices, term, variable):
    result = variable
    if indices != term.indices:
      # always assume that we write into the _bigger_ output
      # (otherwise, there'd need to be a reduction/IndexSum first)
      assert term.indices <= indices

      order = [idx for idx in indices if idx in term.indices]
      termOrder = [idx for idx in term.indices]

      intermediate = variable
      inode = term
      if order != termOrder:
        # permute needed, run before broadcast
        inode = Permute.subPermute(term, indices)
        intermediate = self._addTransformOp(inode, variable)
      
      result = intermediate
      if len(term.indices) != len(indices):
        # broadcast needed, more output than input indices
        result = self._addTransformOp(Broadcast(inode, indices), intermediate)

    return result

  def generic_visit(self, node):
    variables = [self.visit(child) for child in node]
    
    result = self._nextTemporary(node)
    action = ProgramAction(result, Expression(node, self._ml(node), variables), False)
    self._addAction(action)
    
    return result
  
  def visit_SliceView(self, node):
    var = self.visit(node.term())
    ml = node.getMemoryLayout(var.memoryLayout())
    return VariableView(var, ml, node.eqspp())

  def visit_Add(self, node):
    summands = [(child, self.visit(child)) for child in node]
    assert len(summands) > 1

    # An output among the summands goes first, so that the sum can be formed in
    # it. It takes its node along, which knows the order of its indices.
    summands.sort(key=lambda summand: int(not summand[1].writable) + int(not summand[1].isGlobal()))

    tmp = self._nextTemporary(node)
    add = False
    for child, var in summands:
      rhs = self._addPermuteIfRequired(node.indices, child, var)
      action = ProgramAction(tmp, rhs, add)
      self._addAction(action)
      add = True
    
    return tmp
  
  def visit_ScalarMultiplication(self, node):
    variable = self.visit(node.term())

    result = self._nextTemporary(node)
    action = ProgramAction(result, variable, False, node.scalar())
    self._addAction(action)
    
    return result
  
  def visit_Assign(self, node):
    self.updateWritable(node[0].name())
    variables = [self.visit(child) for child in node]

    rhs = self._addPermuteIfRequired(node.indices, node.rightTerm(), variables[1])
    action = ProgramAction(variables[0], rhs, False)
    self._addAction(action)
    
    return variables[0]
  
  def visit_IndexedTensor(self, node):
    return Variable(node.name(), node.name() in self._writable, self._ml(node), node.eqspp(), node.tensor, is_temporary=node.tensor.temporary)

  def _addAction(self, action):
    self._cfg.append(ProgramPoint(action))

  def _nextTemporary(self, node):
    name = f'{self.TEMPORARY_RESULT}{self._tmp}'
    self._tmp += 1
    return Variable(name, True, self._ml(node), node.eqspp(), is_temporary=True)

  def updateWritable(self, name):
    self._writable = self._writable | {name}
    # Set variables writable that were added beforehand
    for pp in self._cfg:
      if pp.action:
        pp.action.setVariablesWritable(name)

class SortedGlobalsList(object):
  def visit(self, cfg):
    V = set()
    for pp in cfg:
      if pp.action:
        V = V | pp.action.result.variables() | pp.action.variables()
    return sorted([var for var in V if var.isGlobal()], key=lambda x: str(x))

class SortedPrefetchList(object):
  def visit(self, cfg):
    V = set()
    for pp in cfg:
      if pp.action and pp.action.isRHSExpression() and pp.action.term.node.prefetch is not None:
        V = V | {pp.action.term.node.prefetch}
    return sorted([v for v in V], key=lambda x: x.name())

class ScalarsSet(object):
  def visit(self, cfg):
    S = set()
    for pp in cfg:
      if pp.action:
        if isinstance(pp.action.scalar, Scalar):
          S = S | {pp.action.scalar}
    return S

class PrettyPrinter(object):
  def __init__(self, printPPState = False):
    self._printPPState = printPPState

  def visit(self, cfg):
    for pp in cfg:
      if self._printPPState:
        if pp.live:
          print('L =', pp.live)
        if pp.initBuffer:
          print('Init =', pp.initBuffer)
      if pp.action:
        actionRepr = str(pp.action.term)
        if pp.action.scalar is not None:
          actionRepr = str(pp.action.scalar) + ' * ' + actionRepr
        print( '  {} {} {}'.format(pp.action.result, '+=' if pp.action.add else '=', actionRepr) )
