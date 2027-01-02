from ..ops import CBinaryOperatorMixin
from ..type import Datatype
from .address import address
from .core import ValueOp
from .ops import (Arith, Call, Const, Fold, If, Load, Loop, Memset, Pointer,
                  Read, Scope, Store, Yield)


#: What a loop variable is called in the generated code, before its index
#: name. Anything that emits its own loops into the same scope has to spell
#: them the same way.
INDEX_PREFIX = '_'


def _writtenBy(op):
  """The buffers an operation writes itself, not those of what it holds.

  A pointer that is handed over is a name of its own: what is written through
  it is stated by the call, which names the buffer behind it.
  """
  if isinstance(op, (Store, Memset)):
    return [op.buffer.name]
  if isinstance(op, Call):
    return [buffer.name for buffer in op.writes or ()]
  return []


class CppEmitter:
  """Writes a region out as C++.

  A value is spelled where it is used unless it has to be a local. It has to
  be one when it is read more than once, when it is read from a loop it is not
  defined in, when what it is read from is written in between, or when it
  asked to be: in each of those cases spelling it again would be a second read
  of something the kernel may itself write, or a second evaluation of an
  expression that was meant to be evaluated once.
  """

  def __init__(self, cpp, routineCache=None, prefix=INDEX_PREFIX, conditionName=str):
    """`conditionName`: what the code calls a condition that a guard reads."""
    self._cpp = cpp
    self._routineCache = routineCache
    self._prefix = prefix
    self._conditionName = conditionName
    self._names = {}
    self._taken = [set()]
    self._counter = 0

  def emit(self, region):
    self._names = {}
    self._taken = [set()]
    self._counter = 0
    self._findLocals(region)
    self._emitRegion(region)

  def _findLocals(self, region):
    """Which values need a local of their own."""
    self._locals = set()
    self._defined = {}
    self._uses = {}
    #: per value, the buffers that spelling it out reads, and when it was
    #: defined; per buffer, when it was last written
    self._reads = {}
    self._written = {}
    self._time = 0
    self._visit(region, 0)
    return self._locals

  def _visit(self, region, depth):
    for op in region.ops:
      for operand in op.operands():
        self._use(operand, depth)
      if isinstance(op, ValueOp):
        self._defined[id(op)] = (depth, self._time)
        self._reads[id(op)] = self._readBy(op)
        if op.materialize:
          self._locals.add(id(op))
      for nested in op.regions():
        self._visit(nested, depth + 1)
      written = _writtenBy(op)
      if written:
        self._time += 1
        self._written.update((name, self._time) for name in written)

  def _use(self, operand, depth):
    self._uses[id(operand)] = self._uses.get(id(operand), 0) + 1
    if isinstance(operand, (Const, Read)):
      # a literal and a name are spelled again wherever they are used; there
      # is nothing to recompute and nothing to read twice
      return
    home, defined = self._defined.get(id(operand), (depth, self._time))
    if self._uses[id(operand)] > 1 or home != depth \
       or any(self._written.get(name, 0) > defined
              for name in self._reads.get(id(operand), ())):
      self._locals.add(id(operand))

  def _readBy(self, op):
    """The buffers that are read where the value is spelled out."""
    if isinstance(op, Load):
      return {op.buffer.name}
    read = set()
    for operand in op.operands():
      if id(operand) not in self._locals:
        read |= self._reads.get(id(operand), set())
    return read

  def _emitRegion(self, region, scoped=False):
    """`scoped` where the region is written inside braces of its own."""
    if scoped:
      self._taken.append(set(self._taken[-1]))
    for op in region.ops:
      self._emitOp(op)
    if scoped:
      self._taken.pop()

  def _emitOp(self, op):
    if isinstance(op, Fold):
      self._emitFold(op)
      return
    if isinstance(op, Pointer):
      name = self._name(op)
      offset = address(op.buffer.memoryLayout, op.coords, op.axes)
      start = '' if offset.isConstant() and offset.constant() == 0 \
              else f' + {offset.ccode(self._prefix)}'
      const = 'const' if op.const else ''
      attribute = '[[maybe_unused]] ' if op.maybeUnused else ''
      self._cpp(f'{attribute}{op.datatype.ctype()} {const}* {name} = {op.buffer.name}{start};')
      return
    if isinstance(op, Call):
      op.flops = op.generate(self._cpp, self._routineCache)
      return
    if isinstance(op, Yield):
      # what the region contributes is spelled by whoever holds it
      return
    if isinstance(op, ValueOp):
      if id(op) in self._locals:
        name = self._name(op)
        self._cpp(f'{op.datatype.ctype()} const {name} = {self._expression(op)};')
      return
    if isinstance(op, Store):
      self._cpp(self._store(op))
      return
    if isinstance(op, Memset):
      pointer = op.buffer.name if op.offset == 0 else f'{op.buffer.name} + {op.offset}'
      self._cpp.memset(pointer, op.count, op.buffer.datatype.ctype())
      return
    if isinstance(op, If):
      # a guard around nothing is nothing to run, and deciding it is a read
      # of a value, which changes nothing by being left undone
      if len(op.region) > 0:
        with self._cpp.If(f'({op.condition.ccode(self._conditionName)})'):
          self._emitRegion(op.region, scoped=True)
      return
    if isinstance(op, Scope):
      with self._cpp.AnonymousScope():
        self._emitRegion(op.region, scoped=True)
      return
    if isinstance(op, Loop):
      self._emitLoop(op)
      return
    raise NotImplementedError(f'{type(op).__name__} has no C++ spelling.')

  def _emitLoop(self, loop):
    if loop.isUnrollable():
      raise ValueError(
        'a loop that states its entries has no C++ spelling; unroll it first.')
    if loop.collapse is not None:
      self._cpp(f'#pragma omp simd collapse({loop.collapse})')
    elif loop.simd:
      self._cpp('#pragma omp simd')
    index = f'{self._prefix}{loop.index[0].name}'
    domain = loop.domain
    with self._cpp.For(f'int {index} = {domain.start}; {index} < {domain.stop}; ++{index}'):
      self._emitRegion(loop.region, scoped=True)

  def _emitFold(self, fold):
    """An accumulator, a loop over the index, and a combination per step."""
    name = self._name(fold)
    running = fold.running or fold.datatype
    neutral = running.literal(fold.operation.neutral(fold.datatype))
    self._cpp(f'{running.ctype()} {name} = {neutral};')
    index = f'{self._prefix}{fold.index.name}'
    domain = fold.domain
    if fold.simd:
      self._cpp(f'#pragma omp simd reduction({fold.operation.cppname()}:{name})')
    with self._cpp.For(
        f'int {index} = {domain.start}; {index} < {domain.stop}; ++{index}'):
      self._emitRegion(fold.region, scoped=True)
      self._cpp(self._combine(name, fold.operation, self._value(fold.yielded())))

  def _combine(self, target, operation, value):
    """`target <op>= value`, however that operation is spelled."""
    if operation is None:
      return f'{target} = {value};'
    if isinstance(operation, CBinaryOperatorMixin):
      return f'{target} {operation.cppname()}= {value};'
    return f'{target} = {operation.callstr(target, value)};'

  def _store(self, store):
    return self._combine(self._access(store.buffer, store.coords),
                         store.accumulate, self._value(store.value))

  def _access(self, buffer, coords):
    return f'{buffer.name}[{address(buffer.memoryLayout, coords).ccode(self._prefix)}]'

  def _name(self, value):
    """What this value is called, which is nothing else's name.

    A value may ask for a name, and two of them in one scope may well ask for
    the same one; the second gets it with a number after it. Two scopes are
    free to use the same name, which is what lets a name be handed to a
    generator that writes the scope's contents itself.
    """
    if id(value) not in self._names:
      wanted = value.name or f'{self._prefix}v{self._counter}'
      self._counter += 1
      name, taken = wanted, 0
      while name in self._taken[-1]:
        taken += 1
        name = f'{wanted}{taken}'
      self._taken[-1].add(name)
      self._names[id(value)] = name
    return self._names[id(value)]

  def _value(self, value):
    """How a use of this value reads: its name, or the expression itself."""
    if id(value) in self._locals:
      return self._name(value)
    return self._expression(value)

  def _expression(self, value):
    if isinstance(value, Const):
      return self._literal(value)
    if isinstance(value, Read):
      return value.expression
    if isinstance(value, Load):
      return self._access(value.buffer, value.coords)
    if isinstance(value, Arith):
      return self._arith(value)
    raise NotImplementedError(f'{type(value).__name__} has no C++ spelling.')

  def _literal(self, value):
    if value.datatype is not None:
      return value.datatype.literal(value.value)
    if isinstance(value.value, bool):
      return Datatype.BOOL.literal(value.value)
    if isinstance(value.value, float):
      return Datatype.F64.literal(value.value)
    return str(value.value)

  def _arith(self, value):
    args = [self._operand(arg) for arg in value.args]
    if isinstance(value.operation, CBinaryOperatorMixin) and len(args) == 2:
      return f'{args[0]} {value.operation.cppname()} {args[1]}'
    return value.operation.callstrAs(value.datatype, *args)

  def _operand(self, value):
    """An operand of an operation, parenthesised where it has to be.

    A name, a literal and an entry of a buffer bind tighter than any operator
    and are written as they are; anything built from an operator is bracketed
    rather than compared against a precedence table.
    """
    code = self._value(value)
    if id(value) in self._locals or isinstance(value, (Const, Read, Load)):
      return code
    return f'({code})'
