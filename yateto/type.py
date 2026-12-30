import copy
import dataclasses
import re
from typing import ClassVar
from numpy import ndarray, zeros, float64
from .memory import DenseMemoryLayout, MemoryLayout, MemoryLayoutView
from . import aspp
from enum import Enum
import math

import numpy as np

class TypeFlavor(Enum):
  """Selects the spelling of a datatype for a given consumer."""
  DEFAULT = 0
  EIGEN = 1

class Datatype(Enum):
  BOOL = 0
  I8 = 1
  I16 = 2
  I32 = 3
  I64 = 4
  F32 = 5
  F64 = 6
  F16 = 7
  BF16 = 8
  F128 = 9

  def __str__(self):
    return {
      Datatype.BOOL: 'bool',
      Datatype.I8: 'i8',
      Datatype.I16: 'i16',
      Datatype.I32: 'i32',
      Datatype.I64: 'i64',
      Datatype.F32: 'f32',
      Datatype.F64: 'f64',
      Datatype.F128: 'f128',
      Datatype.F16: 'f16',
      Datatype.BF16: 'bf16',
    }[self]

  def ctype(self, flavor=TypeFlavor.DEFAULT):
    if flavor == TypeFlavor.EIGEN:
      # Eigen has its own scalar wrappers for the non-standard FP formats
      eigen = {
        Datatype.F16: 'Eigen::half',
        Datatype.BF16: 'Eigen::bfloat16',
      }
      if self in eigen:
        return eigen[self]
    return {
      Datatype.BOOL: 'bool',
      Datatype.I8: 'int8_t',
      Datatype.I16: 'int16_t',
      Datatype.I32: 'int32_t',
      Datatype.I64: 'int64_t',
      Datatype.F32: 'float',
      Datatype.F64: 'double',
      Datatype.F16: 'yateto::f16_ty',
      Datatype.BF16: 'yateto::bf16_ty',
      Datatype.F128: 'yateto::f128_ty',
    }[self]

  def isFloat(self):
    return self in (Datatype.F16, Datatype.BF16, Datatype.F32, Datatype.F64, Datatype.F128)

  def isInteger(self):
    return self in (Datatype.I8, Datatype.I16, Datatype.I32, Datatype.I64)

  def isBool(self):
    return self == Datatype.BOOL

  def bits(self):
    return 1 if self == Datatype.BOOL else 8 * self.size()

  def limits(self):
    """(lowest, max) representable value; None for the FP types (use infinity there)."""
    if self == Datatype.BOOL:
      return (False, True)
    if self.isInteger():
      return (-2**(self.bits() - 1), 2**(self.bits() - 1) - 1)
    return (None, None)

  def nptype(self):
    # NOTE: np.bool was removed in numpy 1.24, np.float128 does not exist on all
    #       platforms (e.g. macOS/arm64, Windows). Hence the guarded lookups.
    return {
      Datatype.BOOL: np.bool_,
      Datatype.I8: np.int8,
      Datatype.I16: np.int16,
      Datatype.I32: np.int32,
      Datatype.I64: np.int64,
      Datatype.F32: np.float32,
      Datatype.F64: np.float64,
      Datatype.F16: np.float16,
      Datatype.BF16: np.float32, # NYI
      Datatype.F128: getattr(np, 'float128', np.longdouble),
    }[self]

  def size(self):
    # unpacked size
    return {
      Datatype.BOOL: 1,
      Datatype.I8: 1,
      Datatype.I16: 2,
      Datatype.I32: 4,
      Datatype.I64: 8,
      Datatype.F32: 4,
      Datatype.F64: 8,
      Datatype.F16: 2,
      Datatype.BF16: 2,
      Datatype.F128: 16,
    }[self]

  @staticmethod
  def asnumber(value):
    """Turns whatever a caller stored into a number the branches below can read.

    ``Tensor.values()`` keeps its entries as strings, so a literal request can
    arrive as `'nan'` just as easily as as `float('nan')`. Everything that
    decides how a value is spelled -- finiteness, saturation, truthiness --
    needs to see the number, so the conversion happens once, here, rather than
    in each branch. Integers and booleans pass through untouched so that they
    keep their exact value and their truthiness.
    """
    if isinstance(value, (bool, int)):
      return value
    return float(value)

  def holds(self, value):
    """Whether a number of Python, next to values of this datatype, counts as one of them.

    A float does not count as an integer, a whole one like 3.0 neither: a
    quotient of an integer and 3.0 has a fraction.
    """
    if self.isFloat():
      return True
    if self.isBool():
      return isinstance(value, bool)
    return isinstance(value, int)

  def safeint(self, value):
    # allow inf/-inf to be treated as int: saturate at the type's own limits
    lo, hi = self.limits()
    if lo is None:
      lo, hi = -2**63, 2**63 - 1
    if value != value: # NaN
      return 0
    return int(max(lo, min(hi, value)))

  def literal(self, value):
    value = self.asnumber(value)

    # Non-finite values have no literal spelling in C/C++; route them through
    # <limits> instead. For the integer types they saturate.
    if isinstance(value, float) and not math.isfinite(value):
      ctype = self.ctype()
      if math.isnan(value):
        if self.isFloat():
          return f'std::numeric_limits<{ctype}>::quiet_NaN()'
        return self.literal(0)
      if self.isFloat():
        sign = '-' if value < 0 else ''
        return f'{sign}std::numeric_limits<{ctype}>::infinity()'
      if self.isBool():
        return 'true' if value > 0 else 'false'
      # integers: saturate
      return f'std::numeric_limits<{ctype}>::{"max" if value > 0 else "lowest"}()'

    # (note: the extra lambda mapping is needed to prevent type errors)
    return {
      Datatype.BOOL: lambda value: 'true' if value else 'false',
      Datatype.I8: lambda value: f'static_cast<int8_t>({self.safeint(value)}LL)',
      Datatype.I16: lambda value: f'static_cast<int16_t>({self.safeint(value)}LL)',
      Datatype.I32: lambda value: f'static_cast<int32_t>({self.safeint(value)}LL)',
      Datatype.I64: lambda value: f'static_cast<int64_t>({self.safeint(value)}LL)',
      Datatype.F32: lambda value: f'{float(value):.16}f',
      # Shortest spelling that reads back as the same double. A fixed field
      # cannot do both jobs: 16 significant digits do not determine a binary64
      # and 17 pad most values with a digit nobody needs.
      Datatype.F64: lambda value: repr(float(value)),
      Datatype.F16: lambda value: f'static_cast<yateto::f16_ty>({float(value):.16})',
      Datatype.BF16: lambda value: f'static_cast<yateto::bf16_ty>({float(value):.16})',
      Datatype.F128: lambda value: f'static_cast<yateto::f128_ty>(YATETO_F128_C({float(value):.36}))',
    }[self](value)

class AddressingMode(Enum):
  DIRECT = 0
  STRIDED = 1
  INDIRECT = 2
  SCALAR = 3
  #: The data is part of the generated code.
  #:
  #: Not an address at all, and that is the whole of it: there is no
  #: parameter, no storage and nothing to bind, because the generator writes
  #: the numbers into the kernel. Only a tensor whose values are known can
  #: state it, which is what `Tensor` checks.
  #:
  #: What it buys is the structure: a zero costs nothing, a one is not a
  #: multiplication, and the operand needs no layout, no padding and no
  #: alignment. What it costs is instruction memory, which is not free and
  #: on a GPU is often the binding resource -- so this is a choice to make
  #: per occurrence and per target, not a property a tensor is born with.
  #:
  #: Which is how it is settled: the tensor states the mode, and every
  #: occurrence asks the generator that reads it. One that writes the
  #: numbers into its code takes the operand as it is; one that reads its
  #: operands through an address gets the tensor from memory instead -- the
  #: kernel declares a member for it, the pool holds its numbers and
  #: `bindGlobals` binds them -- and the generation says so. The same
  #: selector can therefore be spelled out in the element-wise statement that
  #: reads it and be a pool constant in the GEMM that reads it too.
  IMMEDIATE = 4
  #: An element's data at `base + index[n] * stride + offset`.
  #:
  #: The data of a subset of the cells, or of all of them in another order,
  #: where the cells are stored one after the other: the launch is handed one
  #: list of cell indices, `elementIndices`, and element `n` of the launch is
  #: cell `index[n]`. One list per launch, shared by every operand addressed
  #: this way, and as long as the launch has elements.
  #:
  #: An input may name a cell twice and in any order. An output written
  #: through two entries that name one cell is undefined: two elements write
  #: the same memory at the same time, and an accumulation adds up neither
  #: sum completely.
  INDEXED = 5
  #: An element's data at `vars[index[n] * slots + slot] + offset`.
  #:
  #: The cell's own pointer, one indirection deeper than `INDEXED`: `vars`
  #: holds `slots` pointers a cell -- one for each face of it, say -- and the
  #: operand is the data the `slot`-th of them points at. What a pointer list
  #: per operand reaches through a table built per launch, this reaches
  #: through what the cells already hold, by the same index list.
  INDEXED_POINTER = 6

  def __str__(self):
    # the messages that name a mode are read by whoever wrote the kernel
    # description, and `AddressingMode.IMMEDIATE` is not how they wrote it
    return self.name.lower()

  @property
  def mode(self):
    """The mode itself, which is what an `ElementAddressing` is a mode of.

    So that a site asking which mode an operand has asks one question of
    either form, rather than comparing a parameterized one against a bare
    mode -- which it never equals.
    """
    return self

  def isPassedAsArgument(self):
    """Whether the operand appears in the kernel's signature."""
    return self is not AddressingMode.IMMEDIATE

  def hasStorage(self):
    """Whether the operand is read through a memory layout.

    The question almost every generator actually asks. Asking it here rather
    than naming the modes that answer it at each site is what keeps a further
    mode from being a dozen comparisons: a mode that is not storage is one
    that no address arithmetic applies to, whatever the reason.
    """
    return self in (AddressingMode.DIRECT,
                    AddressingMode.STRIDED,
                    AddressingMode.INDIRECT,
                    AddressingMode.INDEXED,
                    AddressingMode.INDEXED_POINTER)

  def isPassedByValue(self):
    """Whether the operand is handed over as a value rather than a pointer."""
    return self is AddressingMode.SCALAR

  def isIndexed(self):
    """Whether an element's data is reached through the launch's index list."""
    return self in (AddressingMode.INDEXED, AddressingMode.INDEXED_POINTER)

  def pointer_type(self):
    if not self.isPassedAsArgument():
      raise ValueError(
        f'{self} operands are not passed, so they have no parameter to spell '
        f'a type for.')
    return {
      AddressingMode.DIRECT: '*',
      AddressingMode.STRIDED: '*',
      AddressingMode.INDIRECT: '**',
      AddressingMode.SCALAR: '',
      AddressingMode.INDEXED: '*',
      AddressingMode.INDEXED_POINTER: '**',
    }[self]


class _Runtime(Enum):
  """The value of a parameter a kernel is handed when it runs.

  An enum member rather than a string or a bare object, so that it stays
  itself through `copy.deepcopy` and pickling: a generator that copies a
  description it then asks `is RUNTIME` gets the answer it would have got
  from the original.
  """
  RUNTIME = 'runtime'

  def __str__(self):
    return self.value

  def __repr__(self):
    return 'RUNTIME'


#: A parameter of an element's address that is not a number yet: the kernel
#: takes it as an argument, and its struct has a member for the caller to set
#: (`stride_<name>`, `slot_<name>`), as it has `extraOffset_<name>` today.
RUNTIME = _Runtime.RUNTIME


def _parameter(value, what, minimum, runtime):
  """`value` as a plain int of at least `minimum`, or RUNTIME where admitted."""
  if value is RUNTIME:
    if not runtime:
      raise ValueError(f'{what} has to be a number; it cannot be bound at run time.')
    return value
  if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
    raise ValueError(f'{what} has to be an integer{" or RUNTIME" if runtime else ""}, '
                     f'got {value!r}.')
  if int(value) < minimum:
    raise ValueError(f'{what} has to be at least {minimum}, got {value}.')
  return int(value)


@dataclasses.dataclass(frozen=True)
class ElementAddressing:
  """An addressing mode with the parameters its address takes.

  The modes say how an element of the batch is reached; these say where, in
  numbers, which the bare modes leave at the default every generator assumes:

  * `stride` (`STRIDED`, `INDEXED`): elements from one cell's data to the
    next one's. `None` is the stored size of one element, which is what a
    bare `STRIDED` means; a number is anything else -- a member of a struct
    is a struct apart. `RUNTIME` makes it a kernel argument.
  * `offset` (every mode that reaches an element): elements from where the
    address points to the data, known when the kernel is generated -- the
    member's place in the struct. What is only known at run time is the
    `extraOffset_<name>` every such operand already has, and it adds to this.
  * `slots`, `slot` (`INDEXED_POINTER`): how many pointers a cell holds, and
    which of them the operand is. `slot` may be `RUNTIME`.

  Equal to another one with the same mode and parameters, and never to a
  bare `AddressingMode`: a site that compares an operand's addressing with
  `AddressingMode.STRIDED` does so to assume the default stride, and a
  strided operand with a stride of its own is exactly the one it must not
  match. Such a site falls through to whatever it does with a mode it does
  not know, which refuses rather than miscompiles; a site that understands
  the parameters asks `mode` and reads them.

  Made through `strided`, `indexed`, `indexedPointer` and `indirect`, which
  hand back the bare mode where every parameter is its default -- so that a
  description stating the defaults is the description that states nothing.

  A device kernel's business. A kernel on the host is handed one element's
  data per call, as it always was for `STRIDED` and `INDIRECT`: the caller
  points its members at the element itself, and the mode and its parameters
  change nothing there. The alignment a layout promises is a promise about
  every element's address, so a stride or an offset has to keep it.
  """

  mode: AddressingMode
  stride: object = None
  offset: int = 0
  slots: int = 1
  slot: object = 0

  #: The modes that reach an element of the batch, and so take parameters.
  MODES: ClassVar[tuple] = (AddressingMode.STRIDED, AddressingMode.INDIRECT,
                            AddressingMode.INDEXED, AddressingMode.INDEXED_POINTER)

  def __post_init__(self):
    mode = self.mode
    if not isinstance(mode, AddressingMode) or mode not in self.MODES:
      raise ValueError(f'{mode} takes no parameters: only the modes that reach an '
                       f'element of the batch do ({", ".join(str(m) for m in self.MODES)}).')
    stride = self.stride
    if stride is not None:
      if mode not in (AddressingMode.STRIDED, AddressingMode.INDEXED):
        raise ValueError(f'a stride means nothing to {mode}: an element is reached '
                         f'through a pointer of its own, not at a distance from the last.')
      stride = _parameter(stride, 'the stride', 1, runtime=True)
    offset = _parameter(self.offset, 'the offset', 0, runtime=False)
    slots = _parameter(self.slots, 'the number of slots', 1, runtime=False)
    slot = _parameter(self.slot, 'the slot', 0, runtime=True)
    if mode is not AddressingMode.INDEXED_POINTER and (slots != 1 or slot != 0):
      raise ValueError(f'slots mean nothing to {mode}: only {AddressingMode.INDEXED_POINTER} '
                       f'reaches a cell\'s data through one of several pointers.')
    if slot is not RUNTIME and slot >= slots:
      raise ValueError(f'slot {slot} of {slots}: a cell holds {slots} pointer'
                       f'{"s" if slots != 1 else ""}, numbered from 0.')
    # Plain ints, so that the description these end up in is data: `json`
    # refuses a numpy integer.
    for name, value in (('stride', stride), ('offset', offset), ('slots', slots),
                        ('slot', slot)):
      object.__setattr__(self, name, value)

  def __str__(self):
    parts = []
    if self.stride is not None:
      parts.append(f'stride={self.stride}')
    if self.offset:
      parts.append(f'offset={self.offset}')
    if self.slots != 1:
      parts.append(f'slots={self.slots}')
    if self.slot != 0:
      parts.append(f'slot={self.slot}')
    return f'{self.mode}({", ".join(parts)})' if parts else str(self.mode)

  def isDefault(self):
    """Whether every parameter is the one the bare mode means."""
    return (self.stride is None and self.offset == 0 and self.slots == 1
            and self.slot == 0)

  def normalized(self):
    """The bare mode where the parameters are its defaults, else this."""
    return self.mode if self.isDefault() else self

  def isRuntime(self, parameter):
    """Whether `parameter` ('stride' or 'slot') is a kernel argument."""
    return getattr(self, parameter) is RUNTIME

  def isPassedAsArgument(self):
    return self.mode.isPassedAsArgument()

  def hasStorage(self):
    return self.mode.hasStorage()

  def isPassedByValue(self):
    return self.mode.isPassedByValue()

  def isIndexed(self):
    return self.mode.isIndexed()

  def pointer_type(self):
    return self.mode.pointer_type()


def strided(stride=None, offset=0):
  """`STRIDED`, with a stride and an offset of its own; the bare mode where
  both are the defaults."""
  return ElementAddressing(AddressingMode.STRIDED, stride=stride, offset=offset).normalized()


def indexed(stride=None, offset=0):
  """`INDEXED`, with a stride and an offset of its own; the bare mode where
  both are the defaults."""
  return ElementAddressing(AddressingMode.INDEXED, stride=stride, offset=offset).normalized()


def indexedPointer(slots=1, slot=0, offset=0):
  """`INDEXED_POINTER` over `slots` pointers a cell, the `slot`-th of them;
  the bare mode where every parameter is the default."""
  return ElementAddressing(AddressingMode.INDEXED_POINTER, slots=slots, slot=slot,
                           offset=offset).normalized()


def indirect(offset=0):
  """`INDIRECT`, with an offset into what each pointer points at; the bare
  mode where it is 0."""
  return ElementAddressing(AddressingMode.INDIRECT, offset=offset).normalized()


def elementAddressing(addressing):
  """The parameters of `addressing`, as an `ElementAddressing` with the
  defaults filled in; `None` for a mode that reaches no element of the batch
  (`DIRECT`, `SCALAR`, `IMMEDIATE`) and for no mode at all.

  An operand that states no mode gets one deduced for it; deduce first
  (`BatchedOperationsAux.deduce_addresing`) to ask about that one.
  """
  if addressing is None:
    return None
  if isinstance(addressing, ElementAddressing):
    return addressing
  if addressing in ElementAddressing.MODES:
    return ElementAddressing(addressing)
  return None


def _normalizedAddressing(addressing, name):
  """What a tensor stores as its addressing: a bare mode, a parameterized one
  whose parameters are not all defaults, or None."""
  if addressing is None or isinstance(addressing, AddressingMode):
    return addressing
  if isinstance(addressing, ElementAddressing):
    return addressing.normalized()
  raise ValueError(f'{name}: the addressing has to be an AddressingMode or an '
                   f'ElementAddressing (strided, indexed, ...), got {addressing!r}.')

class Symbol(object):
  def __init__(self, datatype):
    # datatype == None is treated as datatype == arch.datatype
    self.datatype = datatype

  def getDatatype(self, arch):
    return arch.datatype if self.datatype is None else self.datatype

class AbstractType(Symbol):
  def __init__(self, name, datatype):
    super().__init__(datatype)
    self._name = name

  @classmethod
  def isValidName(cls, name):
    return re.match(cls.VALID_NAME, name) is not None

  def name(self):
    return self._name

class IdentifiedType(AbstractType):
  BASE_NAME = r'[a-zA-Z]\w*'
  GROUP_INDEX = r'(0|[1-9]\d*)'
  GROUP_INDICES = rf'\(({GROUP_INDEX}(,{GROUP_INDEX})*)\)'
  VALID_NAME = rf'^{BASE_NAME}({GROUP_INDICES})?$'

  def __init__(self, name, namespace=None, datatype=None):
    super().__init__(name, datatype)
    if not self.isValidName(name):
      raise ValueError(f'Invalid name (must match regexp {self.VALID_NAME}): {name}')

    self._name = name
    self.namespace = namespace

    self.datatype = datatype

  def __str__(self):
    return self._name

  @classmethod
  def getGroup(cls, name):
    gis = re.search(cls.GROUP_INDICES, name)
    if gis:
      return tuple(int(gi) for gi in re.split(',', gis.group(1)))
    return tuple()

  def group(self):
    return self.getGroup(self._name)

  @classmethod
  def getBaseName(cls, name):
    return re.match(cls.BASE_NAME, name).group(0)

  def baseName(self):
    return self.getBaseName(self._name)

  @classmethod
  def splitBasename(cls, base_name_with_namespace):
    name_parts = base_name_with_namespace.rsplit('::', 1)
    if len(name_parts) > 1:
      prefix = '{}::'.format(name_parts[0])
    else:
      prefix = ''
    base_name = name_parts[-1]
    return prefix, base_name

  def prefix(self):
    return '{}::'.format(self.namespace) if self.namespace else ''

  def baseNameWithNamespace(self):
    return '{}{}'.format(self.prefix(), self.baseName())

  def nameWithNamespace(self):
    return '{}{}'.format(self.prefix(), self.name())

  def __hash__(self):
    return hash(self._name)

class TensorAttributes:
  """What the caller states about a tensor's data, beyond what the data is.

  The counterpart of `KernelAttributes` for one operand, and checked the same
  way: an unknown key, or a value a known key does not take, is rejected here
  rather than ignored, since an attribute that does nothing looks exactly
  like a typo in one that would have.

  `temporal` says how the data behaves over the time loop. `'invariant'`
  claims it does not change while the kernels that read it run -- SeisSol's
  star matrices, flux solvers and geometry are written at setup and read in
  every time step -- so a generator may compute what depends on such data
  alone once, ahead of the loop, rather than in every call. Without it there
  is no claim either way. Data that a time step changes, such as the material
  of a damage or a plasticity model, must not claim it, and neither can a
  temporary, which lives for one call.

  `padded` says what lies behind the data. `32` claims that what every
  element of the batch has of this tensor begins at a multiple of 32 bytes,
  wherever the kernel is told to find it, and that the memory is the tensor's
  up to the next multiple of 32 bytes behind its last entry: nobody reads
  what is there, so a kernel may write over it. A device moves its memory in
  blocks of such a size, and one that a kernel fills costs it much less than
  one of which it has to keep a part. Without the claim, what follows may be
  the data of the next element, and stays as it is. Whoever allocates the
  data has to see to it; the size of the tensor does not change. A temporary
  is the kernel's own already, so there is nothing to claim.

  Every attribute so far *permits*: it allows an optimization and asks for
  none, so a generator that ignores it builds the kernel it built before,
  which is correct. That is why they travel outside the interface version,
  among the `attrs` a reader may skip (see `ExportGenerator`). An attribute
  that changes what the stored numbers *mean* -- a scale, a storage
  precision, an inner layout -- is the other kind: a generator ignoring it
  computes with the wrong numbers. One joins `KNOWN` only together with a
  field of its own in the description, an interface version bump and a
  reading in yateto's own generators, so that whatever cannot honor it
  refuses the kernel rather than builds it.
  """

  TEMPORAL = 'temporal'
  PADDED = 'padded'
  #: The attributes, and the values each one takes.
  KNOWN = {TEMPORAL: ('invariant',), PADDED: (16, 32, 64, 128)}

  def __init__(self, attrs=None):
    attrs = dict(attrs) if attrs else {}
    unknown = sorted(set(attrs) - set(self.KNOWN))
    if unknown:
      raise ValueError(
        'unknown tensor attribute(s) {}; known are {}'.format(
          ', '.join(repr(key) for key in unknown),
          ', '.join(repr(key) for key in sorted(self.KNOWN))))
    for key, value in attrs.items():
      if value not in self.KNOWN[key]:
        raise ValueError('tensor attribute {!r} takes {}, not {!r}'.format(
          key, ', '.join(repr(known) for known in self.KNOWN[key]), value))
    self._attrs = attrs

  @property
  def timeInvariant(self):
    """Whether the data is claimed not to change over the time loop."""
    return self._attrs.get(self.TEMPORAL) == 'invariant'

  @property
  def padded(self):
    """The size of the blocks of bytes, the first of which begins with the data,
    that belong to it as a whole. None, if there is no claim."""
    return self._attrs.get(self.PADDED)

  def room(self, entries, datatype):
    """How many entries of `datatype` belong to a tensor that stores `entries`:
    these, and up to the end of the last block, where that is claimed."""
    if self.padded is None:
      return entries
    block = max(1, self.padded // datatype.size())
    return -(-entries // block) * block

  def as_dict(self):
    """The attributes as the external code generators get them.

    Only what was set: no attribute means no claim, and an exporter told
    nothing gets nothing, so a tensor without attributes is described as it
    was before there were any.
    """
    return dict(self._attrs)

  def __eq__(self, other):
    if isinstance(other, TensorAttributes):
      return self._attrs == other._attrs
    return NotImplemented

  def __repr__(self):
    return f'TensorAttributes({self._attrs!r})'

class Tensor(IdentifiedType):
  def __init__(self,
               name,
               shape,
               spp=None,
               memoryLayoutClass=DenseMemoryLayout,
               alignStride=False,
               namespace=None,
               datatype=None,
               addressing=None,
               temporary=False,
               attrs=None):
    super().__init__(name, namespace=namespace, datatype=datatype)
    if not isinstance(shape, tuple):
      raise ValueError('shape must be a tuple')

    if any(x < 1 for x in shape):
      raise ValueError('shape must not contain entries smaller than 1')

    if not self.isValidName(name):
      raise ValueError(f'Tensor name invalid (must match regexp {self.VALID_NAME}): {name}')

    self._name = name
    self._shape = shape
    self._values = None

    # default addressing mode. If not given, deduce it. A mode with
    # parameters (`strided`, `indexed`, ...) is stored as the bare mode where
    # its parameters are the defaults (`addressing`).
    self.addressing = addressing

    self.temporary = temporary

    self.setAttributes(attrs)

    if namespace is None:
      self.namespace = ''
    else:
      self.namespace = namespace

    if spp is not None:
      if isinstance(spp, dict):
        if not isinstance(next(iter(spp.values()), False), bool):
          self._values = spp
        npspp = zeros(shape, dtype=bool, order=aspp.general.NUMPY_DEFAULT_ORDER)
        for multiIndex, value in spp.items():
          npspp[multiIndex] = value
        self._spp = aspp.general(npspp)
      elif isinstance(spp, ndarray) or isinstance(spp, aspp.ASpp):
        if isinstance(spp, ndarray):
          if spp.dtype.kind == 'f':
            nonzeros = spp.nonzero()
            self._values = {entry: str(spp[entry]) for entry in zip(*nonzeros)}
        self._setSparsityPattern(spp)
      else:
        raise ValueError(name, 'Matrix values must be given as dictionary (e.g. {(1,2,3): 2.0} or as numpy.ndarray.')
    else:
      self._spp = aspp.dense(shape)
    self._groupSpp = self._spp

    if not self.isPassedAsArgument() and not self.is_compute_constant():
      # Nothing else can supply the data: the mode says the generator writes
      # it into the kernel, and there is no parameter left to pass it through.
      raise ValueError(
        f'{name} is addressed as {self.addressing} but carries no values. '
        f'Give it values, or address it in memory.')

    # None: the device holds the data as the host does (`deviceLayout`).
    self._deviceLayout = None
    self.setMemoryLayout(memoryLayoutClass, alignStride)

  def isPassedByValue(self):
    """Whether this tensor is handed over by value rather than by pointer."""
    return self.addressing is not None and self.addressing.isPassedByValue()

  def hasStorage(self):
    """Whether this tensor is read through its memory layout.

    A tensor that states no mode gets one of the memory modes deduced for
    it, so the answer is the same for all of them and the question can be
    settled without deducing which.
    """
    return self.addressing is None or self.addressing.hasStorage()

  def isPassedAsArgument(self):
    """Whether this tensor appears in the kernel's signature."""
    return self.addressing is None or self.addressing.isPassedAsArgument()

  @property
  def addressing(self):
    """How an element of the batch reaches this tensor's data: an
    `AddressingMode`, an `ElementAddressing` (a mode with parameters), or None
    for the mode deduced from what the tensor is."""
    return self._addressing

  @addressing.setter
  def addressing(self, addressing):
    # One spelling per meaning: a mode with every parameter at its default is
    # the bare mode, so that the two are one tensor and one description, and
    # whatever compares against the bare mode finds it.
    self._addressing = _normalizedAddressing(addressing, self._name)

  def inMemory(self):
    """This tensor, read through an address rather than written into the code.

    The same name, numbers, pattern and layout -- the pool entry for it -- for
    an occurrence whose generator cannot take the tensor as it is addressed.
    """
    twin = copy.copy(self)
    twin.addressing = None
    return twin

  def __hash__(self):
    # only over what cannot change: the sparsity pattern and the memory layout
    # are set after construction, and hashing them would lose a tensor that is
    # already sitting in a set
    return hash((self.nameWithNamespace(), self._shape, self.addressing))

  def setMemoryLayout(self, memoryLayoutClass, alignStride=False, alignmentArch=None):
    self._refuseNewHostLayout()
    self._memoryLayout = memoryLayoutClass.fromSpp(self._groupSpp,
                                                   alignStride=alignStride,
                                                   alignmentArch=alignmentArch)

  def deviceLayout(self):
    """How the device holds this tensor's data.

    The data of a tensor has two homes in a run with a device: the host's,
    which `memoryLayout` describes and which every kernel on the host, the
    views and the initialization code read, and the device's. The two may
    hold it differently -- the device has other needs than the host, and
    what it reads its operands in is the device code generator's to say -- so
    the device's is a layout of its own. Where none was set it is the host's,
    the same object: the device holds the data as the host does, which is what
    it did before a tensor had two layouts.

    Which kernels read it is the generator's question, not the tensor's: only
    those that a generator declaring as much (`ExportGenerator.DEVICE_LAYOUTS`)
    generates for the device. Every other kernel, the ones for the device
    included, reads `memoryLayout`.
    """
    return self._memoryLayout if self._deviceLayout is None else self._deviceLayout

  def setDeviceLayout(self, layout):
    """Lets the device hold this tensor's data in `layout`; None for as the
    host does.

    `layout` has the tensor's shape and holds every entry its pattern does,
    as the host's layout does: it is where the same numbers are, not other
    numbers. Set it once the host layout is final -- a new host layout
    (`setMemoryLayout`, `setGroupSpp`) is refused while one is set, since the
    device layout was made for the old one.
    """
    if layout is not None:
      if not isinstance(layout, MemoryLayout) or isinstance(layout, MemoryLayoutView):
        raise ValueError(f'{self._name}: a device layout is the storage of a whole tensor, '
                         f'not a {type(layout).__name__}.')
      if tuple(layout.shape()) != tuple(self._shape):
        raise ValueError(f'{self._name}: a device layout of shape {tuple(layout.shape())} '
                         f'for a tensor of shape {self._shape}.')
      if not layout.isCompatible(self._groupSpp):
        raise ValueError(f'{self._name}: the device layout does not hold every entry the '
                         f'tensor\'s pattern does.')
    self._deviceLayout = layout

  def layoutFor(self, device):
    """The device layout if `device`, else the host's."""
    return self.deviceLayout() if device else self._memoryLayout

  def _refuseNewHostLayout(self):
    if self._deviceLayout is not None:
      raise ValueError(f'{self._name} has a device layout of its own, made for the host '
                       f'layout it has now; set the host layout first, then the device '
                       f'layout, or clear the device layout (setDeviceLayout(None)) first.')

  def attributes(self):
    """What the caller states about this tensor's data; see TensorAttributes."""
    return self._attrs

  def setAttributes(self, attrs):
    """Replaces what the caller states about this tensor's data.

    Settable after construction, as a memory layout is, because many tensors
    are not constructed by the caller who knows: the matrices of a file and
    the members of a family come out of a parser that takes no attributes.
    Not part of the hash, which only covers what cannot change.
    """
    attributes = TensorAttributes(attrs)
    if attributes.timeInvariant and self.temporary:
      # A temporary is the kernel's own scratch and lives for one call, so
      # there is no time loop for it to be invariant over.
      raise ValueError(f'{self._name} is a temporary; it cannot claim to stay '
                       f'the same over the time loop.')
    if attributes.padded is not None and self.temporary:
      # Where it lies, and what lies behind it, is the generator's to say.
      raise ValueError(f'{self._name} is a temporary; there is no memory of the '
                       f'caller behind it to claim.')
    self._attrs = attributes

  def _setSparsityPattern(self, spp, setOnlyGroupSpp=False):
    if spp.shape != self._shape:
      raise ValueError(self._name, 'The given Matrix\'s shape must match the shape specification.')
    spp = aspp.general(spp) if not isinstance(spp, aspp.ASpp) else spp
    if setOnlyGroupSpp == False:
      self._spp = spp
    self._groupSpp = spp

  def setGroupSpp(self, spp):
    # Before anything changes, so that a refused pattern leaves the tensor as
    # it was.
    self._refuseNewHostLayout()
    self._setSparsityPattern(spp, setOnlyGroupSpp=True)
    # Rebuilt against the architecture the layout already aligns to, so that a
    # regrouped tensor keeps the arrangement its consumers were generated for.
    self.setMemoryLayout(self._memoryLayout.__class__,
                         alignStride=self._memoryLayout.alignedStride(),
                         alignmentArch=self._memoryLayout.alignmentArch())

  def __getitem__(self, indexNames):
    from .ast.node import IndexedTensor
    return IndexedTensor(self, indexNames)

  def chosen(self, position):
    """The member of this family that the number `position` picks while the kernel runs, see
    `ChosenTensor`: `family.chosen(number)['ij']` where the family has the indices `ijk`."""
    return ChosenTensor(self, position)

  def sources(self):
    """The tensors a kernel is handed where it reads this one."""
    return [self]

  def shape(self):
    return self._shape

  def rank(self):
    return len(self._shape)

  def memoryLayout(self):
    return self._memoryLayout

  def spp(self, groupSpp=True):
    return self._groupSpp if groupSpp else self._spp

  def values(self):
    return self._values

  def values_as_ndarray(self, dtype=float64):
    A = None
    if self._values:
      A = zeros(self._shape, dtype=dtype, order=aspp.general.NUMPY_DEFAULT_ORDER)
      for multiIndex, value in self._values.items():
        A[multiIndex] = value
    return A

  def is_compute_constant(self):
    """Tells whether both values and sparsity pattern were provided.

    The condition indicates that all information about the tensor is known at compiler time. It
    implicitly tells us that the same tensor will be used many DG elements which helps us to
    decide when to generate many-to-one or one-to-many code for batched computations

    Returns:
      bool: true if a tensor contains values. Otherwise false
    """
    return True if self._values else False

  def conflictWith(self, other, arch):
    """What keeps this tensor and `other` from sharing a definition and a table of values in the
    generated code, in words; or None.

    Tensors built twice from the same data do share them, and so do occurrences of a tensor that
    are addressed differently (see inMemory).
    """
    if self._shape != other._shape:
      return f'the shapes {self._shape} and {other._shape}'
    if self.getDatatype(arch) != other.getDatatype(arch):
      return f'the data types {self.getDatatype(arch)} and {other.getDatatype(arch)}'
    for mine, others in ((self._spp, other._spp), (self._groupSpp, other._groupSpp)):
      if mine is not others and not np.array_equal(mine.as_ndarray(), others.as_ndarray()):
        return 'different sparsity patterns'
    if not self._sameValues(other):
      return 'different values'
    for device in (False, True):
      mine, others = self.layoutFor(device), other.layoutFor(device)
      if type(mine) is not type(others) or not mine == others:
        return f'the memory layouts {mine} and {others}{" on the device" if device else ""}'
    return None

  def _sameValues(self, other):
    mine, others = self._values or {}, other._values or {}
    if mine is others or mine == others:
      return True
    # (the same number may be spelled in two ways)
    return mine.keys() == others.keys() \
       and all(value == others[entry] or float(value) == float(others[entry])
               for entry, value in mine.items())

  def __eq__(self, other):
    if not isinstance(other, Tensor):
      return NotImplemented
    # The namespace is part of which tensor this is. Two tensors of the same
    # name in different namespaces are emitted as two, laid out apart and
    # referred to apart, so letting them answer to one another here would
    # collapse them into whichever was met first the moment either lands in a
    # set or a dict -- and the kernels of the other would be generated against
    # a stride nobody gave them.
    return self.nameWithNamespace() == other.nameWithNamespace() \
       and self._shape == other._shape \
       and self.addressing == other.addressing

  def __str__(self):
    return '{}: {}'.format(self._name, self._shape)

class ChosenTensor(Tensor):
  """The member of a family that a number picks while the kernel runs.

  The last axis of the tensor `family` counts the members, and `position` is an
  integer tensor without axes. Every element of a batch has a number of its own,
  so the elements of one launch can read different members.

  A statement takes the member for a tensor like any other. It has entries where
  any of the members has one, and it has no values, also where the family has: no
  one knows which until there is a number.

  A kernel is handed the family and the number (`sources`). On the host it finds
  the member before it does anything else. On the device that is up to the
  exporter (`ExportGenerator`, `offset_from`); the generators for the device that
  do without one know a single place for an operand and refuse this one.
  """

  def __init__(self, family, position):
    for source in (family, position):
      if source.temporary:
        raise ValueError(f'{source.name()} is a temporary, and a member is chosen before the '
                         f'kernel has computed anything.')
    if family.rank() == 0:
      raise ValueError(f'{family.name()} has no axis that could count its members.')
    if position.rank() != 0 or position.datatype is None or not position.datatype.isInteger():
      raise ValueError(f'A member of {family.name()} is chosen by an integer without axes, and '
                       f'{position.name()} has the shape {position.shape()} and the data type '
                       f'{position.datatype}.')
    if position.isPassedByValue():
      raise ValueError(f'{position.name()} is passed by value, which makes it the same for every '
                       f'element. A member is chosen by a number that each element has in memory.')

    names = [family.baseName(), *family.group(), position.baseName(), *position.group()]
    super().__init__('_'.join(str(name) for name in names),
                     family.shape()[:-1],
                     spp=np.any(family.spp().as_ndarray(), axis=-1),
                     namespace=family.namespace,
                     datatype=family.datatype)
    self.family = family
    self.position = position

  def _memberOf(self, layout):
    """How a member lies in the family, which is stored member after member."""
    if type(layout) is not DenseMemoryLayout or layout.bboxi(-1).start != 0 \
       or layout.bboxi(-1).stop != layout.shape()[-1]:
      raise NotImplementedError(f'{self.family.name()} is stored as {layout}, which does not have '
                                f'every member in a place that its number says.')
    return layout.withoutLastAxis()

  # The layouts are asked of the family each time, as one may still set them there.
  def memoryLayout(self):
    return self._memberOf(self.family.memoryLayout())

  def deviceLayout(self):
    return self._memberOf(self.family.deviceLayout())

  def layoutFor(self, device):
    return self.deviceLayout() if device else self.memoryLayout()

  def sources(self):
    return [self.family, self.position]

class ScalarExpression:
  """A computation over scalars, evaluated before any kernel call.

  Its leaves are named scalars and numbers, never tensor reads, so it depends on
  nothing the kernel produces and can be hoisted to the top of the kernel.
  """

  def __init__(self, optype, *operands):
    optype.checkArity(len(operands))
    self.optype = optype
    self.operands = operands

  def scalars(self):
    """The named scalars this expression reads."""
    found = set()
    for operand in self.operands:
      if isinstance(operand, ScalarExpression):
        found |= operand.scalars()
      elif isinstance(operand, Tensor):
        found.add(operand)
    return found

  def datatype(self, arch):
    from .ops import promote
    types = []
    for operand in self.operands:
      if isinstance(operand, ScalarExpression):
        types.append(operand.datatype(arch))
      elif isinstance(operand, Tensor):
        types.append(operand.getDatatype(arch))
    return promote(types) if types else arch.datatype

  def ccode(self, arch, name=lambda scalar: scalar.name()):
    """The expression in C++. ``name`` spells the scalars it reads."""
    def spell(operand):
      if isinstance(operand, ScalarExpression):
        return operand.ccode(arch, name)
      if isinstance(operand, Tensor):
        return name(operand)
      return self.datatype(arch).literal(operand)
    return self.optype.callstrAs(self.datatype(arch), *[spell(operand) for operand in self.operands])

  def _key(self):
    return (self.optype, tuple(o._key() if isinstance(o, ScalarExpression) else o
                               for o in self.operands))

  def __eq__(self, other):
    return isinstance(other, ScalarExpression) and self._key() == other._key()

  def __hash__(self):
    return hash(self._key())

  def __repr__(self):
    return f'{self.optype}({", ".join(repr(o) for o in self.operands)})'


class Scalar(Tensor):
  """A rank-0 tensor that is handed over by value.

  Everything else about it is a tensor: it has a shape, a memory layout, a
  sparsity pattern, and it is indexed with the empty index. Only the calling
  convention differs, and that is what AddressingMode.SCALAR says.
  """

  def __init__(self, name, namespace=None, datatype=None, attrs=None):
    super().__init__(name, (), namespace=namespace, datatype=datatype,
                     addressing=AddressingMode.SCALAR, attrs=attrs)

  def __str__(self):
    # a scalar spells itself as its name: it is a value in the generated code,
    # and its shape carries nothing worth printing
    return self.name()

  # Arithmetic between scalars builds a ScalarExpression. Against a tensor node
  # NotImplemented lets Python fall back to the node's reflected operator, which
  # knows how to turn this into a scale factor.
  @staticmethod
  def _combine(optype, left, right):
    from .ast.node import Node
    if isinstance(left, Node) or isinstance(right, Node):
      return NotImplemented
    return derivedScalar(optype, left, right)

  def __mul__(self, other):
    from . import ops
    return self._combine(ops.Mul(), self, other)
  __rmul__ = __mul__

  def __add__(self, other):
    from . import ops
    return self._combine(ops.Add(), self, other)
  __radd__ = __add__

  def __sub__(self, other):
    from . import ops
    negated = self._combine(ops.Mul(), -1.0, other)
    return negated if negated is NotImplemented else self._combine(ops.Add(), self, negated)

  def __rsub__(self, other):
    from . import ops
    return self._combine(ops.Add(), other, -self)

  def __truediv__(self, other):
    from . import ops
    return self._combine(ops.Div(), self, other)

  def __rtruediv__(self, other):
    from . import ops
    return self._combine(ops.Div(), other, self)

  def __neg__(self):
    from . import ops
    return derivedScalar(ops.Mul(), -1.0, self)


class DerivedScalar(Scalar):
  """A scalar computed from other scalars before the kernel runs.

  Temporary, so it is not part of the kernel signature: the caller does not set
  it, the kernel computes it in its prologue.
  """

  # internal name; a user tensor cannot start with an underscore, so these
  # cannot collide with one
  BASE_NAME = r'_s\d+'
  VALID_NAME = r'^_s\d+$'

  _counter = 0

  def __init__(self, expression):
    DerivedScalar._counter += 1
    super().__init__(f'_s{DerivedScalar._counter}')
    self.temporary = True
    self.expression = expression

  def getDatatype(self, arch):
    return self.expression.datatype(arch) if self.datatype is None else self.datatype

  def dependencies(self):
    return self.expression.scalars()


def derivedScalar(optype, *operands):
  """Combine scalars into one derived scalar.

  A derived operand contributes its expression rather than itself, so every
  derived scalar reads only named scalars and numbers -- there is never a chain
  of them to order in the prologue.
  """
  flattened = [o.expression if isinstance(o, DerivedScalar) else o for o in operands]
  expression = ScalarExpression(optype, *flattened)
  # the same expression yields the same scalar, so it is computed once
  return _derivedCache.setdefault(expression, DerivedScalar(expression))

_derivedCache = dict()

class Collection(object):
  def update(self, collection):
    self.__dict__.update(collection.__dict__)

  def __getitem__(self, key):
    return self.__dict__[key]

  def __setitem__(self, key, value):
    self.__dict__[key] = value

  def __contains__(self, key):
    return key in self.__dict__

  @classmethod
  def group(cls, name):
    group = Tensor.getGroup(name)
    return group if len(group) != 1 else group[0]

  def byName(self, name):
    baseName = Tensor.getBaseName(name)
    group = self.group(name)
    return self[baseName][group] if group is not tuple() else self[baseName]

  def containsName(self, name):
    if not Tensor.isValidName(name):
      raise ValueError('Invalid name: {}'.format(name))

    baseName = Tensor.getBaseName(name)
    group = self.group(name)
    return baseName in self and (group is tuple() or group in self[baseName])
