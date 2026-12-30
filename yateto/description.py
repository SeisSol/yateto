"""A tensor operand, as a statement states it.

Two things meet in one object and it is worth keeping them apart. What the
statement says about the operand -- the index tuple it is read over, which
entries it has values at, the type of those entries -- and where it is read
from: a name, a layout, the tensor of the caller's that stands behind it, and
whether the kernel writes it. `readFrom` is that split, said once.
"""

from . import aspp
from .ast.indices import BoundingBox, Range
from .memory import MemoryLayoutView


def hasStorage(term):
  """Whether an operand is read through its memory layout.

  An operand that states no mode gets one of the memory modes deduced for
  it, and all of them are storage, so the question is answerable without
  deducing which one.
  """
  return term.addressing is None or term.addressing.hasStorage()


def isImmediate(term):
  """Whether the generated code has to spell this operand's data out."""
  return term.addressing is not None and not term.addressing.isPassedAsArgument()


def immediateValue(term, entry):
  """The number an immediate operand holds at `entry`.

  The entry is in the operand's own index space, which is the tensor's own
  only where the operand is not a slice; a view knows the shift it imposes
  and is asked for it. An entry the values do not mention is one the
  sparsity pattern excludes, and answers zero.
  """
  layout = term.memoryLayout
  while isinstance(layout, MemoryLayoutView):
    entry = layout.relidx(entry)
    layout = layout.base
  return term.values.get(tuple(entry), 0)


def immediateByAddress(term):
  """An immediate operand's numbers, indexed by the address its layout gives.

  What a generator that forms addresses can look an immediate operand up by:
  it computes the address it would have read and takes the number found
  there. A slice shares the addresses of the tensor it is cut from, and the
  values are keyed by that tensor's entries, so the tensor's own layout packs
  them.
  """
  layout = term.memoryLayout
  while isinstance(layout, MemoryLayoutView):
    layout = layout.base
  return layout.pack(term.values)


class TensorDescription(object):
  def __init__(self, name, memoryLayout, eqspp, is_compute_constant=False, is_temporary=False, values=None, datatype=None, addressing=None, tensor=None, writable=False, immediate=None):
    """

    Args:
      name (str): tensor's symbol name
      memoryLayout:
      eqspp:
      is_compute_constant (bool): if true then sparsity patterns and numerical values of tensor
          elements are known at compile time
      is_temporary (bool): if true then the description is for a temporary tensor which
          usually results from a result of an intermediate computation
      values (Union[np.ndarray, None]): the values of the compute_constant tensor, if they are known at compile time
      datatype (Datatype): the datatype of the tensor elements
      addressing (AddressingMode): the addressing mode for the tensor
      tensor (Union[Tensor, None]): the tensor this names, where it names one.
          A statement is described in the kernel's own terms; which tensor of
          the caller's stands behind a name is what the kernel's interface is
          built from, and only the outermost operands have one.
      writable (bool): whether the kernel writes what this names, anywhere
      immediate (Union[list, None]): for an operand whose numbers are written
          into the code, the numbers by the address the layout gives them
    """
    self.name = name
    self.memoryLayout = memoryLayout
    self.eqspp = eqspp
    self.is_compute_constant = is_compute_constant
    self.is_temporary = is_temporary
    self.values = values
    self.datatype = datatype
    self.addressing = addressing
    self.tensor = tensor
    self.immediate = immediate
    #: The family and the number, where it names a member of a family that is
    #: chosen while the kernel runs (`ChosenTensor`).
    self._chosenFrom = None
    #: What it names a slice of, where it names one. Set before the flag
    #: below, because whether the kernel writes a slice is asked of what it
    #: slices.
    self._views = None
    self.writable = writable

  @property
  def writable(self):
    # Asked of the storage: whether the kernel writes a slice of something is
    # whether it writes that something.
    return self.viewed()._writable

  @writable.setter
  def writable(self, value):
    self.viewed()._writable = value

  def viewed(self):
    """What it names a slice of, which for most operands is itself."""
    return self._views if self._views is not None else self

  def isView(self):
    return self._views is not None

  @property
  def chosenFrom(self):
    """The descriptions of the family and of the number that picks one of its
    members, where this is such a member; else None."""
    return self.viewed()._chosenFrom

  @chosenFrom.setter
  def chosenFrom(self, sources):
    self.viewed()._chosenFrom = sources

  def sources(self):
    """What the kernel is handed where it reads this: the operand itself, but
    for a chosen member the family and the number."""
    return [self] if self.chosenFrom is None else list(self.chosenFrom)

  def box(self):
    """The entries of what it slices that are in the slice."""
    return BoundingBox([Range(start, end) for start, end in zip(*self.memoryLayout.relranges())])

  def isWhole(self):
    """Whether there is nothing of what it slices around the slice."""
    return not self.isView() or all(
      start == 0 and end == extent for start, end, extent
      in zip(*self.memoryLayout.relranges(), self.viewed().memoryLayout.shape()))

  @property
  def attrs(self):
    """What the caller states about the tensor's data, or None.

    An intermediate result has no tensor to state anything. A result has one
    where it is written into a tensor that has a name -- and every occurrence
    of one name is described alike, the one that writes it included.
    """
    return None if self.tensor is None else self.tensor.attributes()

  def setWritable(self, name):
    if self.name == name:
      self.writable = True

  def isPassedByValue(self):
    """Whether this operand is handed over by value rather than by pointer."""
    return self.tensor is not None and self.tensor.isPassedByValue()

  def variables(self):
    """The storage this reaches, which for a slice is what it slices."""
    return {self.viewed()}

  def resultCompatible(self, result):
    """Whether what this holds fits in a destination laid out like that."""
    return result.memoryLayout.isCompatible(self.eqspp)

  def __hash__(self):
    return hash(self.name)

  def __eq__(self, other):
    # Two operands of the same name name the same storage. Whether the tensors
    # behind that name agree is a property of the kernel signature and is
    # reported there, with the context needed for a useful message.
    if not isinstance(other, TensorDescription):
      return NotImplemented
    if self.name != other.viewed().name:
      return False
    # A slice is the same as something else only where that something names
    # the same slice.
    return not self.isView() or self.memoryLayout == other.memoryLayout

  def isGlobal(self):
    """Whether the caller hands this over, which is what puts it in the interface."""
    return self.tensor is not None and not self.tensor.temporary

  def isLocal(self):
    """Whether the kernel is the only one who ever sees it."""
    return not self.isGlobal() and (self.tensor is None or not self.tensor.temporary)

  def __str__(self):
    return self.name

  def __repr__(self):
    return self.name

class IndexedTensorDescription(TensorDescription):
  def __init__(self, name, indices, memoryLayout, eqspp, is_compute_constant=False, is_temporary=False, values=None, datatype=None, addressing=None, tensor=None, writable=False):
    super().__init__(name, memoryLayout, eqspp, is_compute_constant, is_temporary, values, datatype, addressing, tensor, writable)
    self.indices = indices

  @classmethod
  def view(cls, operand, indices, memoryLayout, eqspp):
    """A slice of what `operand` names: the same storage, another layout.

    It stands for the same tensor and answers for the same name -- a slice of
    C is written into C -- but for fewer of its entries, which is what tells
    two slices of one operand apart. The indices are those of the slice: one
    of them runs over fewer entries than it does in the tensor.
    """
    base = operand.viewed()
    sliced = cls(base.name, indices, memoryLayout, eqspp,
                 base.is_compute_constant, base.is_temporary, base.values,
                 base.datatype, base.addressing, base.tensor, base.writable)
    sliced._views = base
    return sliced

  def inMemory(self):
    """The same operand, read through an address rather than written into the
    code: for a statement whose generator cannot take its numbers."""
    tensor = self.tensor.inMemory()
    twin = IndexedTensorDescription(
      self.name, self.indices, self.memoryLayout, self.eqspp,
      self.is_compute_constant, self.is_temporary, self.values, self.datatype,
      tensor.addressing, tensor, self.writable)
    twin._chosenFrom = self._chosenFrom
    twin._views = self._views.inMemory() if self.isView() else None
    return twin

  def maySubstitute(self, when, by):
    """Whether it may be read from `by` instead, and still be read at all."""
    return self.substituted(when, by).memoryLayout.isCompatible(self.eqspp)

  def substituted(self, when, by):
    """Read from `by` where this is the operand being replaced.

    What the statement says about the operand stays with the statement: it
    still reads the entries it read, over the indices it read them with. Only
    where it reads them from changes.
    """
    return self.readFrom(by) if self == when else self

  def moved(self, when, by):
    """Written to `by` where this is the operand being replaced.

    The value keeps its pattern, as an operand does that is read from
    somewhere else, and covers the one of its new place, too. That place is
    read as far as its own pattern reaches, so a statement that assigns to it
    owes zeros where the value has no entries. The host writes them wherever
    there is storage; an exporter that assigns to a window knows the window by
    this pattern alone.
    """
    if self != when:
      return self
    moved = self.readFrom(by)
    if by.eqspp is not None:
      both = aspp.add(moved.eqspp, by.eqspp)
      if not aspp.array_equal(both, moved.eqspp):
        moved.eqspp = both
    return moved

  def holding(self, eqspp):
    """The same operand, with values at these entries."""
    if eqspp is self.eqspp:
      return self
    held = self.readFrom(self)
    held.eqspp = eqspp
    return held

  @classmethod
  def statement(cls, indices, eqspp, datatype):
    """What a statement says about an operand, before it is read anywhere."""
    return cls(None, indices, None, eqspp, datatype=datatype)

  def readFrom(self, source):
    """The same operand, read from `source`'s storage instead of its own.

    What the statement says about the operand stays: the index tuple it is
    read over, the entries it has values at, and the type of those entries
    are the statement's and not the storage's. Everything about where it is
    read comes from the storage -- the name, the layout, which of the
    caller's tensors stands behind it, whether the kernel writes it, and
    whether its values are known before the kernel runs.

    Which is the same split the description is built by, said once instead of
    once per way of building one.
    """
    read = IndexedTensorDescription(
      source.name, self.indices, source.memoryLayout, self.eqspp,
      source.is_compute_constant, source.is_temporary, source.values,
      self.datatype, source.addressing, source.tensor, source.writable)
    read._chosenFrom = source._chosenFrom
    # a slice stays one: which entries it covers, and of what, is asked of it
    read._views = source._views
    return read

  @classmethod
  def fromVar(cls, var, indices):
    """The operand, over the indices it is read with and nothing else said."""
    return cls.statement(indices, var.eqspp, var.datatype).readFrom(var)
