"""What statements touch, and whether the order of two of them matters."""

import functools

from .address import entry
from .affine import Affine
from .ops import Call, Fold, If, Load, Loop, Memset, Pointer, Store


class Touched:
  """By buffer, the places that statements read and the places they write.

  A place is an offset into the buffer, said in the loops around the access:
  a constant, the strides along the loops that two statements share, those of
  all other loops within the statement, with their first and their last
  iteration, and what comes from outside of it.

  The shared loops are told by their position. Two nests over the same space
  need not call their indices alike: what a copy calls `a` an element-wise
  operation calls by the index the kernel was written with.

  And it is the offset that names a place, not the coordinate: two operands may
  be views into one buffer that start at different places, and then one
  coordinate is two entries.
  """

  def __init__(self):
    self.reads, self.writes = {}, {}

  @classmethod
  def of(cls, op, shared=()):
    """What the operation touches, or None where it does not say.

    `shared`: the indices of the loops, which are inside of the operation, that
    it shares with others.
    """
    touched = cls()
    return touched if touched._collect(op, {index: None for index in shared}) else None

  def add(self, other):
    for mine, theirs in ((self.reads, other.reads), (self.writes, other.writes)):
      for name, places in theirs.items():
        mine.setdefault(name, set()).update(places)
    return self

  def shares(self, other):
    """Whether both have to do with one buffer."""
    return not (self.reads.keys() | self.writes.keys()).isdisjoint(
      other.reads.keys() | other.writes.keys())

  def clashesWith(self, other, lengths=()):
    """Whether one of the two writes an entry that the other touches, so that
    their order matters.

    `lengths`: how many iterations the loops have that both share. What they
    do to an entry in one and the same iteration stays in the order it has, so
    then only two iterations that differ count.
    """
    return any(_meet(one, two, lengths)
               for mine, theirs in ((self.writes, other.reads), (self.writes, other.writes),
                                    (self.reads, other.writes))
               for name in mine.keys() & theirs.keys()
               for one in mine[name] for two in theirs[name])

  def _collect(self, op, loops):
    """`loops`: per index of a loop around the operation the range of it, or
    None where the loop is shared."""
    if isinstance(op, (Call, If)) or (isinstance(op, Pointer) and loops):
      return False
    if isinstance(op, Memset):
      self._note(self.writes, op, op.offset, loops, [(1, 0, op.count - 1)])
    if isinstance(op, (Load, Store)):
      offset = entry(op.buffer, op.coords)
      if offset is None:
        # a lookup rather than an expression: it cannot be compared with others
        return False
      inner = [(offset.coefficient(index), domain.start, domain.stop - 1)
               for index, domain in loops.items() if domain is not None]
      if isinstance(op, Load) or op.accumulate is not None:
        self._note(self.reads, op, offset, loops, inner)
      if isinstance(op, Store):
        self._note(self.writes, op, offset, loops, inner)
    if isinstance(op, Loop):
      if op.isUnrollable():
        return False
      loops = {**loops, op.index[0]: loops.get(op.index[0], op.domain)}
    if isinstance(op, Fold):
      loops = {**loops, op.index: op.domain}
    return all(self._collect(inner, loops) for region in op.regions() for inner in region)

  @staticmethod
  def _note(places, op, offset, loops, inner):
    offset = Affine.of(offset)
    shared = tuple(offset.coefficient(index)
                   for index, domain in loops.items() if domain is None)
    outer = tuple(sorted((index.name, offset.coefficient(index))
                         for index in offset.indices() if index not in loops))
    places.setdefault(op.buffer.name, set()).add(
      (offset.constant(), shared, tuple(sorted(term for term in inner if term[0] != 0)), outer))


@functools.lru_cache(maxsize=1 << 16)
def _meet(one, other, lengths):
  """Whether two places can be one entry, in two different iterations of the
  loops with these `lengths` where there are any."""
  (constant, shared, inner, outer), (constant2, shared2, inner2, outer2) = one, other
  if shared != shared2 or outer != outer2:
    # said in different terms, so as far as this can tell they do
    return True
  # The distance between the two has to come from the iterations: those of the
  # loops within each statement, whichever they are, and the steps from the one
  # iteration of the shared loops to the other.
  terms = [(stride, first, last, False) for stride, first, last in inner]
  terms += [(-stride, first, last, False) for stride, first, last in inner2]
  terms += [(stride, 1 - length, length - 1, True) for stride, length in zip(shared, lengths)]
  return _reaches(terms, constant2 - constant, moved=not lengths)


def _reaches(terms, distance, moved):
  """Whether multiples of the strides add up to the distance.

  `terms`: per stride, the first and the last multiple of it to take, and
  whether it moves: at least one of those that do has to have a multiple other
  than zero, unless something has `moved` already.
  """
  terms = [(stride, first, last, moves) if stride >= 0 else (-stride, -last, -first, moves)
           for stride, first, last, moves in terms]
  terms.sort(key=lambda term: term[0], reverse=True)
  # the smallest and the largest sum of the terms from each position on
  bounds = [(0, 0)]
  for stride, first, last, _ in reversed(terms):
    bounds.append((bounds[-1][0] + stride * first, bounds[-1][1] + stride * last))
  bounds.reverse()

  def search(position, rest, moved):
    if position == len(terms):
      return rest == 0 and moved
    stride, first, last, moves = terms[position]
    if stride == 0:
      return search(position + 1, rest, moved or (moves and last > first))
    lowest, highest = bounds[position + 1]
    # the multiples after which the others can still make up for the rest
    multiples = range(max(first, -((highest - rest) // stride)),
                      min(last, (rest - lowest) // stride) + 1)
    return any(search(position + 1, rest - stride * multiple, moved or (moves and multiple != 0))
               for multiple in multiples)

  return search(0, distance, moved)
