import collections

from ..guard import Bit, Guard


class ConditionalCount(object):
  """How much a kernel does, by the conditions its statements are under.

  A kernel does all of its statements only where every condition holds, and
  its caller may know how often one does. So each part of the count is filed
  under the guards of the statements it is for, and counts where one of them
  holds: arithmetic belongs to one statement, but an operand that several
  statements use is moved for whichever of them runs.
  """

  def __init__(self):
    self._parts = collections.OrderedDict()

  def add(self, guards, count):
    guards = [Guard.coerce(guard) for guard in guards]
    # one that implies another one is covered by it
    weakest = frozenset(guard for guard in guards if not guard.isNever()
                        and not any(guard != other and guard.implies(other) for other in guards))
    if weakest and count != 0:
      self._parts[weakest] = self._parts.get(weakest, 0) + int(count)

  def addLike(self, total, other):
    """`total`, of which nobody says what is for which statement, shared out
    in the proportions of `other`. What rounding leaves over counts always."""
    shares = [(guards, total * count // other.total()) for guards, count in other._parts.items()]
    for guards, share in shares:
      self.add(guards, share)
    self.add([Guard.always()], total - sum(share for _, share in shares))

  def total(self):
    return sum(self._parts.values())

  def _alternatives(self):
    """The parts, each with its guards as lists of literals in a stable order."""
    for guards, count in self._parts.items():
      yield [guard.literals() for guard in sorted(guards, key=repr)], count

  def conditions(self):
    """The conditions that matter, each a tensor's variable, or a bit of it, and
    the version of its value."""
    return [(var, version) for alternatives, _ in self._alternatives()
            for literals in alternatives for var, version, _ in literals]

  @staticmethod
  def _joined(terms, operator):
    joined = ' {} '.format(operator).join(terms)
    return joined if len(terms) == 1 else '({})'.format(joined)

  def ccode(self, names):
    """The count as an expression over `names`, which says how to write a
    condition. One that it does not name is taken to hold."""
    always = 0
    terms = []
    for alternatives, count in self._alternatives():
      conjunctions = [[('' if polarity else '!') + names[var, version]
                       for var, version, polarity in literals if (var, version) in names]
                      for literals in alternatives]
      if not all(conjunctions):
        always += count
        continue
      condition = self._joined([self._joined(c, '&&') for c in conjunctions], '||')
      terms.append('({} ? {} : 0)'.format(condition, count))
    return ' + '.join([str(always)] + terms)


def conditionNames(counts):
  """What the caller of a kernel calls the conditions that its `counts` are by.

  The name of the tensor that holds the condition, and `<name>_bit<number>` for
  a bit of one. The kernel may write such a tensor again between two statements
  that it guards, and the value it has then is another condition, `<name>_2`. A
  condition that is an expression has no name that the caller could know, and
  none here.
  """
  versions = collections.OrderedDict()
  for count in counts:
    for var, version in count.conditions():
      if Bit.variableOf(var).tensor is not None:
        versions.setdefault(var, set()).add(version)
  names = collections.OrderedDict()
  for var, known in versions.items():
    tensor = Bit.variableOf(var).tensor
    name = '_'.join([tensor.baseName()] + [str(index) for index in tensor.group()]
                    + (['bit{}'.format(var.position)] if isinstance(var, Bit) else []))
    for position, version in enumerate(sorted(known)):
      names[var, version] = name if position == 0 else '{}_{}'.format(name, position + 1)
  return names
