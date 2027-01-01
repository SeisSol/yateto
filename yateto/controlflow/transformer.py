from .graph import *


def _blocks(cfg):
  """The runs of statements that run together.

  Two statements under different guards never run in the same case, so
  nothing one of them writes is something the other may be rewritten to read.
  Standing next to each other is not what makes two statements a pair; running
  at all in the same case is.
  """
  block = []
  for statement in cfg:
    if block and block[-1].getGuard() != statement.getGuard():
      yield block
      block = []
    block.append(statement)
  if block:
    yield block


def liveAtTheEnd(cfg):
  """What is needed once the kernel is done.

  What a kernel writes into a tensor it was given is its result. A tensor the
  kernel has read for the last time is free to be overwritten only if it is
  not one of those: SubstituteForward computes in it instead of in a copy.
  """
  results = {action.result.viewed() for action in cfg}
  return LiveSet({var: Guard.always() for var in results if var.isGlobal()})


class Liveness(object):
  """Which variables hold a value that is still needed, statement by statement.

  `live[i]` is what is live before the statement at `i`, and the entry behind
  the last statement is what is live once all of them have run: the results of
  the kernel, and what the statements after these ones read.
  """

  def __init__(self, cfg, after):
    self._cfg = cfg
    self.live = [None] * len(cfg) + [after]
    for i in reversed(range(len(cfg))):
      self.live[i] = self._before(cfg[i], self.live[i+1])

  def update(self, first, last):
    """The analysis after the statements from `first` to `last` have been
    replaced.

    Nothing changes behind them, and before them only up to the first
    statement that sees the same as it did. A long kernel has thousands of
    statements, and about as many substitutions that reach over a few of them
    each.
    """
    for i in reversed(range(last+1)):
      live = self._before(self._cfg[i], self.live[i+1])
      if i < first and live == self.live[i]:
        break
      self.live[i] = live

  def dropped(self, position):
    """The analysis after the statement at `position` has been taken away."""
    del self.live[position]
    self.update(position, position - 1)

  @staticmethod
  def _before(action, live):
    """What is live before a statement, given what is live after it."""
    guard = action.getGuard()
    live = live - {action.result: guard}
    live = live | {var: guard for var in action.variables()}
    # the guard has to be read to decide the branch, so its variables are
    # live regardless of the outcome
    return live | {var: Guard.always() for var in action.guardVariables()}


def liveness(cfg):
  """Per position, which variables are live before the statement standing there.

  One entry more than there are statements: the last says what is live once
  the kernel is done.
  """
  return Liveness(cfg, liveAtTheEnd(cfg)).live


class GraphPass(object):
  """A rewrite of the graph, and how much of it there was.

  Worth counting, because a pass that never rewrites anything is one the
  others have taken over -- and moving such a pass anywhere is moving
  nothing.
  """

  def __init__(self):
    self.rewrites = 0

  def visit(self, region):
    """Rewrite each run of statements that runs together, and nothing across.

    The last run first: what a run may do with a variable depends on who reads
    it afterwards, which is settled once the runs behind it are.
    """
    after = liveAtTheEnd(region.ops)
    rewritten = []
    for block in reversed(list(_blocks(region.ops))):
      block, after = self.rewriteBefore(block, after)
      rewritten = block + rewritten
    region.ops[:] = rewritten
    return region

  def rewriteBefore(self, block, after):
    """The run, rewritten, and what is live before it, given what is live
    behind it. A pass that asks for neither hands the latter through."""
    return self.rewrite(block), after


class LivenessPass(GraphPass):
  """A rewrite that asks who still needs a value."""

  def rewriteBefore(self, block, after):
    analysis = Liveness(block, after)
    return self.rewrite(block, analysis), analysis.live[0]


class MergeScalarMultiplications(LivenessPass):
  def rewrite(self, cfg, analysis):
    i = 1
    while i < len(cfg):
      ua = cfg[i]
      if ua.isCopy() and not ua.isCompound() and ua.scalar is not None:
        va = cfg[i-1]
        if not va.isCopy() and not va.isCompound() and ua.copied() == va.result \
           and ua.result.datatype == va.result.datatype \
           and va.hasTrivialScalar() and va.resultCompatible(ua.result) \
           and (va.result, ua.getGuard()) not in analysis.live[i+1]:
          va.scalar = ua.scalar
          va.result = ua.result
          # no guard to inherit: the two stand in one run, so they run in one
          # case, and that is the case the merged statement runs in
          self.rewrites += 1
          del cfg[i]
          analysis.dropped(i)
          analysis.update(i-1, i-1)
          i -= 1
      i += 1
    return cfg


def maySubstitute(statement, when, by, result=True, term=True):
  """Whether `when` may be read from `by` in this statement.

  Rewriting a statement is the business of whoever rewrites it, and so is
  asking whether it may be: what comes out has to be a statement that stands
  up, and that is what is asked, of what would come out.

  Between two datatypes a copy is a conversion, and that is not one to leave
  out: whoever reads the copy counts on the values it holds.
  """
  if when.datatype != by.datatype:
    return False
  operands = [operand.substituted(when, by) for operand in statement.operands]
  layouts = [operand.memoryLayout for operand in operands]
  readable = all(layouts[i].isCompatible(operand.eqspp)
                 for i, operand in enumerate(statement.operands)) \
             and statement.mayReadOperands(layouts)
  writable = statement.result.maySubstitute(when, by)

  rsubs = statement.result.moved(when, by) if result else statement.result

  # asked of the statement as it stands: what decides whether its value fits a
  # destination -- the indices it is stated over and the entries it has values
  # at -- is not what a substitution changes
  return (not term or readable) and (not result or writable) \
     and statement.resultCompatible(rsubs)


def substituted(statement, when, by, result=True, term=True):
  """The statement with `when` read from `by`.

  The guard is untouched. Redirecting a write target used to conjoin the guard
  of whoever the target belongs to, and a pass reaches only within one run of
  statements that run together, so the two are the same guard and conjoining
  them is conjoining one with itself.
  """
  rsubs = statement.result.moved(when, by) if result else statement.result
  operands = [operand.substituted(when, by) for operand in statement.operands] \
             if term else statement.operands
  return ProgramAction(statement.kind, rsubs, operands, statement.indices,
                       statement.eqspp, statement.add, statement.scalar,
                       statement.condition,
                       **{name: getattr(statement, name)
                          for name in ProgramAction._FACTS})


def _dropEmptied(cfg, positions, analysis):
  """Drop the statements a substitution has just left saying nothing.

  Substituting a variable by the one it was copied from turns the copy into
  ``x = x``, and that is not a statement -- it is what is left where one was.
  So does it turn the statement that copies the sum of an update in place back
  to where it came from. Dropped by whoever made it, so that no other pass
  ever reasons about a graph holding one: something that writes and reads the
  same name in one step is a shape none of them is written for.

  One stays where it is all there is to say about a tensor of the caller,
  who hands it over all the same.

  Returns the positions that held one, the last first.
  """
  dropped = []
  for position in sorted(positions, reverse=True):
    action = cfg[position]
    if not action.isCompound() and action.isCopy() \
       and action.result == action.copied() and action.hasTrivialScalar() \
       and (action.result.isLocal()
            or any(_mentions(other, action.result) for other in cfg if other is not action)):
      del cfg[position]
      analysis.dropped(position)
      dropped.append(position)
  return dropped


def _mentions(action, variable):
  """Whether a statement reads or writes a variable."""
  return action.result.viewed() == variable.viewed() or variable.viewed() in action.variables()


def _writesBefore(cfg, variable, first, last):
  """Whether a variable gets another value from the statement at `first` on,
  up to the one at `last`, which may be the copy back into it."""
  return any(cfg[j].result.viewed() == variable.viewed() for j in range(first, last)) \
    or (last >= first and cfg[last].result.viewed() == variable.viewed() and not cfg[last].isCopy())


class SubstituteForward(LivenessPass):
  def rewrite(self, cfg, analysis):
    i = 0
    while i < len(cfg):
      n = len(cfg)
      ua = cfg[i]

      if not ua.isCompound() \
          and ua.isCopy() \
          and ua.copied().writable \
          and ua.result.isLocal() \
          and (ua.copied(), ua.getGuard()) not in analysis.live[i+1] \
          and (ua.result, ua.getGuard()) not in analysis.live[-1] \
          and (ua.hasTrivialScalar() or ua.copied().isLocal()):

        # (nothing outside of this run of statements reads the copy)
        when = ua.result
        by = ua.copied()
        touched = [j for j in range(i, n) if _mentions(cfg[j], when)]
        if not _writesBefore(cfg, by, i+1, touched[-1]) \
           and all(maySubstitute(cfg[j], when, by) for j in touched):
          for j in touched:
            # a read substitution; the downstream guards stay as they are
            cfg[j] = substituted(cfg[j], when, by)
          self.rewrites += 1
          analysis.update(i, touched[-1])
          if i in _dropEmptied(cfg, touched, analysis):
            # what stands here now is the next statement, not the one after it
            continue
      i += 1

    return cfg

class SubstituteBackward(LivenessPass):
  def rewrite(self, cfg, analysis):
    for i in reversed(range(len(cfg))):
      if i >= len(cfg):
        continue
      va = cfg[i]
      if not va.isCompound() and va.isCopy() and va.copied().isLocal() \
         and (va.copied(), va.getGuard()) not in analysis.live[i+1]:
        by = va.result
        found = -1
        for j in range(i):
          if (by, va.getGuard()) not in analysis.live[j] and not cfg[j].isCompound() \
             and cfg[j].result == va.copied():
            found = j
            break
        if found >= 0:
          when = cfg[found].result
          maySubs = maySubstitute(cfg[found], when, by, term=False) \
                    and not any(_mentions(cfg[j], by) for j in range(found+1,i)) \
                    and all([maySubstitute(cfg[j], when, by) for j in range(found+1,i+1)])
          if maySubs:
            # only the producing action changes its write target and hence
            # inherits va's guard; the remaining ones merely read `by`
            cfg[found] = substituted(cfg[found], when, by, term=False)
            touched = [j for j in range(found+1,i+1) if _mentions(cfg[j], when)]
            for j in touched:
              cfg[j] = substituted(cfg[j], when, by)
            self.rewrites += 1
            analysis.update(found, i)
            _dropEmptied(cfg, touched, analysis)
    return cfg

class MergeActions(LivenessPass):
  def rewrite(self, cfg, analysis):
    n = len(cfg)
    i = 0
    while i < n:
      ua = cfg[i]
      if not ua.isCompound():
        found = -1
        V = ua.allVariables()
        for j in range(i+1,n):
          va = cfg[j]
          if va.isCopy() \
              and ua.result == va.copied() \
              and va.result not in V \
              and (ua.hasTrivialScalar() or va.hasTrivialScalar()) \
              and ua.result.isLocal() \
              and (ua.result, va.getGuard()) not in analysis.live[j+1]:
            found = j
            break
          elif ua.result in va.allVariables() or ua.result == va.result:
            break
          else:
            V = V | va.allVariables() | {va.result}
        if found >= 0:
          va = cfg[found]
          if maySubstitute(ua, ua.result, va.result, term=False):
            # this action's write target becomes va's, so it inherits va's guard
            cfg[i] = substituted(ua, ua.result, va.result, term=False)
            cfg[i].add = va.add
            if not va.hasTrivialScalar():
              cfg[i].scalar = va.scalar
            self.rewrites += 1
            del cfg[found]
            analysis.dropped(found)
            analysis.update(i, i)
            n -= 1
      i += 1
    return cfg
