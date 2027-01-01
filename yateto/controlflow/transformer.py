from .graph import *
from collections import deque
from ..ast.node import LoopOverGEMM
from .fused_gemm_automata import Context as FusedGemmsContext, readsAfter


class MergeScalarMultiplications(object):
  def visit(self, cfg):
    n = len(cfg)-1
    i = 1
    while i < n:
      ua = cfg[i].action
      if ua.isRHSVariable() and not ua.isCompound() and ua.scalar is not None:
        va = cfg[i-1].action
        if va.isRHSExpression() and not va.isCompound() and ua.term == va.result \
           and ua.result.datatype == va.result.datatype \
           and va.hasTrivialScalar() and va.term.resultCompatible(ua.result):
          va.scalar = ua.scalar
          va.result = ua.result
          # the merged action now performs ua's store, so it inherits ua's guard
          va.condition = va.getGuard() & ua.getGuard()
          del cfg[i]
          i -= 1
          n -= 1
      i += 1
    return cfg

class LivenessAnalysis(object):
  """Which variables hold a value at a program point that is still needed.

  What a kernel writes into a tensor it was given is its result, so that is
  live past the last action. A tensor the kernel has read for the last time is
  free to be overwritten only if it is not one of those: SubstituteForward
  computes in it instead of in a copy.
  """
  def visit(self, cfg):
    results = [pp.action.result.viewed() for pp in cfg[:-1]]
    cfg[-1].live = LiveSet({var: Guard.always() for var in results if var.isGlobal()})
    for i in reversed(range(len(cfg)-1)):
      cfg[i].live = self._before(cfg[i].action, cfg[i+1].live)
    return cfg

  def update(self, cfg, first, last):
    """The analysis after the actions from `first` to `last` have been replaced.

    Nothing changes behind them, and before them only up to the first action
    that sees the same as it did. A long kernel has thousands of actions, and
    about as many substitutions that reach over a few of them each.

    This holds as long as the results of the kernel stay the same. The new
    actions may add one, which is looked after here. They must not take one
    away: a substitution replaces temporaries only.
    """
    written = [cfg[i].action.result.viewed() for i in range(first, last+1)]
    if any(var.isGlobal() and var not in cfg[-1].live for var in written):
      return self.visit(cfg)
    for i in reversed(range(last+1)):
      live = self._before(cfg[i].action, cfg[i+1].live)
      if i < first and live == cfg[i].live:
        break
      cfg[i].live = live
    return cfg

  @staticmethod
  def _before(action, live):
    """What is live before an action, given what is live after it."""
    guard = action.getGuard()
    live = live - {action.result: guard}
    live = live | {var: guard for var in action.variables()}
    # the guard has to be read to decide the branch, so its variables are
    # live regardless of the outcome
    return live | {var: Guard.always() for var in action.guardVariables()}

def _guardsCompatible(cfg, rng, definition):
  """Every touched action must run at least as restrictively as `definition`.

  Otherwise the substituted variable may be read where it was never written.
  """
  return all(cfg[j].action.getGuard().implies(definition) for j in rng)

def _mentions(action, variable):
  """Whether an action reads or writes a variable."""
  return action.result.viewed() == variable.viewed() or variable.viewed() in action.variables()

class SubstituteForward(object):
  def visit(self, cfg):
    n = len(cfg)-1
    for i in range(n):
      ua = cfg[i].action
      v = cfg[i+1]

      if not ua.isCompound() \
          and ua.isRHSVariable() \
          and ua.term.writable \
          and ua.result.isLocal() \
          and (ua.term, ua.getGuard()) not in v.live \
          and (ua.hasTrivialScalar() or ua.term.isLocal()):

        when = ua.result
        by = ua.term
        touched = [j for j in range(i, n) if _mentions(cfg[j].action, when)]
        maySubs = all(cfg[j].action.maySubstitute(when, by) for j in touched) \
                  and _guardsCompatible(cfg, range(i, n), ua.getGuard())
        if maySubs:
          for j in range(i, n):
            # a read substitution; the downstream guards stay as they are
            cfg[j].action = cfg[j].action.substituted(when, by)
          cfg = LivenessAnalysis().update(cfg, i, touched[-1])

    return cfg

class SubstituteBackward(object):
  def visit(self, cfg):
    n = len(cfg)-1
    for i in reversed(range(n)):
      va = cfg[i].action
      if not va.isCompound() and va.isRHSVariable() and va.term.isLocal():
        by = va.result
        found = -1
        for j in range(i):
          u = cfg[j]
          if (by, va.getGuard()) not in u.live and not u.action.isCompound() and u.action.result == va.term:
            found = j
            break
        if found >= 0:
          when = cfg[found].action.result
          maySubs = cfg[found].action.maySubstitute(when, by, term=False) \
                    and all([cfg[j].action.maySubstitute(when, by) for j in range(found+1,i+1)]) \
                    and _guardsCompatible(cfg, range(found, i+1), va.getGuard())
          if maySubs:
            # only the producing action changes its write target and hence
            # inherits va's guard; the remaining ones merely read `by`
            cfg[found].action = cfg[found].action.substituted(when, by, va.getGuard(), term=False)
            for j in range(found+1,i+1):
              cfg[j].action = cfg[j].action.substituted(when, by)
            cfg = LivenessAnalysis().update(cfg, found, i)
    return cfg

class RemoveEmptyStatements(object):
  def visit(self, cfg):
    n = len(cfg)-1
    i = 0
    while i < n:
      ua = cfg[i].action
      if not ua.isCompound() and ua.isRHSVariable() and ua.result == ua.term and ua.hasTrivialScalar():
        del cfg[i]
        n -= 1
      else:
        i += 1
    return cfg

class MergeActions(object):
  def visit(self, cfg):
    n = len(cfg)-1
    i = 0
    while i < n:
      ua = cfg[i].action
      if not ua.isCompound():
        found = -1
        V = ua.allVariables()
        for j in range(i+1,n):
          va = cfg[j].action
          if va.isRHSVariable() \
              and ua.result == va.term \
              and va.result not in V \
              and (ua.hasTrivialScalar() or va.hasTrivialScalar()) \
              and ua.result.isLocal():
            found = j
            break
          elif ua.result in va.allVariables() or ua.result == va.result:
            break
          else:
            V = V | va.allVariables() | {va.result}
        if found >= 0:
          va = cfg[found].action
          if ua.maySubstitute(ua.result, va.result, term=False):
            # this action's write target becomes va's, so it inherits va's guard
            cfg[i].action = ua.substituted(ua.result, va.result, va.getGuard(), term=False)
            cfg[i].action.add = va.add
            if not va.hasTrivialScalar():
              cfg[i].action.scalar = va.scalar
            del cfg[found]
            n -= 1
      i += 1
    return LivenessAnalysis().visit(cfg)

class DetermineLocalInitialization(object):
  def visit(self, cfg):
    numBuffers = 0
    usedBuffers = dict()
    freeBuffers = deque()
    bufferSize = dict()

    for pp in cfg:
      pp.initBuffer = dict()
      pp.bufferMap = dict()

    n = len(cfg)
    for i in range(n-1):
      ua = cfg[i].action
      # assign buffer
      if ua and not ua.isCompound() and not ua.result.isGlobal():
        # The buffer belongs to the variable, not to the window a store
        # writes: the windows of one temporary are parts of one buffer.
        local = ua.result.viewed()
        if local in usedBuffers:
          buf = usedBuffers[local]
        elif len(freeBuffers) > 0:
          buf = freeBuffers.pop()
        else:
          buf = numBuffers
          numBuffers += 1
        cfg[i].bufferMap[local] = buf
        usedBuffers[local] = buf

        # size in bytes
        datatype = ua.result.datatype
        assert datatype is not None, \
          f'No datatype deduced for {ua.result}; run SetDatatype before the code generator.'
        size = ua.result.viewed().memoryLayout().storage().requiredReals() * datatype.size()
        if buf in bufferSize:
          bufferSize[buf] = max(bufferSize[buf], size)
        else:
          bufferSize[buf] = size

      # free buffers
      # NOTE: in name order. The difference of two sets enumerates in hash
      #       order, which PYTHONHASHSEED varies between runs, and the order
      #       in which buffers go back on the free list decides which
      #       temporary gets which buffer -- and so how large each is.
      free = cfg[i].live.variables() - cfg[i+1].live.variables()
      for local in sorted(free, key=str):
        # warning: local.isLocal() check is suboptimal (but currently good enough)
        # refactor liveness for better results
        if local.isLocal():
          if local in usedBuffers:
            freeBuffers.appendleft(usedBuffers.pop(local))

    if len(cfg) > 0:
      cfg[0].initBuffer = bufferSize
    return cfg


class FindFusedGemms(object):
  def visit(self, cfg):
    context = FusedGemmsContext.get_finite_automata(readsAfter(cfg))
    try:
      for pp in cfg:
        context.process(pp)
      cfg = context.get_cfg()
    except Exception as err:
      print(f'Warning: {err}')
    return cfg
