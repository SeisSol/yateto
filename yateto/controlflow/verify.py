"""What the graph is taken to look like, checked rather than hoped.

Propagating a copy and dropping a dead one rest on two things being true of
every temporary: an entry of it has one definition, or one definition and a run
of accumulations after it; and it is read only where it was written. Both hold
because of the way the graph is built and nowhere because anything says so,
which is the awkward part -- a pass that broke one would not fail, it would
quietly make the bookkeeping wrong.

So they are asked. What comes back is what the graph does not look like, one
line per finding, and a graph nothing is said about is one the passes may
reason about the easy way.
"""

import collections

from ..ast.indices import BoundingBox, Range


def verify(region, reuse=False):
  """The findings, or an empty list where the graph is as it is taken to be.

  `reuse`: whether equal computations were made one. What is a part of one sum
  may then be a value that somebody else needs as it is.
  """
  cfg = region.ops
  return _generatable(cfg) + _definitions(cfg, partialSums=reuse) + _guards(cfg)


def _generatable(cfg):
  """Every statement is one that can still be generated.

  Three things are asked before a rewrite is made: that every operand is read
  from storage keeping the entries it has values at, that the destination
  keeps the entries the statement writes, and that a contraction's operands
  are still matrices. They are asked here of what came out of the rewrite, by
  the statement itself -- so a rewrite that should not have been made is
  caught by the rule that was meant to forbid it, rather than by the numbers
  being wrong somewhere else.
  """
  return [f'the statement at {position} does not stand up as it is'
          for position, action in enumerate(cfg)
          if not action.standsUp()]


def _definitions(cfg, partialSums=False):
  """An entry of a temporary is defined once, and after that it is at most
  accumulated into or scaled in place.

  A run of these is one definition in several steps, and the code generators
  rest on it being a run: a product accumulating into what is already there
  writes with beta = 1 rather than into a buffer of its own. Something reading
  it in between would be reading half a definition -- unless there are
  `partialSums`, which are values of their own as long as somebody reads them.

  A temporary may be defined window by window, as a sum over blocks or a
  product at points is. What is asked is then asked of the entries the windows
  share, of which two windows next to each other have none.
  """
  written = collections.defaultdict(list)
  read = collections.defaultdict(list)
  for position, action in enumerate(cfg):
    inPlace = False
    for var in action.operands:
      if var.isLocal() and var.name == action.result.name and _shared(_box(var), _box(action.result)):
        inPlace = True
      elif var.isLocal():
        read[var.name].append((position, _box(var)))
    if action.result.isLocal():
      written[action.result.name].append((position, _box(action.result), action.add or inPlace))

  findings = []
  for name in sorted(written):
    steps = written[name]
    positions = [position for position, _, _ in steps]
    for index, (position, box, goesOn) in enumerate(steps):
      before = [step for step in steps[:index] if _shared(box, step[1])]
      if goesOn != bool(before):
        findings.append(
          f'"{name}" is written at {positions} and that is not one definition '
          f'followed by accumulations into it')
        break
      between = sorted({at for at, reached in read[name] for start, defined, _ in before
                        if start < at < position and _shared(reached, box, defined)})
      if between and not partialSums:
        findings.append(
          f'"{name}" is read at {between}, between the steps that define it')
        break

  for name in sorted(read):
    if name not in written:
      findings.extend(f'"{name}" is read at {position} and never written'
                      for position, _ in read[name])
    else:
      findings.extend(f'"{name}" is read at {position}, before it is written'
                      for position, reached in read[name]
                      if not any(start < position and _shared(reached, defined)
                                 for start, defined, _ in written[name]))
  return findings


def _guards(cfg):
  """A temporary is read only where it was written.

  The whole right-hand side of a guarded assignment is built under that
  guard, so its temporaries are written and read under it and nowhere else.
  Reading one somewhere the guard need not hold would be reading what may
  never have been written, and would want a decision at the join -- unless
  what the guarded statement writes over had been written there in any case.
  """
  written = collections.defaultdict(list)
  findings = []
  for position, action in enumerate(cfg):
    guard = action.getGuard()
    for var in action.operands:
      if not var.isLocal():
        continue
      reached = _box(var)
      holding = [box for box, under in written[var.name] if guard.implies(under)]
      if any(_shared(reached, box) and not guard.implies(under)
             and not any(_covers(whole, reached, box) for whole in holding)
             for box, under in written[var.name]):
        findings.append(
          f'"{var}" is read at {position} under a guard that does not imply '
          f'the one it was written under')
    if action.result.isLocal() and not action.add:
      written[action.result.name].append((_box(action.result), guard))
  return findings


def _box(var):
  """The entries of its storage that an operand reaches."""
  if var.isView():
    return var.box()
  return BoundingBox([Range(0, extent) for extent in var.memoryLayout.shape()])


def _shared(*boxes):
  """Whether there is an entry that is in all of them."""
  return all(max(r.start for r in ranges) < min(r.stop for r in ranges)
             for ranges in zip(*boxes))


def _covers(whole, *boxes):
  """Whether it has every entry that is in all of the boxes."""
  return all(r.start <= max(s.start for s in ranges) and r.stop >= min(s.stop for s in ranges)
             for r, *ranges in zip(whole, *boxes))
