from ... import ir


def tensorOp(descr, generator=None):
  """The statement an element-wise description states.

  A sparse operand or result is addressed entry by entry, and an operand whose
  numbers are in the code has another one at every entry, so a statement with
  one of them is written out; everything else is looped over.
  """
  return ir.Elementwise(descr.result, descr.fillTerms(descr.terms), descr.optype,
                        alpha=descr.alpha, add=descr.add,
                        loopRanges=descr.loopRanges,
                        unrolled=any(descr.isSparse) or any(descr.isImmediate),
                        generator=generator)


class Generic(object):
  """One element-wise operation over an index space."""

  def __init__(self, arch, descr):
    self._arch = arch
    self._descr = descr

  def lower(self):
    return ir.unroll(tensorOp(self._descr).lower())
