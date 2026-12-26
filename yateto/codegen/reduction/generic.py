from ..common import *

class Generic(object):
  def __init__(self, arch, descr):
    self._arch = arch
    self._descr = descr

  def generate(self, cpp, routineCache):
    d = self._descr

    if not d.add:
      writeBB = boundingBoxFromLoopRanges(d.result.indices, d.loopRanges)
      initializeWithZero(cpp, d.result, writeBB)

    # forLoops() prefixes its loop variables; the reduction loop is emitted into
    # the same scope and has to use the very same spelling
    sumIndex = f'{INDEX_PREFIX}{d.sumIndex}'
    datatype = d.result.datatype
    accumulator = '_acc'

    class ReductionBody(object):
      def __call__(s):
        target = f'{d.result.name}[{d.result.memoryLayout.addressString(d.result.indices)}]'
        argstr = f'{d.term.name}[{d.term.memoryLayout.addressString(d.term.indices)}]'
        call = d.optype.callstr(accumulator, argstr)

        # the accumulator gets its own scope: a rank-0 reduction has no
        # surrounding loop, and several of them may share one enclosing scope
        with cpp.AnonymousScope():
          cpp(f'{datatype.ctype()} {accumulator} = {d.optype.neutralLiteral(datatype)};')
          with cpp.For(f'int {sumIndex} = {d.sumLoopRange.start}; {sumIndex} < {d.sumLoopRange.stop}; ++{sumIndex}'):
            cpp(f'{accumulator} = {call};')

          if d.sumLoopRange.size() < d.term.indices.indexSize(d.sumIndex) \
             and d.optype.neutral(datatype) != 0:
            # the operand is zero in the rest of the index, which a sum does not
            # notice but a maximum does
            cpp(f'{accumulator} = {d.optype.callstr(accumulator, datatype.literal(0))};')

          # whatever is folded, `add` adds what comes out to the target
          scaled = accumulator if d.alpha == 1.0 else f'{scaleFactor(datatype, d.alpha)} * {accumulator}'
          cpp(f'{target} {"+=" if d.add else "="} {scaled};')

        flop = d.sumLoopRange.size()
        if d.alpha != 1.0: flop += 1
        if d.add: flop += 1
        return flop

    return forLoops(cpp, d.result.indices, d.loopRanges, ReductionBody())
