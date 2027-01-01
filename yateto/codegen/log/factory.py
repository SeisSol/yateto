import copy
from ..common import *
from .generic import Generic
from .pointwise import Pointwise

class Description(object):
  def __init__(self,
               alpha,
               add: bool,
               result: IndexedTensorDescription,
               leftTerm: IndexedTensorDescription,
               rightTerm: IndexedTensorDescription,
               loopIndices,
               transA,
               transB,
               prefetchName,
               pointwise = False,
               m = None,
               n = None,
               k = None):
    self.alpha = alpha
    self.add = add
    self.result = result
    self.leftTerm = leftTerm
    self.rightTerm = rightTerm
    self.loopIndices = loopIndices
    self.transA = transA
    self.transB = transB
    self.prefetchName = prefetchName
    self.pointwise = pointwise
    #: The index groups the product is formed over -- the free indices of
    #: each operand, and the ones summed away.
    self.m = m
    self.n = n
    self.k = k

    # An index of the loops runs over what all that have it hold something at:
    # an operand can reach further than the other one, or than the result.
    self.loopRanges = dict()
    for term in (self.result, self.leftTerm, self.rightTerm):
      for index, rng in loopRanges(term, self.loopIndices).items():
        self.loopRanges[index] = rng & self.loopRanges.get(index, rng)

    self.innerLoopIndices = self.loopIndices - self.result.indices
    self.outerLoopIndices = self.loopIndices - self.innerLoopIndices

    if self.add:
      self.assignLoopRanges = None
      self.addLoopRanges = [copy.deepcopy(self.loopRanges)]
    elif len(self.innerLoopIndices) == 0:
      self.assignLoopRanges = copy.deepcopy(self.loopRanges)
      self.addLoopRanges = None
    else:
      # peel off the very first point of the inner iteration space (that one
      # assigns), and cover the remainder with one box per inner index
      peelOff = [str(i) for i in self.innerLoopIndices]

      self.assignLoopRanges = copy.deepcopy(self.loopRanges)
      for idx in peelOff:
        self.assignLoopRanges[idx].stop = self.loopRanges[idx].start + 1

      self.addLoopRanges = []
      for n, idx in enumerate(peelOff):
        box = copy.deepcopy(self.loopRanges)
        box[idx].start = self.loopRanges[idx].start + 1
        for pinned in peelOff[n+1:]:
          box[pinned].stop = self.loopRanges[pinned].start + 1
        if box[idx].size() > 0:
          self.addLoopRanges.append(box)
      if len(self.addLoopRanges) == 0:
        self.addLoopRanges = None


def generator(arch, descr, target, attrs=None):
  pointwise = Pointwise.of(descr) if descr.pointwise else None
  return pointwise or Generic(arch, descr, target, attrs)
