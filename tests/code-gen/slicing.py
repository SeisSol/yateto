#!/usr/bin/env python3

from yateto import *

import numpy as np

def add(g):
  M = 32
  N = 40
  K = 40
  A = Tensor('A', (M, K))
  C = Tensor('C', (M, N))

  XA = Tensor('XA', (32, 32))
  XB = Tensor('XB', (32, 32))
  XC = Tensor('XC', (32, 32))

  class Counter:
    def __init__(self):
      self.counter = 0

  counter = Counter()

  def _(kernel):
    counter.counter += 1
    g.add(f'kernel{counter.counter}', kernel)

  _(C['ij'].subslice('j', 4, 36) <= (A['ij']).subslice('j', 8, 40) * (A['ij']).subslice('j', 0, 32))
  _([
    XC['ij'].subslice('i', i*16, (i+1)*16).subslice('j', j*16, (j+1)*16) <= (XA['ik']).subslice('i', i*16, (i+1)*16) * XB['kj'].subslice('j', j*16, (j+1)*16)
    for i in range(2) for j in range(2)
  ])

  # A product with a sparse factor is zero where the factor is, and the
  # operation narrows its other operands to that. Taken through a slice, the
  # narrowing has to survive the passes after it, or the dense operand
  # reaches past the result.
  N = 8
  table = np.zeros((N, N))
  table[0, 0] = 0.5
  table[1, 2] = -1.0
  table[7, 3] = 2.0
  table[4, 4] = 1.0
  T = Tensor('T', (N, N), spp=table)
  P = Tensor('P', (N, N))
  Q = Tensor('Q', (N, N))
  _(P['kc'].subslice('c', 5, 8) <= T['kc'].subslice('c', 2, 5) * Q['kc'].subslice('c', 5, 8))
  _(P['kc'].subslice('c', 0, 3) <= T['kc'].subslice('c', 2, 5) * Q['kc'].subslice('c', 0, 3))
  _(P['kc'] <= Q['kc'] * T['kc'])

  # A temporary written a window at a time and read whole: the windows are
  # parts of one buffer, or the read sees only the window stored last.
  W = Tensor('W', (N, 3), temporary=True)
  R = Tensor('R', (N, 3))
  S = Tensor('S', (3, N))
  _([
    W['kc'].subslice('c', 0, 1) <= Q['kc'].subslice('c', 0, 1),
    W['kc'].subslice('c', 1, 3) <= T['kl'] * R['lc'].subslice('c', 1, 3),
    P['kn'] <= W['kc'] * S['cn'],
  ])

  # A window of the second of two indices that a GEMM runs over as over one.
  # The product leaves the rows of its result for which the factor stores
  # nothing, here the last ones: they have to be cleared, whether their
  # number divides the window or not.
  V = Tensor('V', (4, 3))
  X = Tensor('X', (2, 6, 3))
  for rows in (10, 9, 7):
    stored = np.zeros((2, 10, 4))
    stored[:, :rows, :] = 1.0
    U = Tensor(f'U({rows})', (2, 10, 4), spp=stored)
    _(X['slp'] <= U['slq'].subslice('l', 4, 10) * V['qp'])

  # The indices of a product are sorted, upper case first, so the window of one
  # column leads this one. Its temporaries are laid out along that axis, and the
  # order of the result turns them by a cyclic permutation: the window goes to
  # where its axis goes. (4 and 8 columns fill a vector.)
  weight = Tensor('weight', ())
  for columns in (3, 4, 8):
    F, G = (Tensor(f'{name}({columns})', (3, 3, columns)) for name in 'FG')
    column = lambda i: F['stV'].subselect('V', i)
    _(G['stV'].subselect('V', 1)
      <= column(1) - 2.0 * weight[''] * (weight[''] * column(1) + weight[''] * column(2)))
