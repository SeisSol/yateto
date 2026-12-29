#!/usr/bin/env python3

from yateto import *

from yateto.memory import *

import numpy as np

def checkerboard(shape):
  # cf. https://stackoverflow.com/a/51715491
  return np.indices(tuple(shape)).sum(axis=0) % 2

def invert(pattern):
  return 1 - pattern

def add(g):
  N = 4
  M = 2
  A = Tensor('A', (N,), spp=np.array([1,0,0,1]), memoryLayoutClass=PatternMemoryLayout)
  B = Tensor('B', (N,), spp=np.array([1,0,1,0]), memoryLayoutClass=PatternMemoryLayout)
  D = Tensor('D', (N,), spp=np.ones((N,)), memoryLayoutClass=PatternMemoryLayout)
  E = Tensor('E', (N,), spp=checkerboard((N,)), memoryLayoutClass=PatternMemoryLayout)
  B2 = Tensor('B2', (N, N), spp=np.ones((N, N)), memoryLayoutClass=PatternMemoryLayout)
  B3 = Tensor('B3', (N, N), spp=np.ones((N, N)), memoryLayoutClass=CSCMemoryLayout)
  B4 = Tensor('B4', (N, N), spp=checkerboard((N, N)), memoryLayoutClass=PatternMemoryLayout)
  B5 = Tensor('B5', (N, N), spp=invert(checkerboard((N, N))), memoryLayoutClass=PatternMemoryLayout)
  Z = Tensor('Z', (N, N, N), spp=np.ones((N, N, N)), memoryLayoutClass=PatternMemoryLayout)
  C0 = Tensor('C0', (N,))
  C = Tensor('C', (N, N))
  C2 = Tensor('C2', (N, N, N))

  YA = Tensor('YA', (M, M, M), spp=checkerboard((M, M, M)), memoryLayoutClass=PatternMemoryLayout)
  YB = Tensor('YB', (M, M, M), spp=checkerboard((M, M, M)), memoryLayoutClass=PatternMemoryLayout)
  YC = Tensor('YC', (M, M, M))
  C4 = Tensor('C4', (M, M, M, M))

  ZA = Tensor('ZA', (M, M, M, M, M, M), spp=checkerboard((M, M, M, M, M, M)), memoryLayoutClass=PatternMemoryLayout)
  ZB = Tensor('ZB', (M, M, M, M, M, M), spp=invert(checkerboard((M, M, M, M, M, M))), memoryLayoutClass=PatternMemoryLayout)
  ZC = Tensor('ZC', (M, M, M, M, M, M))

  class Counter:
    def __init__(self):
      self.counter = 0

  counter = Counter()

  def _(kernel):
    counter.counter += 1
    g.add(f'kernel{counter.counter}', kernel)

  _(C['ab'] <= A['a'])
  _(C['ab'] <= A['a'] + B['b'])
  _(C['ab'] <= A['a'] * B['b'])
  _(C2['abc'] <= A['a'] + B['b'])
  _(C2['abc'] <= B4['ac'])
  _(C['ij'] <= B2['ik'] * B3['kj'])
  _(C['ij'] <= B4['ik'] * B3['kj'])
  _(C['ij'] <= B4['ik'] * B3['kj'] * B4['ij'])
  _(C2['zij'] <= B2['ik'] * Z['kjz'])
  _(C0['k'] <= B4['ik'] * A['i'])

  _(C4['ijXY'] <= YA['Zik'] * YB['kXY'] * YC['Zkj'])
  _(ZC['abcxyz'] <= ZA['abcijk'] * ZB['ijkxyz'])
  _(ZC['abcxyz'] <= ZA['aibjck'] * ZB['zkyjxi'])

  # a product at each of K points, of the same pattern at all of them
  K = 8
  R = Tensor('R', (K, N, N), spp=np.broadcast_to(checkerboard((N, N)), (K, N, N)).copy(), memoryLayoutClass=PatternMemoryLayout)
  P = Tensor('P', (K, N))
  P2 = Tensor('P2', (K, N))
  _(P2['kj'] <= P['ki'] * R['kij'])
  _(P2['kj'] <= P2['kj'] + 2.0 * P['ki'] * R['kij'])

  # a part of the rows of a sparse operand, whose layout stores all of them:
  # values of the others lie before, between and behind those the product reads
  S = 8
  def rows(start, stop):
    pattern = np.zeros((S, K))
    pattern[:, start:stop] = 1
    return pattern
  L = Tensor('L', (K, K), spp=checkerboard((K, K)), memoryLayoutClass=PatternMemoryLayout)
  corner = np.zeros((K, K))
  corner[6, 0] = corner[3, 1] = corner[7, 1] = corner[2, 4] = corner[4, 4] = corner[0, 5] = 1
  L2 = Tensor('L2', (K, K), spp=corner, memoryLayoutClass=PatternMemoryLayout)
  L3 = Tensor('L3', (K, K), spp=checkerboard((K, K)), memoryLayoutClass=CSCMemoryLayout)
  L4 = Tensor('L4', (K, K), spp=np.eye(K), memoryLayoutClass=CSCMemoryLayout)
  W = Tensor('W', (S, K), alignStride=True)
  for i, (start, stop) in enumerate([(0, K), (0, 3), (2, 6), (3, 4), (5, K)]):
    V = Tensor(f'V{i}', (S, K), spp=rows(start, stop), alignStride=True)
    _(W['sj'] <= V['sk'] * L['kj'])
    _(W['sj'] <= W['sj'] + V['sk'] * L2['kj'])
    _(W['sj'] <= V['sk'] * L3['kj'])
    _(W['sj'] <= W['sj'] + V['sk'] * L4['kj'])

  # and the matrix of one point out of those of all points, whose values lie apart
  X = Tensor('X', (S, K, N), alignStride=True)
  X2 = Tensor('X2', (S, K, N), alignStride=True)
  _(X2['skj'] <= X['ski'] * R['kij'])
  _(X2['skj'] <= X2['skj'] + 2.0 * X['ski'] * R['kij'])

  # matrices of blocks on the diagonal, whose slices begin at different rows of
  # the sparse one they are multiplied with
  blocks = np.zeros((K, N, N))
  blocks[:, :2, :2] = blocks[:, 2:, 2:] = 1
  U = Tensor('U', (K, N, N), spp=blocks, memoryLayoutClass=PatternMemoryLayout)
  U2 = Tensor('U2', (K, N, N), spp=blocks)
  D2 = Tensor('D2', (N, N), spp=np.eye(N), memoryLayoutClass=CSCMemoryLayout)
  Y = Tensor('Y', (K, N, N))
  _(Y['kpj'] <= U['kij'] * D2['ip'])
  _(Y['kpj'] <= U2['kij'] * D2['ip'])
  _(Y['kpj'] <= U['kij'] * B3['ip'])
