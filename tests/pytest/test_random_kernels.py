"""
Kernels thrown together at random, compiled, and held against plain loops.

The random programs of test_cfg_values run the statements of the graph. What
becomes of a statement after that -- which loops are made one, what is written
out, what stays in a register instead of being stored -- shows in the code
alone. So these are compiled, and yateto's own unit tests compare each of them
with loops over its formula, which none of all that has touched.
"""
from __future__ import annotations

import random

import numpy as np
import pytest

import yateto.functions as yf
from yateto import Datatype, Scalar, Tensor, useArchitectureIdentifiedBy
from yateto.memory import CSCMemoryLayout

N = 5


class Kernel:
    """A few statements that take up what those before them have left."""

    def __init__(self, rng):
        self.rng = rng
        block = np.zeros((N, N), dtype=bool)
        block[1:4, 2:5] = True
        scattered = np.array([[(3 * i + 2 * j) % 5 < 2 for j in range(N)] for i in range(N)])
        self.matrices = [Tensor('A', (N, N)), Tensor('B', (N, N)), Tensor('P', (N, N), spp=block),
                         Tensor('Q', (N, N), spp=scattered, memoryLayoutClass=CSCMemoryLayout)]
        self.vectors = [Tensor('a', (N,)), Tensor('b', (N,))]
        self.scalar, self.flags = Scalar('s'), [Tensor('f', (), datatype=Datatype.BOOL)]
        #: conditions that the kernel finds out by itself
        self.conditions = [Tensor(name, (), temporary=True, datatype=Datatype.BOOL) for name in 'gh']
        #: whatever can be written, and those of it that hold no value before
        self.targets = {2: [Tensor(name, (N, N)) for name in 'CDE'], 1: [Tensor(name, (N,)) for name in 'cd']}
        self.temporaries = {2: [Tensor(name, (N, N), temporary=True) for name in 'ST'],
                            1: [Tensor('t', (N,), temporary=True)]}
        self.singles = [Tensor(name, (N, N), temporary=True, datatype=Datatype.F32) for name in 'XY']
        #: operations that a later one may ask for once more
        self.used = {'ij': [], 'i': []}
        #: the columns the statement is about, and what it writes them to
        self.columns, self.target = None, None
        self.matrices += self.targets[2]
        self.vectors += self.targets[1]

    def read(self, tensor, indices):
        """The tensor, or as many of its columns as the statement is about."""
        node = tensor[indices]
        if self.columns is None or 'j' not in indices:
            return node
        start, stop = self.columns
        if tensor is not self.target:
            start = self.rng.randint(0, N - (stop - start))
        return node.subslice('j', start, start + self.columns[1] - self.columns[0])

    def matrix(self, indices):
        return self.read(self.rng.choice(self.matrices), indices)

    def leaf(self, indices):
        if indices == 'i':
            return self.rng.choice(self.vectors)['i']
        kind = self.rng.random()
        if kind < 0.2:
            return self.read(self.rng.choice(self.vectors), self.rng.choice(indices))
        return self.matrix(indices[::-1] if kind < 0.4 else indices)

    def term(self, indices, depth):
        """An operand, or something that is computed of further ones."""
        rng = self.rng
        if depth == 0 or rng.random() < 0.15:
            return self.leaf(indices)
        if self.used[indices] and rng.random() < 0.25:
            return rng.choice(self.used[indices])()
        # said as often as it is asked for, since every use has a node of its own
        seed = rng.random()
        build = lambda: Kernel._build(self, random.Random(seed), indices, depth, list(self.matrices), list(self.vectors))
        self.used[indices].append(build)
        return build()

    def _build(self, rng, indices, depth, matrices, vectors):
        here = Kernel.__new__(Kernel)
        here.__dict__.update(self.__dict__, rng=rng, matrices=matrices, vectors=vectors, used={'ij': [], 'i': []})
        next = lambda which=indices: here.term(which, depth - 1)
        kind = rng.choice(['product', 'product', 'sum', 'sum', 'scaled', 'root', 'max', 'times', 'where', 'sine', 'fold'])
        if kind == 'product':
            if indices == 'i':
                return here.matrix('ik') * rng.choice(vectors)['k']
            return here.matrix(rng.choice(['ik', 'ki'])) * here.matrix(rng.choice(['kj', 'jk']))
        if kind == 'sum':
            return next() + next()
        if kind == 'scaled':
            return rng.choice([2.0, -1.0, 0.5, self.scalar]) * next()
        if kind == 'root':
            return yf.sqrt(yf.abs(next()))
        if kind == 'max':
            return rng.choice([yf.maximum, yf.minimum])(next(), next())
        if kind == 'times':
            return yf.mul(next(), yf.minimum(yf.abs(next()), 2.0))
        if kind == 'where':
            return yf.where(yf.greater(next(), next()), next(), next())
        if kind == 'sine':
            return yf.sin(next())
        if indices == 'i':
            # of something that has the index in any case, and is not sparse
            folded = yf.add(here.matrix('ij'), next('ij'))
            return rng.choice([yf.max, yf.min, yf.sum])(folded, 'j')
        return yf.abs(next())

    def statement(self):
        rng = self.rng
        if self.conditions and rng.random() < 0.15:
            condition = self.conditions.pop()
            decide = rng.choice([yf.any, yf.all])
            decision = decide(yf.greater(self.matrix('ij'), self.term('ij', 1)), 'ij')
            self.flags.append(condition)
            return condition[''] <= decision
        rank = rng.choice([2, 2, 2, 1])
        indices = 'ij'[:rank]
        target = rng.choice(self.targets[rank])
        if rank == 2 and rng.random() < 0.2:
            self.target, self.columns = target, rng.choice([(0, 2), (1, 4), (3, 5), (2, 3)])
            window = target['ij'].subslice('j', *self.columns)
            value = self.term('ij', 2)
            if rng.random() < 0.3:
                value = target['ij'].subslice('j', *self.columns) + value
            self.target, self.columns = None, None
            return window <= value
        value = self.term(indices, 2)
        if rng.random() < 0.3 and self.temporaries[rank]:
            target = self.temporaries[rank].pop()
            (self.matrices if rank == 2 else self.vectors).append(target)
            return target[indices] <= value
        if rank == 2 and self.singles and rng.random() < 0.15:
            single = self.singles.pop()
            return [single['ij'] <= value, target['ij'] <= single['ij']]
        if rng.random() < 0.3:
            value = target[indices] + value
        if rng.random() < 0.2:
            return yf.assignIf(rng.choice(self.flags)[''], target[indices], value)
        return target[indices] <= value

    def statements(self):
        out = []
        for _ in range(self.rng.randint(2, 6)):
            statement = self.statement()
            out += statement if isinstance(statement, list) else [statement]
        return out


def kernels(seed, count):
    rng = random.Random(seed)
    return {f'k{number}': Kernel(rng).statements() for number in range(count)}


@pytest.mark.parametrize('reuse', [False, True])
def test_the_kernels_give_what_the_plain_loops_give(run_unit_tests, reuse):
    useArchitectureIdentifiedBy('dhsw')
    run_unit_tests(kernels(f'reuse {reuse}', 40), reuse=reuse)
