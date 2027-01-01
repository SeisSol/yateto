"""What a kernel leaves in the tensors it writes.

The passes over the control flow graph substitute one variable for another,
merge actions, chain GEMMs and let temporaries share a buffer, all of which
has to leave every tensor the kernel is given with the value the statements
say. So the actions are run here, on flat arrays as the generated code has
them, and the result is held against numpy: once for the graph the unit tests
of a kernel are written from, which no pass has touched, and once for the one
the kernel itself is.
"""
from __future__ import annotations

import itertools
import random
from dataclasses import dataclass

import numpy as np
import pytest

import yateto.functions as yf
from yateto import Tensor
from yateto.ast.cost import BoundingBoxCostEstimator
from yateto.ast.node import FusedGEMMs
from yateto.controlflow.graph import Expression, Guard
from yateto.controlflow.transformer import DetermineLocalInitialization, LivenessAnalysis
from yateto.generator import Kernel
from yateto.memory import CSCMemoryLayout, DenseMemoryLayout
from yateto.type import Datatype

N = 3


@pytest.fixture(autouse=True)
def updates(monkeypatch):
    """The passes find the live sets anew only where they have replaced something. Each of these
    updates has to give what an analysis from scratch gives."""
    update = LivenessAnalysis.update
    updates = []

    def checked(self, cfg, first, last):
        updated = [pp.live for pp in update(self, cfg, first, last)]
        assert updated == [pp.live for pp in LivenessAnalysis().visit(cfg)]
        updates.append((first, last))
        return cfg

    monkeypatch.setattr(LivenessAnalysis, 'update', checked)
    return updates


@dataclass
class Statement:
    """`target[ij] <= sum of scale * factor * factor`, where the flag f holds if it is guarded.

    A factor is the name of a tensor and its indices. With `columns`, the
    statement is about these columns of the target only, and of the factors
    with a j.
    """
    target: str
    terms: list
    columns: tuple = None
    guarded: bool = False

    def build(self, tensors):
        def indexed(name, indices):
            node = tensors[name][indices]
            return node if self.columns is None or 'j' not in indices else node.subslice('j', *self.columns)

        total = None
        for scale, factors in self.terms:
            term = indexed(*factors[0])
            for factor in factors[1:]:
                term = term * indexed(*factor)
            term = term if scale is None else scale * term
            total = term if total is None else total + term
        target = indexed(self.target, 'ij')
        return yf.assignIf(tensors['f'][''], target, total) if self.guarded else target <= total

    def evaluate(self, state):
        if self.guarded and not state['f']:
            return
        columns = slice(None) if self.columns is None else slice(*self.columns)
        value = 0
        for scale, factors in self.terms:
            arrays = [state[name][tuple(columns if index == 'j' else slice(None) for index in indices)]
                      for name, indices in factors]
            subscripts = ','.join(indices for _, indices in factors)
            value = value + (1 if scale is None else scale) * np.einsum(f'{subscripts}->ij', *arrays)
        state[self.target][:, columns] = value


class Machine:
    """Runs the actions of a control flow graph, with one flat array per tensor or buffer."""

    def __init__(self, layouts, values):
        self.memory = {}
        self.buffers = {}
        for name, layout in layouts.items():
            self.memory[name] = np.full(layout.requiredReals(), np.nan)
            self.write(name, layout, values[name])

    @staticmethod
    def stores(layout, entry):
        while hasattr(layout, 'base'):
            entry, layout = layout.relidx(entry), layout.base
        return all(r.start <= e < r.stop for e, r in zip(entry, layout.bbox())) and layout.hasValue(entry)

    def array(self, name):
        # the temporaries of the plain graph are not assigned to a buffer
        return self.memory.setdefault(self.buffers.get(name, name), np.full(N * N, np.nan))

    def read(self, name, layout):
        value = np.zeros(layout.shape())
        for entry in np.ndindex(*layout.shape()):
            if self.stores(layout, entry):
                value[entry] = self.array(name)[layout.address(entry)]
        return value

    def write(self, name, layout, value, add=False):
        for entry in np.ndindex(*layout.shape()):
            if self.stores(layout, entry):
                address = layout.address(entry)
                self.array(name)[address] = (self.array(name)[address] if add else 0) + value[entry]
            else:
                assert value[entry] == 0, f'{name} has no place for its entry {entry}'

    def holds(self, guard):
        return all(bool(self.memory[str(variable)][0]) == polarity
                   for variable, _, polarity in Guard.coerce(guard).literals())

    def step(self, result, node, variables, add, scalar, guard):
        if not self.holds(guard):
            return
        operands = [self.read(str(variable), variable.memoryLayout()) for variable in variables]
        value = operands[0]
        if node is not None:
            subscripts = ','.join(child.indices.tostring() for child in node)
            value = np.einsum(f'{subscripts}->{node.indices.tostring()}', *operands)
        self.write(str(result), result.memoryLayout(), (1 if scalar is None else scalar) * value, add)

    def run(self, cfg):
        for size, buffer in [(size, buffer) for pp in cfg for buffer, size in (pp.initBuffer or {}).items()]:
            self.memory[('buffer', buffer)] = np.full(size // 8, np.nan)
        for pp in cfg:
            self.buffers.update({str(local): ('buffer', buffer) for local, buffer in (pp.bufferMap or {}).items()})
            action = pp.action
            if action is None:
                continue
            if not isinstance(action.term, Expression):
                self.step(action.result, None, [action.term], action.add, action.scalar, action.condition)
            elif isinstance(action.term.node, FusedGEMMs):
                variables = action.term.variableList()
                for i, node in enumerate(action.term.node.get_children()):
                    self.step(variables[3 * i], node, variables[3 * i + 1:3 * i + 3],
                              action.add[i], action.scalar[i], action.condition[i])
            else:
                self.step(action.result, action.term.node, action.term.variableList(),
                          action.add, action.scalar, action.condition)


def listing(program, cfg):
    return '\n'.join([str(statement) for statement in program] + ['=>'] + [
        f'{a.result} {"+=" if a.add else "="} {"" if a.scalar is None else f"{a.scalar} * "}{a.term} {a.getGuard()}'
        for a in (pp.action for pp in cfg) if a is not None])


def tensorsOf(program, sparse=None, temporary=()):
    names = {name for s in program for _, factors in s.terms for name, _ in factors} | {s.target for s in program}
    tensors = {name: Tensor(name, (N, N), temporary=name in temporary) for name in sorted(names)}
    tensors.update({name: tensor for name, tensor in (sparse or {}).items() if name in names})
    if any(s.guarded for s in program):
        tensors['f'] = Tensor('f', (), datatype=Datatype.BOOL)
    return tensors


def check(arch, program, target='cpu', **kwargs):
    """Both graphs of the kernel leave what numpy says; returns the one of the kernel."""
    tensors = tensorsOf(program, **kwargs)
    kept = [name for name, tensor in tensors.items() if not tensor.temporary]
    numbers = np.random.default_rng(len(program))
    values = {name: numbers.random(tensor.shape()) * tensor.spp().as_ndarray() for name, tensor in tensors.items()}

    def compare(cfg, layouts):
        for flag in (0.0, 1.0) if 'f' in tensors else (None,):
            state = {name: value.copy() for name, value in values.items()}
            if flag is not None:
                state['f'] = np.array(flag)
            machine = Machine(layouts, state)
            machine.run(cfg)
            for statement in program:
                statement.evaluate(state)
            for name in kept:
                np.testing.assert_allclose(machine.read(name, layouts[name]), state[name], rtol=1e-12, atol=1e-12,
                                           err_msg=f'{name}, f = {flag}\n{listing(program, cfg)}')

    kernel = Kernel('k', [statement.build(tensors) for statement in program], target=target)
    kernel.prepareUntilUnitTest(arch)
    # now rather than later: the next passes rewrite the nodes of this graph as well
    compare(kernel.cfg, {name: DenseMemoryLayout(tensors[name].shape()) for name in kept})
    kernel.prepareUntilCodeGen(BoundingBoxCostEstimator, enableFusedGemm=True)
    compare(DetermineLocalInitialization().visit(kernel.cfg), {name: tensors[name].memoryLayout() for name in kept})
    return kernel.cfg


class TestResults:
    def test_an_output_read_for_the_last_time_keeps_its_value(self, arch):
        # Y is not needed past the difference, and is a result all the same
        check(arch, [
            Statement('Y', [(None, [('X', 'ij')]), (None, [('A', 'ik'), ('B', 'kj')])]),
            Statement('D', [(None, [('Y', 'ij')]), (-1.0, [('X', 'ij')])]),
            Statement('Z', [(None, [('D', 'ik'), ('B', 'kj')])]),
        ], temporary=['D'])

    def test_a_store_into_a_window_leaves_the_rest(self, arch):
        check(arch, [
            Statement('Y', [(None, [('A', 'ij')])]),
            Statement('D', [(None, [('Y', 'ij')]), (None, [('X', 'ij')])]),
            Statement('Z', [(None, [('D', 'ik'), ('B', 'kj')])]),
            Statement('Y', [(None, [('B', 'ij')])], columns=(0, 1)),
        ], temporary=['D'])

    def test_a_conditional_store_leaves_the_value_where_it_does_not_run(self, arch):
        check(arch, [
            Statement('Y', [(None, [('A', 'ij')])]),
            Statement('D', [(None, [('Y', 'ij')]), (None, [('X', 'ij')])]),
            Statement('Z', [(None, [('D', 'ik'), ('B', 'kj')])]),
            Statement('Y', [(None, [('B', 'ij')])], guarded=True),
        ], temporary=['D'])

    def test_a_conditional_store_needs_no_copy(self, arch):
        # where the condition holds, nobody needs the value from before
        cfg = check(arch, [Statement('Y', [(None, [('A', 'ik'), ('B', 'kj')])], guarded=True)])
        assert [str(pp.action.result) for pp in cfg if pp.action is not None] == ['Y']

    @pytest.mark.parametrize('columns', [None, (0, 1), (1, 3)])
    def test_a_sum_in_place_needs_no_copy(self, arch, columns):
        # neither if it is a window of Y, whose other columns are a result as well
        cfg = check(arch, [Statement('Y', [(None, [('Y', 'ij')]), (None, [('A', 'ik'), ('B', 'kj')])], columns)])
        assert [(str(pp.action.result), pp.action.add) for pp in cfg if pp.action is not None] == [('Y', True)]

    def test_a_summand_keeps_its_indices(self, arch):
        # C, which the kernel writes, is the first summand to be added, not the first in the sum
        check(arch, [
            Statement('C', [(2.0, [('B', 'ij')])]),
            Statement('D', [(None, [('A', 'ji')]), (None, [('C', 'ij')])]),
        ])


FEATURES = {
    'dense': {},
    'temporaries': {'temporaries': True},
    'windows': {'windows': True, 'temporaries': True},
    'conditions': {'conditions': True, 'temporaries': True},
    'transposed': {'transposed': True, 'temporaries': True},
    'sparse': {'sparse': True, 'transposed': True, 'temporaries': True},
    'device': {'target': 'gpu', 'temporaries': True, 'conditions': True, 'transposed': True},
}


class TestRandomKernels:
    """A few statements each, over sums of scaled matrices and products of two."""

    PROGRAMS = 40

    @staticmethod
    def program(rng, temporaries, windows, conditions, transposed, written):
        known = ['A', 'B', 'C', 'D']

        def factor(indices):
            return rng.choice(known), indices[::-1] if transposed and rng.random() < 0.3 else indices

        def term():
            factors = [factor('ik'), factor('kj')] if rng.random() < 0.4 else [factor('ij')]
            return rng.choice([None, None, -1.0, 2.0]), factors

        program = []
        for _ in range(rng.randint(2, 5)):
            statement = Statement(rng.choice(written + (['S', 'T'] if temporaries else [])),
                                  [term() for _ in range(rng.randint(1, 3))])
            # only a tensor that has a value has one to keep
            if statement.target in known:
                if windows and rng.random() < 0.3:
                    statement.columns = rng.choice([(i, j) for i, j in itertools.combinations(range(N + 1), 2)
                                                    if j - i < N])
                statement.guarded = conditions and rng.random() < 0.3
            else:
                known.append(statement.target)
            program.append(statement)
        return program

    @staticmethod
    def pattern(name, rng):
        """At least one entry, and often a row and a column of zeros."""
        pattern = np.array([[rng.random() < 0.6 for _ in range(N)] for _ in range(N)], order='F')
        if rng.random() < 0.5:
            pattern[rng.randrange(N), :] = False
            pattern[:, rng.randrange(N)] = False
        pattern[rng.randrange(N), rng.randrange(N)] = True
        return Tensor(name, (N, N), spp=pattern, memoryLayoutClass=rng.choice([DenseMemoryLayout, CSCMemoryLayout]))

    @pytest.mark.parametrize('features', FEATURES)
    def test_leaves_what_the_statements_say(self, arch, features):
        rng = random.Random(features)
        wanted = {'temporaries': False, 'windows': False, 'conditions': False, 'transposed': False,
                  'sparse': False, 'target': 'cpu', **FEATURES[features]}
        sparse, target = wanted.pop('sparse'), wanted.pop('target')
        for _ in range(self.PROGRAMS):
            program = self.program(rng, written=['C', 'D'] if sparse else ['A', 'B', 'C', 'D'], **wanted)
            patterns = {name: self.pattern(name, rng) for name in ('A', 'B')} if sparse else None
            check(arch, program, target=target, sparse=patterns, temporary=['S', 'T'])
