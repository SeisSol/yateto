"""
Tests for whether the order of two statements matters.

The answer decides which loops become one and what may stand in front of
them, so it must never be a no where the two have an entry in common. And as
long as it is asked about offsets that are said in the same terms it is
exact, which is what going through all iterations confirms here.
"""
from __future__ import annotations

import itertools
import random

import pytest

from yateto import ir
from yateto.ast.indices import Range
from yateto.ir.dependence import Touched
from yateto.memory import DenseMemoryLayout
from yateto.type import Datatype


def buffer(name='A', shape=(1000,)):
    return ir.Buffer(name, Datatype.F64, DenseMemoryLayout(shape))


def nest(loops, *ops):
    """Loops, each a pair of an index and a range, around some operations."""
    body = list(ops)
    for index, bounds in reversed(loops):
        body = [ir.Loop([index], Range(*bounds), ir.Region(body))]
    return body[0]


def store(target, *coords):
    return ir.Store(target, coords, ir.Const(1.0, Datatype.F64))


class TestWhatIsTouched:
    def test_an_accumulation_reads_as_well(self):
        i = ir.Index('i')
        assign = nest([(i, (0, 4))], store(buffer(), i))
        update = nest([(i, (0, 4))], ir.Store(buffer(), [i], ir.Const(1.0, Datatype.F64), ir.Arith))
        assert not Touched.of(assign).reads
        assert Touched.of(update).reads == Touched.of(update).writes

    def test_a_call_does_not_say(self):
        assert Touched.of(ir.Call(lambda cpp, cache: 0)) is None

    def test_a_statement_that_depends_on_a_condition_does_not_say(self):
        assert Touched.of(ir.If(None, ir.Region([store(buffer(), 0)]))) is None

    def test_buffers_that_differ_have_nothing_in_common(self):
        one, other = (Touched.of(store(buffer(name), 0)) for name in 'AB')
        assert not one.shares(other)
        assert not one.clashesWith(other)

    def test_two_that_only_read_may_change_places(self):
        A = buffer()
        reads = [Touched.of(ir.Region([ir.Load(A, [0])]).ops[0]) for _ in range(2)]
        assert reads[0].shares(reads[1])
        assert not reads[0].clashesWith(reads[1])


class TestSharedLoops:
    """What two nests do to an entry in one iteration stays in its order."""

    def clash(self, first, second, size=8):
        i, j = ir.Index('i'), ir.Index('j')
        A = buffer()
        one = Touched.of(nest([(i, (0, size))], store(A, first(ir.Affine.of(i)))), [i])
        two = Touched.of(nest([(j, (0, size))], ir.Load(A, [second(ir.Affine.of(j))])), [j])
        return one.clashesWith(two, (size,))

    def test_the_entry_of_the_same_iteration(self):
        assert not self.clash(lambda i: i, lambda i: i)

    def test_the_entry_of_the_next_iteration(self):
        assert self.clash(lambda i: i, lambda i: i + 1)

    def test_an_entry_no_iteration_gets_to(self):
        assert not self.clash(lambda i: i, lambda i: i + 8)
        assert not self.clash(lambda i: 2 * i, lambda i: 2 * i + 1)

    def test_one_entry_for_all_iterations(self):
        assert self.clash(lambda i: ir.Affine(3), lambda i: ir.Affine(3))

    def test_strides_that_differ_are_not_told_apart(self):
        # they only meet in the first iteration, but that is not looked at
        assert self.clash(lambda i: i, lambda i: 9 * i)


def _random(rng):
    """The loops and the offsets of two statements into one buffer."""
    shared = [(rng.randint(0, 4), rng.randint(1, 4)) for _ in range(rng.randint(0, 2))]
    inner = [[(rng.randint(-3, 5), start, start + rng.randint(1, 3))
              for start in [rng.randint(0, 2) for _ in range(rng.randint(0, 2))]] for _ in range(2)]
    return shared, inner, [100 + rng.randint(0, 12) for _ in range(2)]


@pytest.mark.parametrize('seed', range(8))
def test_it_is_what_all_iterations_say(seed):
    rng = random.Random(seed)
    answers = set()
    for _ in range(250):
        shared, inner, constants = _random(rng)
        touched, reached = [], []
        for which, (terms, constant) in enumerate(zip(inner, constants)):
            outer = [ir.Index(f's{k}') for k in range(len(shared))]
            own = [ir.Index(f'{"kl"[which]}{k}') for k in range(len(terms))]
            offset = ir.Affine(constant, {**{index: stride for index, (stride, _) in zip(outer, shared)},
                                          **{index: stride for index, (stride, _, _) in zip(own, terms)}})
            loops = [(index, (0, length)) for index, (_, length) in zip(outer, shared)] \
                + [(index, (start, stop)) for index, (_, start, stop) in zip(own, terms)]
            access = store(buffer(), offset) if which == 0 else ir.Load(buffer(), [offset])
            op = nest(loops, access) if loops else access
            touched.append(Touched.of(op, outer))
            reached.append({
                (iteration, constant + sum(stride * at for (stride, _), at in zip(shared, iteration))
                 + sum(stride * at for (stride, _, _), at in zip(terms, inside)))
                for iteration in itertools.product(*[range(length) for _, length in shared])
                for inside in itertools.product(*[range(start, stop) for _, start, stop in terms])})
        lengths = tuple(length for _, length in shared)
        meet = any(entry == other and (iteration != another or not shared)
                   for iteration, entry in reached[0] for another, other in reached[1])
        assert touched[0].clashesWith(touched[1], lengths) == meet, (shared, inner, constants)
        answers.add(meet)
    assert answers == {True, False}
