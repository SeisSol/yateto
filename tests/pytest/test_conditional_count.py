"""What a kernel states of its operations and operands where not all of its
conditions hold."""
from __future__ import annotations

import pathlib
import re
import shutil
import subprocess

import pytest

from yateto import Generator, Tensor
from yateto.codegen.conditional import ConditionalCount, conditionNames
from yateto.description import TensorDescription
from yateto.gemm_configuration import GeneratorCollection
from yateto.guard import Bit, Guard
from yateto.type import Datatype

import yateto.functions as yf

N = 8

FUNCTIONS = ('nonZeroFlops', 'hardwareFlops', 'inboundConstBytes', 'inboundBytes', 'outboundBytes')


def condition(name, version=0, polarity=True):
    tensor = Tensor(name, (), datatype=Datatype.BOOL)
    variable = TensorDescription(name, tensor.memoryLayout(), tensor.spp(), tensor=tensor, writable=True)
    return Guard.literal(variable, version, polarity)


class TestCount:
    @pytest.fixture
    def a(self):
        return condition('a')

    @pytest.fixture
    def b(self):
        return condition('b')

    @staticmethod
    def code(count):
        return count.ccode(conditionNames([count]))

    def test_what_no_condition_guards_counts_always(self):
        count = ConditionalCount()
        count.add([Guard.always()], 3)
        count.add([Guard.always()], 4)
        assert self.code(count) == '7'
        assert not conditionNames([count])

    def test_a_part_counts_where_its_condition_holds(self, a):
        count = ConditionalCount()
        count.add([Guard.always()], 3)
        count.add([a], 5)
        count.add([a], 6)
        assert self.code(count) == '3 + (a ? 11 : 0)'
        assert count.total() == 14

    def test_a_conjunction_asks_for_all_of_its_conditions(self, a, b):
        count = ConditionalCount()
        count.add([a & b.negation()], 5)
        assert self.code(count) == '0 + ((a && !b) ? 5 : 0)'

    def test_a_part_with_several_guards_counts_where_one_holds(self, a, b):
        count = ConditionalCount()
        count.add([a, b], 5)
        assert self.code(count) == '0 + ((a || b) ? 5 : 0)'

    def test_a_guard_that_implies_another_adds_nothing(self, a, b):
        count = ConditionalCount()
        count.add([a & b, a], 5)
        count.add([a, Guard.always(), b], 7)
        assert self.code(count) == '7 + (a ? 5 : 0)'

    def test_what_never_runs_does_not_count(self, a):
        count = ConditionalCount()
        count.add([Guard.never()], 5)
        count.add([Guard.never(), a], 6)
        assert self.code(count) == '0 + (a ? 6 : 0)'

    def test_a_share_leaves_no_rest(self, a, b):
        measure = ConditionalCount()
        measure.add([Guard.always()], 1)
        measure.add([a], 1)
        measure.add([b], 1)
        count = ConditionalCount()
        count.addLike(100, measure)
        assert count.total() == 100
        assert self.code(count) == '34 + (a ? 33 : 0) + (b ? 33 : 0)'

    def test_nothing_to_share_by_counts_always(self):
        count = ConditionalCount()
        count.addLike(100, ConditionalCount())
        assert self.code(count) == '100'

    def test_the_versions_of_a_condition_have_names_of_their_own(self):
        count = ConditionalCount()
        count.add([condition('a', 1)], 1)
        count.add([condition('a', 3)], 2)
        count.add([condition('a(1,2)', 3)], 4)
        assert self.code(count) == '0 + (a ? 1 : 0) + (a_2 ? 2 : 0) + (a_1_2 ? 4 : 0)'

    def test_a_bit_of_a_number_is_named_by_both(self):
        number = Tensor('number(1)', (), datatype=Datatype.I32)
        variable = TensorDescription('number(1)', number.memoryLayout(), number.spp(), tensor=number, writable=True)
        count = ConditionalCount()
        count.add([Guard.literal(Bit(variable, 0))], 1)
        count.add([Guard.literal(Bit(variable, 12)) & Guard.literal(Bit(variable, 0))], 2)
        assert self.code(count) == '0 + (number_1_bit0 ? 1 : 0) + ((number_1_bit0 && number_1_bit12) ? 2 : 0)'


def tensors():
    names = {name: Tensor(name, (N, N)) for name in ('A', 'B', 'C', 'D', 'E', 'O')}
    flags = {name: Tensor(name, (), datatype=Datatype.BOOL) for name in ('outer', 'inner')}
    return {**names, **flags}


def nested(g):
    """The norm of what comes in decides whether there is anything to do, and
    what that gives whether there is more."""
    t = tensors()
    g.add('k', [
        t['outer'][''] <= yf.any(yf.greater(t['A']['ij'], t['B']['ij']), 'ij'),
        yf.assignIf(t['outer'][''], t['O']['ij'], t['A']['ik'] * t['C']['kj']),
        yf.assignIf(t['outer'][''], t['inner'][''],
                    yf.any(yf.greater(t['O']['ij'], t['B']['ij']), 'ij')),
        yf.assignIf(t['inner'][''], t['E']['ij'], t['O']['ik'] * t['D']['kj']),
    ])


def generate(directory, build, arch):
    g = Generator(arch)
    build(g)
    g.generate(str(directory), namespace='yateto', gemm_cfg=GeneratorCollection([]))
    return (directory / 'kernel.h').read_text()


def check(tmp_path, build, arch, statements):
    """That the given static assertions hold of the generated header."""
    compiler = shutil.which('g++') or shutil.which('clang++')
    if compiler is None:
        pytest.skip('needs a C++ compiler')
    gen = tmp_path / 'gen'
    gen.mkdir()
    generate(gen, build, arch)
    source = tmp_path / 'check.cpp'
    source.write_text('#include "kernel.h"\nusing namespace yateto::kernel;\n'
                      + ''.join(f'static_assert({statement});\n' for statement in statements))
    include = pathlib.Path(__file__).resolve().parents[2] / 'include'
    run = subprocess.run([compiler, '-std=c++17', '-fsyntax-only', '-Wall', '-Wextra', '-Werror',
                          '-Wno-unknown-pragmas', str(source), f'-I{include}', f'-I{gen}'],
                         capture_output=True, text=True)
    assert run.returncode == 0, run.stderr


class TestHeader:
    def test_a_kernel_without_conditions_has_none(self, tmp_path, arch):
        def build(g):
            t = tensors()
            g.add('k', t['O']['ij'] <= t['A']['ik'] * t['B']['kj'])

        assert 'Conditions' not in generate(tmp_path, build, arch)

    def test_the_conditions_go_by_their_tensors(self, tmp_path, arch):
        kernel_h = generate(tmp_path, nested, arch)
        body = re.search(r'struct Conditions \{(.*?)\n\s*\};', kernel_h, re.S).group(1)
        assert re.findall(r'bool (\w+)\{\};', body) == ['outer', 'inner']

    def test_a_kernel_does_all_of_it_where_all_conditions_hold(self, tmp_path, arch):
        check(tmp_path, nested, arch,
              [f'k::{function}({{true, true}}) == k::{function}()' for function in FUNCTIONS])

    def test_a_kernel_does_less_with_every_condition_that_does_not(self, tmp_path, arch):
        product = N * N * (2 * N - 1)
        real = arch.bytesPerReal * N * N
        check(tmp_path, nested, arch, [
            f'k::nonZeroFlops({{true, true}}) - k::nonZeroFlops({{true, false}}) == {product}',
            f'k::nonZeroFlops({{true, false}}) - k::nonZeroFlops({{false, false}}) >= {product}',
            # the inner condition has no value where the outer one does not hold
            *(f'k::{function}({{false, true}}) == k::{function}({{false, false}})' for function in FUNCTIONS),
            # what it reads for the first condition, and what it reads and writes beyond that
            f'k::inboundBytes({{false, false}}) == {2 * real}',
            f'k::inboundBytes({{true, false}}) == {3 * real}',
            f'k::inboundBytes({{true, true}}) == {4 * real}',
            f'k::outboundBytes({{true, true}}) - k::outboundBytes({{true, false}}) == {real}',
            f'k::outboundBytes({{true, false}}) - k::outboundBytes({{false, false}}) >= {real}',
        ])

    def test_a_condition_without_a_name_is_taken_to_hold(self, tmp_path, arch):
        def build(g):
            t = tensors()
            g.add('k', yf.assignIf(yf.any(yf.greater(t['A']['ij'], t['B']['ij']), 'ij'),
                                   t['O']['ij'], t['A']['ik'] * t['C']['kj']))

        assert 'Conditions' not in generate(tmp_path, build, arch)

    def test_a_family_takes_the_conditions_of_all_of_its_members(self, tmp_path, arch):
        def build(g):
            t = tensors()
            product = t['A']['ik'] * t['C']['kj']
            g.add('fam(0)', yf.assignIf(t['outer'][''], t['O']['ij'], product))
            g.add('fam(1)', t['O']['ij'] <= product)
            g.add('fam(3)', yf.assignIf(t['inner'][''], t['O']['ij'], product))

        product = N * N * (2 * N - 1)
        check(tmp_path, build, arch, [
            *(f'fam::{function}({{true, true}}, {i}) == fam::{function}({i})'
              for function in FUNCTIONS for i in (0, 1, 3)),
            'fam::nonZeroFlops({false, true}, 0) == 0',
            f'fam::nonZeroFlops({{true, false}}, 0) == {product}',
            f'fam::nonZeroFlops({{false, false}}, 1) == {product}',
            'fam::nonZeroFlops({true, false}, 3) == 0',
            f'fam::nonZeroFlops({{false, true}}, 3) == {product}',
        ])
