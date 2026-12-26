"""
Tests for computing what several statements need only once.

That the values stay right is what the random programs of test_cfg_values and
the compiled kernels of test_random_kernels are for. Here it is about what is
taken for one and the same value, and what is not.
"""
from __future__ import annotations

import contextlib
import io
import pathlib
import tempfile

import pytest

import yateto.functions as yf
from yateto import Datatype, Generator, Tensor, useArchitectureIdentifiedBy
from yateto.gemm_configuration import GeneratorCollection

N = 6


@pytest.fixture
def tensors():
    return {name: Tensor(name, (N, N)) for name in 'ABCDE'}


def emit(statements, **options):
    """The generated body of a kernel made of `statements`."""
    generator = Generator(useArchitectureIdentifiedBy('dhsw'))
    generator.add('k', statements)
    with tempfile.TemporaryDirectory() as out:
        with contextlib.redirect_stdout(io.StringIO()) as said:
            generator.generate(out, gemm_cfg=GeneratorCollection([]), **options)
        assert 'Note:' not in said.getvalue()
        code = (pathlib.Path(out) / 'kernel.cpp').read_text()
    body = code[code.index('k::execute'):]
    return body[:body.index('\n  }\n')]


def products(body):
    return body.count('* const _result = ')


def roots(body):
    return body.count('std::sqrt(')


class TestOneValue:
    def test_a_product_that_two_statements_need(self, tensors):
        A, B, C, D, E = tensors.values()
        statements = [C['ij'] <= A['ik'] * B['kj'] + D['ij'],
                      E['ij'] <= A['ik'] * B['kj']]
        assert products(emit(statements)) == 2
        assert products(emit(statements, reuse=True)) == 1

    def test_whatever_the_indices_are_called(self, tensors):
        A, B, C, D, _ = tensors.values()
        body = emit([C['ij'] <= A['ik'] * B['kj'], D['ab'] <= A['ac'] * B['cb']], reuse=True)
        assert products(body) == 1

    def test_whatever_the_order_of_the_operands(self, tensors):
        A, B, C, D, _ = tensors.values()
        body = emit([C['ij'] <= yf.sqrt(yf.mul(A['ij'], B['ij'])),
                     D['ij'] <= yf.sqrt(yf.mul(B['ij'], A['ij']))], reuse=True)
        assert roots(body) == 1

    def test_what_is_computed_from_it_is_one_as_well(self, tensors):
        A, B, C, D, E = tensors.values()
        body = emit([C['ij'] <= yf.sqrt(yf.abs(A['ik'] * B['kj'])),
                     D['ij'] <= yf.sqrt(yf.abs(A['ik'] * B['kj'])) + E['ij']], reuse=True)
        assert products(body) == 1
        assert roots(body) == 1

    def test_a_sum_goes_on_where_a_part_of_it_was_read(self, tensors):
        A, B, C, D, E = tensors.values()
        body = emit([C['ij'] <= yf.sqrt(A['ij']) + B['ij'],
                     D['ij'] <= yf.sqrt(A['ij']) + B['ij'] + E['ij']], reuse=True)
        assert roots(body) == 1


class TestTwoValues:
    def test_an_operand_that_was_written_in_between(self, tensors):
        A, B, C, D, _ = tensors.values()
        body = emit([C['ij'] <= A['ik'] * B['kj'],
                     A['ij'] <= yf.sqrt(B['ij']),
                     D['ij'] <= A['ik'] * B['kj']], reuse=True)
        assert products(body) == 2

    def test_a_difference_the_other_way_around(self, tensors):
        A, B, C, D, _ = tensors.values()
        body = emit([C['ij'] <= yf.sqrt(yf.div(A['ij'], B['ij'])),
                     D['ij'] <= yf.sqrt(yf.div(B['ij'], A['ij']))], reuse=True)
        assert roots(body) == 2

    def test_a_product_with_the_transposed(self, tensors):
        A, B, C, D, _ = tensors.values()
        body = emit([C['ij'] <= A['ik'] * B['kj'], D['ij'] <= A['ki'] * B['kj']], reuse=True)
        assert products(body) == 2

    def test_what_is_computed_only_where_a_condition_holds(self, tensors):
        """It is there where the same condition holds, and nowhere else."""
        A, B, C, D, E = tensors.values()
        flag = Tensor('flag', (), datatype=Datatype.BOOL)
        product = lambda: A['ik'] * B['kj']
        inside = [yf.assignIf(flag[''], C['ij'], product()),
                  yf.assignIf(flag[''], D['ij'], product() + E['ij'])]
        assert products(emit(inside, reuse=True)) == 1
        outside = [yf.assignIf(flag[''], C['ij'], product()), D['ij'] <= product()]
        assert products(emit(outside, reuse=True)) == 2


class TestOption:
    def test_it_can_be_said_for_each_target(self, tensors):
        A, B, C, D, _ = tensors.values()
        statements = [C['ij'] <= A['ik'] * B['kj'], D['ij'] <= A['ik'] * B['kj']]
        assert products(emit(statements, reuse={'cpu': True})) == 1
        assert products(emit(statements, reuse={'gpu': True})) == 2
