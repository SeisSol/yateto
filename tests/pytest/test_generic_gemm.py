"""Products of matrices for which no GEMM tool generates the code.

They are loops over the rows of the result, each with sums of products that
are kept in locals and stored once. What is pinned here is that no statement
adds a single product to the memory of the result, that the loops do not grow
with the operands, and that they give what plain loops over the formula give.
"""
from __future__ import annotations

import re

import numpy as np
import pytest

from yateto import Generator, Scalar, Tensor, useArchitectureIdentifiedBy
from yateto.codegen.gemm.generic import Generic
from yateto.gemm_configuration import GeneratorCollection
from yateto.memory import CSCMemoryLayout


# the layouts of the tensors a test makes align to an architecture
pytestmark = pytest.mark.usefixtures('arch')


def generate(path, kernel):
    generator = Generator(useArchitectureIdentifiedBy('dhsw'))
    generator.add('product', kernel)
    generator.generate(str(path), gemm_cfg=GeneratorCollection([]))
    code = (path / 'kernel.cpp').read_text()
    code = code[code.index('product::execute'):]
    return code[:code.index('\n  }\n')]


def loops(code):
    """The statements of each of the innermost loops."""
    return [[line.strip() for line in body.strip().splitlines()]
            for body in re.findall(r'for \([^{}]*\) \{([^{}]*)\}', code)]


def sparse(name, spp):
    return Tensor(name, spp.shape, spp=spp, memoryLayoutClass=CSCMemoryLayout)


def product(m, n, k):
    return Tensor('C', (m, n))['mn'] <= Tensor('A', (m, k))['mk'] * Tensor('B', (k, n))['kn']


class TestTwoDenseOperands:
    def test_a_small_product_is_one_loop(self, tmp_path):
        code = generate(tmp_path, product(10, 9, 7))
        body, = loops(code)
        assert code.count('#pragma omp simd') == 1
        assert len(body) == 9 * 7 + 9
        assert body[-9:] == [f'_result[0 + 1*m + 10*{n}] = _sum{n};' for n in range(9)]

    @pytest.mark.parametrize('m, n, k', [(10, 9, 7), (10, 19, 20)])
    def test_the_loops_read_no_address_from_the_kernel(self, tmp_path, m, n, k):
        code = generate(tmp_path, product(m, n, k))
        for local, name in (('double const* const _left', 'A'), ('double const* const _right', 'B'),
                            ('double* const _result', 'C')):
            assert f'{local} = {name};' in code
        assert not re.search(r'\b[ABC]\[', code)

    @pytest.mark.parametrize('m, n, k', [(21, 9, 56), (21, 25, 9), (6, 23, 35), (10, 1, 17), (3, 11, 1)])
    def test_a_loop_has_a_limited_size(self, tmp_path, m, n, k):
        code = generate(tmp_path, product(m, n, k))
        for body in loops(code):
            sums = [line for line in body if re.match(r'(double )?_sum', line)]
            stored = [line for line in body if line not in sums]
            assert len(stored) <= Generic.MAX_COLUMNS
            assert len(sums) <= len(stored) * Generic.MAX_PRODUCTS
        # with as many operations in total, and none of the loops without vectors
        assert code.count('#pragma omp simd') == len(loops(code)) <= 5

    def test_rows_that_lie_apart_make_no_vector_loop(self, tmp_path):
        kernel = Tensor('C', (10, 9))['mn'] <= Tensor('A', (7, 10))['km'] * Tensor('B', (7, 9))['kn']
        assert '#pragma omp simd' not in generate(tmp_path, kernel)


class TestASparseOperand:
    def test_on_the_right_each_column_is_a_loop(self, tmp_path):
        spp = np.eye(5, dtype=bool)
        spp[:, 2], spp[3, 3] = True, False
        kernel = Tensor('C', (10, 5))['mn'] <= Tensor('A', (10, 5))['mk'] * sparse('B', spp)['kn']
        bodies = loops(generate(tmp_path, kernel))
        assert len(bodies) == 5
        assert bodies[0] == ['double _sum = A[0 + 1*m + 10*0] * B[0 + 0];', 'C[0 + 1*m + 10*0] = _sum;']
        assert len(bodies[2]) == 5 + 1
        # nothing to add up, but the values are set
        assert bodies[3] == ['C[0 + 1*m + 10*3] = 0.0;']

    def test_on_the_left_rows_with_the_same_columns_are_a_loop(self, tmp_path):
        spp = np.zeros((9, 9), dtype=bool)
        spp[:6, :6] = spp[6:, 6:] = True
        code = generate(tmp_path, Tensor('C', (9, 4))['mn'] <= sparse('A', spp)['mk'] * Tensor('B', (9, 4))['kn'])
        rows = re.findall(r'#pragma omp simd\n *for \(int m = 0; m < (\d+); \+\+m\)', code)
        assert rows == ['6', '3']
        assert [len(body) for body in loops(code)] == [6 + 1, 3 + 1]

    def test_on_the_left_other_rows_are_statements(self, tmp_path):
        spp = np.zeros((3, 4), dtype=bool)
        spp[0, 1], spp[1, 3], spp[2, 0] = True, True, True
        code = generate(tmp_path, Tensor('C', (3, 4))['mn'] <= sparse('A', spp)['mk'] * Tensor('B', (4, 4))['kn'])
        assert 'double _sum = A[0 + 1] * B[0 + 1*1 + 4*n];' in code
        assert 'C[0 + 1*0 + 3*n] = _sum;' in code


def kernels():
    """Sizes around the limits of a loop, with everything a product can have on top of it"""
    found = {}
    for number, (m, n, k) in enumerate([(10, 9, 9), (6, 10, 16), (7, 11, 17), (1, 23, 35)]):
        def tensor(name, *shape):
            return Tensor(f'{name}{number}', shape)

        A, B, C = tensor('A', m, k), tensor('B', k, n), tensor('C', m, n)
        At, Bt, Ct = tensor('At', k, m), tensor('Bt', n, k), tensor('Ct', n, m)
        found |= {
            f'plain{number}': C['mn'] <= A['mk'] * B['kn'],
            f'added{number}': C['mn'] <= C['mn'] + A['mk'] * B['kn'],
            f'scaled{number}': C['mn'] <= Scalar('s') * A['mk'] * B['kn'],
            f'subtracted{number}': C['mn'] <= C['mn'] - 2.5 * A['mk'] * B['kn'],
            f'turned{number}': C['mn'] <= At['km'] * Bt['nk'],
            f'into{number}': Ct['nm'] <= A['mk'] * B['kn'],
        }
        rng = np.random.default_rng(number)
        some, others = rng.random((m, k)) < .4, rng.random((k, n)) < .4
        some[0, 0] = others[0, 0] = True
        S, T = sparse(f'S{number}', some), sparse(f'T{number}', others)
        found |= {
            f'left{number}': C['mn'] <= C['mn'] + Scalar('s') * S['mk'] * B['kn'],
            f'right{number}': C['mn'] <= 2.5 * A['mk'] * T['kn'],
            f'both{number}': C['mn'] <= C['mn'] - S['mk'] * T['kn'],
            f'bothScaled{number}': C['mn'] <= Scalar('s') * S['mk'] * T['kn'],
            f'window{number}': C['mn'] <= tensor('L', m + 5, k)['mk'].subslice('m', 3, m + 3) * B['kn'],
        }
    return found


@pytest.mark.parametrize('arch', ['dhsw', 'sskx'])
def test_the_products_give_what_plain_loops_give(run_unit_tests, arch):
    useArchitectureIdentifiedBy(arch)
    run_unit_tests(kernels(), arch)
