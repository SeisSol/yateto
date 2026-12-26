"""Products at points: one product at each of many points, written as loops
over the points.

What is pinned here is when that happens, what the loops look like -- one per
entry of the product, however many points there are -- and, compiled, that
they give what the plain loops of the generated unit tests give; so do the
GEMMs of the products where the points differ too much for such loops.
"""
from __future__ import annotations

import re

import numpy as np
import pytest

from yateto import Generator, Scalar, Tensor, useArchitectureIdentifiedBy
from yateto.ast.indices import Indices
from yateto.ast.node import pointwiseIndex
from yateto.gemm_configuration import GeneratorCollection
from yateto.memory import CSCMemoryLayout, PatternMemoryLayout
from yateto.type import Datatype


# the layouts of the tensors a test makes align to an architecture
pytestmark = pytest.mark.usefixtures('arch')

SIZES = {'k': 16, 'l': 3, 'm': 10, 'q': 9, 'p': 9, 'r': 5}


def indices(names):
    return Indices(names, [SIZES[name] for name in names])


def loopsOverThePoints(code):
    return len(re.findall(r'#pragma omp simd\n *for \(int _k = \d+;', code))


def blocks(points, sizes=(6, 3)):
    """The pattern of one rotation of a tensor and a vector at each point."""
    n = sum(sizes)
    spp = np.zeros((n, n), dtype=bool)
    start = 0
    for size in sizes:
        spp[start:start + size, start:start + size] = True
        start += size
    return np.broadcast_to(spp, (points, n, n)).copy()


def rotation(points, name='T', spp=None):
    spp = blocks(points) if spp is None else spp
    tensor = Tensor(name, spp.shape, spp=spp)
    tensor.setMemoryLayout(PatternMemoryLayout, alignStride=False)
    return tensor


def generate(path, kernels, arch='dhsw', target='cpu'):
    generator = Generator(useArchitectureIdentifiedBy(arch))
    for name, kernel in kernels.items():
        generator.add(name, kernel, target=target)
    generator.generate(str(path), gemm_cfg=GeneratorCollection([]))
    return (path / 'kernel.cpp').read_text()


def body(code, name):
    text = code[code.index(f'{name}::execute'):]
    return text[:text.index('\n  }\n')]


class TestIndex:
    @pytest.mark.parametrize('left, right, result, index', [
        ('kq', 'kqp', 'kp', 'k'),   # a vector times a matrix at each point
        ('kqp', 'kq', 'kp', 'k'),   # the other way around
        ('kq', 'kq', 'k', 'k'),     # a product of two vectors
        ('kqr', 'kqrp', 'kp', 'k'),
        ('qk', 'kqp', 'kp', None),  # the points are not next to each other
        ('kq', 'kqp', 'pk', None),
        ('kq', 'qp', 'kp', None),   # one matrix for all points: a GEMM
        ('kmq', 'kqp', 'kmp', None),  # a GEMM at each point
        ('lq', 'lqp', 'lp', None),  # too few points
    ])
    def test_which_index_counts_the_points(self, left, right, result, index):
        assert pointwiseIndex(indices(left), indices(right), indices(result)) == index


class TestLoops:
    @staticmethod
    def kernels(points):
        V, I = Tensor('V', (points, 10)), Tensor('I', (10, 9))
        O, T = Tensor('O', (points, 9)), rotation(points)
        return {'rotate': O['kp'] <= V['km'] * I['mq'] * T['kqp']}

    def test_the_code_does_not_grow_with_the_points(self, tmp_path):
        few, many = tmp_path / 'few', tmp_path / 'many'
        few.mkdir(), many.mkdir()
        lines = [body(generate(path, self.kernels(points)), 'rotate').count('\n')
                 for path, points in ((few, 16), (many, 64))]
        assert lines[0] == lines[1]

    def test_one_vectorized_loop_for_all_entries(self, tmp_path):
        code = body(generate(tmp_path, self.kernels(16)), 'rotate')
        assert code.count('#pragma omp simd\n    for (int _k = 0; _k < 16; ++_k)') == 1
        # six and three factors for the entries of the two blocks, each of
        # which is read for all of them at once
        assert len(re.findall(r'T\[1\*_k(?: \+ \d+)?\] \* _v\d+[);]', code)) == 6 * 6 + 3 * 3
        assert len(re.findall(r'_v\d+ = _tmp0\[1\*_k(?: \+ \d+)?\];', code)) == 9

    def test_the_values_at_the_points_have_the_points_first(self, tmp_path):
        """so that the GEMM before takes them together as well"""
        code = body(generate(tmp_path, self.kernels(16)), 'rotate')
        assert 'double* const _result = _tmp0;' in code
        assert 'double _sum1 = _left[0 + 1*m + 16*0] * _right[0 + 1*0 + 10*1];' in code
        assert '_result[0 + 1*m + 16*1] = _sum1;' in code

    def test_a_pattern_that_differs_between_the_points_stays_as_it_was(self, tmp_path):
        spp = blocks(16)
        spp[3, 0, 1] = False
        A, O = Tensor('A', (16, 9)), Tensor('O', (16, 9))
        code = body(generate(tmp_path, {'k': O['kp'] <= A['kq'] * rotation(16, spp=spp)['kqp']}), 'k')
        assert loopsOverThePoints(code) == 0
        assert '_C = O + 3;' in code


def everything():
    kernels = {}
    A, O, S = Tensor('A', (16, 9)), Tensor('O', (16, 9)), Tensor('S', (16,))
    T, s = rotation(16), Scalar('s')
    V, I = Tensor('V', (16, 10)), Tensor('I', (10, 9))
    kernels['assign'] = O['kp'] <= A['kq'] * T['kqp']
    kernels['add'] = O['kp'] <= O['kp'] + A['kq'] * T['kqp']
    kernels['scaled'] = O['kp'] <= s * A['kq'] * T['kqp']
    kernels['scaledAdd'] = O['kp'] <= O['kp'] + 3.0 * s * A['kq'] * T['kqp']
    kernels['transposed'] = O['kp'] <= A['kq'] * T['kpq']
    kernels['afterGemm'] = O['kp'] <= V['km'] * I['mq'] * T['kqp']
    # the padding behind the points stays free of what the loops write
    P = Tensor('P', (13, 9), alignStride=True)
    X, Y = Tensor('X', (13, 9), alignStride=True), rotation(13, 'Y')
    kernels['padded'] = P['kp'] <= X['kq'] * Y['kqp']
    # entries that nothing contributes to: between the others, and around them
    spp = blocks(16)
    spp[:, :, [0, 3, 8]] = False
    H = rotation(16, 'H', spp)
    kernels['holes'] = O['kp'] <= A['kq'] * H['kqp']
    kernels['holesAdd'] = O['kp'] <= O['kp'] + A['kq'] * H['kqp']
    # points where everything is zero
    spp = blocks(16)
    spp[:5] = spp[14:] = False
    kernels['somePoints'] = O['kp'] <= A['kq'] * rotation(16, 'R', spp)['kqp']
    # dense operands, several indices at a point
    D, E = Tensor('D', (16, 3, 3)), Tensor('E', (16, 3))
    F, G = Tensor('F', (16, 3)), Tensor('G', (16, 3, 3, 4))
    kernels['dense'] = F['ka'] <= D['kab'] * E['kb']
    kernels['dot'] = S['k'] <= E['ka'] * F['ka']
    kernels['twice'] = Tensor('W', (16, 4))['kc'] <= D['kab'] * G['kabc']
    kernels['matrix'] = Tensor('M', (16, 3, 4))['kbc'] <= E['ka'] * G['kabc']
    # a type of their own
    single = dict(datatype=Datatype.F32)
    B, C = Tensor('B', (16, 9), **single), Tensor('C', (16, 3, 9), **single)
    kernels['single'] = Tensor('N', (16, 3), **single)['ka'] <= C['kaq'] * B['kq']
    # a window of a larger tensor, on either side
    L = Tensor('L', (16, 12))
    kernels['window'] = O['kp'] <= L['kq'].subslice('q', 2, 11) * T['kqp']
    kernels['intoWindow'] = L['kp'].subslice('p', 3, 12) <= A['kq'] * T['kqp']
    return kernels


def differing():
    """Patterns that differ from point to point: a GEMM for each of them, which
    has to leave alone what the others wrote, and nothing uninitialized."""
    kernels = {}
    S, O = Tensor('S', (16,)), Tensor('O', (16, 9))
    # points where nothing is left to multiply, in the pattern of one operand
    # or because those of the two do not meet
    one, other = np.ones((16, 5), dtype=bool), np.ones((16, 5), dtype=bool)
    one[3], one[7, 2:], other[7, :2] = False, False, False
    A, B = rotation(16, 'A', one), rotation(16, 'B', other)
    kernels['points'] = S['k'] <= A['kr'] * B['kr']
    kernels['pointsAdd'] = S['k'] <= S['k'] + A['kr'] * B['kr']
    # another block at every second point, so that the entries of the result differ
    spp = blocks(16)
    spp[::2, 6:, :] = spp[1::2, :6, :] = False
    X, T = Tensor('X', (16, 9)), rotation(16, spp=spp)
    kernels['blocks'] = O['kp'] <= X['kq'] * T['kqp']
    kernels['blocksAdd'] = O['kp'] <= O['kp'] + X['kq'] * T['kqp']
    # the first of the products that are summed has fewer entries than the next
    spp = np.ones((16, 3, 2, 4), dtype=bool)
    spp[:, 0, :, 1:] = spp[4, :, :, 2:] = spp[9, 0] = False
    C, D = rotation(16, 'C', np.ones((16, 2, 3), dtype=bool)), rotation(16, 'D', spp)
    kernels['sums'] = Tensor('W', (16, 4))['kc'] <= C['kba'] * D['kabc']
    # no point where anything is left
    E, F = rotation(16, 'E', one & (np.arange(5) < 2)), rotation(16, 'F', other & (np.arange(5) > 2))
    kernels['nothing'] = S['k'] <= E['kr'] * F['kr']
    return kernels


@pytest.mark.parametrize('arch', ['dhsw', 'sskx'])
@pytest.mark.parametrize('which', [everything, differing])
def test_the_kernels_give_what_the_plain_loops_give(run_unit_tests, which, arch):
    useArchitectureIdentifiedBy(arch)
    kernels = which()
    code = run_unit_tests(kernels, arch)
    for name in kernels:
        assert (loopsOverThePoints(body(code, name)) > 0) == (which is everything), name
