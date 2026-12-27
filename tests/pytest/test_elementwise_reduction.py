"""Elementwise and Reduction: index deduction, broadcasting, and agreement
between the Python evaluation and the generated C++."""

import os
import re
import tempfile

import numpy as np
import pytest

from yateto import Generator, GeneratorCollection, Tensor
from yateto.arch import useArchitectureIdentifiedBy
from yateto.ast.cost import BoundingBoxCostEstimator
from yateto.ast.transformer import DeduceIndices, EquivalentSparsityPattern
from yateto.ast.visitor import ComputeConstantExpression
from yateto.generator import Kernel
from yateto.type import Datatype

import yateto.functions as yf

N = 6


@pytest.fixture
def arch():
    return useArchitectureIdentifiedBy('dhsw')


def constants(**arrays):
    return {name: Tensor(name, values.shape, values) for name, values in arrays.items()}


def deduce(expression, outIndices, outShape):
    """Deduce indices the way a kernel does: through an assignment."""
    result = Tensor('result', outShape)
    assignment = result[outIndices] <= expression
    DeduceIndices().visit(assignment)
    return assignment


def deduced(expression, outIndices, outShape):
    return deduce(expression, outIndices, outShape).rightTerm()


def evaluate(expression, outIndices, outShape):
    assignment = deduce(expression, outIndices, outShape)
    EquivalentSparsityPattern().visit(assignment)
    return ComputeConstantExpression().visit(assignment.rightTerm())


class TestIndexDeduction:
    def test_matching_indices_are_kept(self):
        A = Tensor('A', (N, N)); B = Tensor('B', (N, N))
        node = deduced(yf.maximum(A['ij'], B['ij']), 'ij', (N, N))
        assert str(node.indices) == 'ij'

    def test_operands_may_be_permuted(self):
        A = Tensor('A', (N, N)); B = Tensor('B', (N, N))
        node = deduced(yf.maximum(A['ij'], B['ji']), 'ij', (N, N))
        assert set(str(node.indices)) == {'i', 'j'}

    def test_a_shorter_operand_broadcasts(self):
        A = Tensor('A', (N, N)); v = Tensor('v', (N,))
        node = deduced(yf.mul(A['ij'], v['j']), 'ij', (N, N))
        assert set(str(node.indices)) == {'i', 'j'}

    def test_mismatching_index_sizes_are_rejected(self):
        A = Tensor('A', (N, N)); B = Tensor('B', (N, N + 1))
        with pytest.raises((ValueError, AssertionError)):
            deduced(yf.maximum(A['ij'], B['ij']), 'ij', (N, N))

    def test_a_reduction_drops_its_index(self):
        A = Tensor('A', (N, N))
        node = deduced(yf.sum(A['ij'], 'j'), 'i', (N,))
        assert str(node.indices) == 'i'

    def test_reducing_every_index_gives_a_scalar(self):
        A = Tensor('A', (N, N))
        node = deduced(yf.sum(A['ij'], 'ij'), '', ())
        assert len(node.indices) == 0

    def test_a_reduction_over_a_composite_term(self):
        A = Tensor('A', (N, N)); v = Tensor('v', (N,))
        node = deduced(yf.sum(yf.mul(A['ij'], v['j']), 'j'), 'i', (N,))
        assert str(node.indices) == 'i'

    def test_arity_is_enforced(self):
        A = Tensor('A', (N, N))
        from yateto.ast.node import Elementwise
        from yateto import ops
        with pytest.raises(ValueError):
            Elementwise(ops.Sqrt(), A['ij'], A['ij'])


class TestConstantEvaluation:
    """The Python evaluation is the reference the generated code is tested against."""

    def test_unary(self):
        values = np.abs(np.random.default_rng(0).random((N, N))) + 0.5
        t = constants(A=values)
        assert np.allclose(evaluate(yf.sqrt(t['A']['ij']), 'ij', (N, N)), np.sqrt(values))

    def test_binary(self):
        rng = np.random.default_rng(1)
        a, b = rng.random((N, N)), rng.random((N, N))
        t = constants(A=a, B=b)
        assert np.allclose(evaluate(yf.minimum(t['A']['ij'], t['B']['ij']), 'ij', (N, N)),
                           np.minimum(a, b))

    def test_a_permuted_operand_is_aligned(self):
        rng = np.random.default_rng(2)
        a, b = rng.random((N, N)), rng.random((N, N))
        t = constants(A=a, B=b)
        assert np.allclose(evaluate(yf.minimum(t['A']['ij'], t['B']['ji']), 'ij', (N, N)),
                           np.minimum(a, b.T))

    def test_reduction_sum(self):
        values = np.random.default_rng(3).random((N, N))
        t = constants(A=values)
        assert np.allclose(evaluate(yf.sum(t['A']['ij'], 'j'), 'i', (N,)), values.sum(axis=1))

    def test_reduction_min(self):
        values = np.random.default_rng(4).random((N, N))
        t = constants(A=values)
        assert np.allclose(evaluate(yf.min(t['A']['ij'], 'j'), 'i', (N,)), values.min(axis=1))

    def test_nested_reduction(self):
        values = np.random.default_rng(5).random((N, N))
        t = constants(A=values)
        assert np.allclose(evaluate(yf.sum(t['A']['ij'], 'ij'), '', ()), values.sum())


class TestGeneratedCode:
    @staticmethod
    def emit(arch, statements):
        generator = Generator(arch)
        for i, statement in enumerate(statements):
            generator.add(f'k{i}', statement)
        with tempfile.TemporaryDirectory() as out:
            generator.generate(out, gemm_cfg=GeneratorCollection([]))
            return open(os.path.join(out, 'kernel.cpp')).read()

    def test_every_loop_variable_used_is_declared(self, arch):
        A = Tensor('A', (N, N)); v = Tensor('v', (N,)); out = Tensor('out', (N, N))
        scalar = Tensor('scalar', ())
        code = self.emit(arch, [
            out['ij'] <= yf.mul(A['ij'], v['j']),
            scalar[''] <= yf.sum(A['ij'], 'ij'),
            scalar[''] <= yf.min(A['ij'], 'ij'),
        ])
        declared = set(re.findall(r'for \(int (\w+) =', code))
        used = set(re.findall(r'\[[^\]]*?(\b_[a-z]\b)', code))
        assert used <= declared, f'undeclared: {used - declared}'

    def test_several_reductions_do_not_clash(self, arch):
        A = Tensor('A', (N, N)); s1 = Tensor('s1', ()); s2 = Tensor('s2', ())
        # two rank-0 reductions share one enclosing scope
        code = self.emit(arch, [[
            s1[''] <= yf.sum(A['ij'], 'ij'),
            s2[''] <= yf.max(A['ij'], 'ij'),
        ]])
        body = code[code.index('k0::execute'):]
        body = body[:body.index('\n  }\n')]
        for line in body.split('\n'):
            assert not re.match(r'^\s{4}\w+ _acc =', line), \
                'an accumulator escaped into the shared scope'

    def test_a_broadcast_operand_uses_its_own_indices(self, arch):
        A = Tensor('A', (N, N)); v = Tensor('v', (N,)); out = Tensor('out', (N, N))
        code = self.emit(arch, [out['ij'] <= yf.mul(A['ij'], v['j'])])
        assert re.search(r'v\[1\*_[a-z]\]', code), 'the vector should be indexed once'

    def test_integer_kernels_do_not_get_floating_point_literals(self, arch):
        AI = Tensor('AI', (N, N), datatype=Datatype.I32)
        BI = Tensor('BI', (N, N), datatype=Datatype.I32)
        code = self.emit(arch, [AI['ij'] <= -BI['ij']])
        body = code[code.index('k0::execute'):]
        body = body[:body.index('\n  }\n')]
        assert '-1.0 *' not in body

    def test_a_bitwise_and_reduction_starts_from_all_ones(self, arch):
        AI = Tensor('AI', (N, N), datatype=Datatype.I32)
        s = Tensor('s', (), datatype=Datatype.I32)
        code = self.emit(arch, [s[''] <= yf.all(AI['ij'], 'ij')])
        # 1 would clear every bit but the lowest
        assert re.search(r'_acc = static_cast<int32_t>\(-1LL\)', code)

    def test_a_float_min_reduction_starts_from_infinity(self, arch):
        A = Tensor('A', (N, N)); s = Tensor('s', ())
        code = self.emit(arch, [s[''] <= yf.min(A['ij'], 'ij')])
        assert 'std::numeric_limits<double>::infinity()' in code


class TestLiteralOperands:
    """A literal counts as what it is written against, as a Python number next to an array does in
    NumPy, and as an entry of any other tensor where it is written against nothing."""

    @pytest.mark.parametrize('expression, expected', [
        (lambda A, B, I: yf.where(yf.greater(A, B), 2.5, -0.5), Datatype.F64),
        (lambda A, B, I: yf.where(yf.greater(A, B), 1, 0), Datatype.F64),
        (lambda A, B, I: yf.where(yf.greater(A, B), True, False), Datatype.BOOL),
        (lambda A, B, I: yf.where(yf.greater(A, 0.0), I, 0), Datatype.I32),
        (lambda A, B, I: yf.add(yf.greater(A, B), 1.0), Datatype.F64),
        (lambda A, B, I: yf.mul(I, 2), Datatype.I32),
        (lambda A, B, I: yf.mul(I, 2.0), Datatype.I32),
        (lambda A, B, I: yf.add(I, 0.5), Datatype.F64),
        (lambda A, B, I: yf.minimum(I, float('inf')), Datatype.F64),
    ])
    def test_the_datatype_is_that_of_what_it_is_written_against(self, arch, expression, expected):
        A = Tensor('A', (N, N)); B = Tensor('B', (N, N)); out = Tensor('out', (N, N))
        I = Tensor('I', (N, N), datatype=Datatype.I32)
        kernel = Kernel('k', out['ij'] <= expression(A['ij'], B['ij'], I['ij']))
        kernel.prepareUntilUnitTest(arch)
        assert kernel.ast[0][1].datatype == expected
        kernel.prepareUntilCodeGen(BoundingBoxCostEstimator, False)
        assert kernel.ast[0][1].datatype == expected

    def test_a_choice_between_two_literals_is_a_factor(self, arch):
        A = Tensor('A', (N, N)); B = Tensor('B', (N, N)); out = Tensor('out', (N, N))
        kernel = Kernel('k', out['ij'] <= yf.mul(A['ij'], yf.where(yf.greater(A['ij'], B['ij']), 2.5, -0.5)))
        kernel.prepareUntilUnitTest(arch)
        kernel.prepareUntilCodeGen(BoundingBoxCostEstimator, False)
        factor = kernel.ast[0][1][1]
        assert factor.datatype == Datatype.F64


class TestFlopCounts:
    def test_a_reduction_counts_its_additions(self, arch):
        A = Tensor('A', (N, N)); s = Tensor('s', ())
        kernel = Kernel('k', s[''] <= yf.sum(A['ij'], 'ij'))
        kernel.prepareUntilUnitTest(arch)
        kernel.prepareUntilCodeGen(BoundingBoxCostEstimator)
        assert kernel.nonZeroFlops > 0

    def test_an_elementwise_counts_its_entries(self, arch):
        A = Tensor('A', (N, N)); out = Tensor('out', (N, N))
        kernel = Kernel('k', out['ij'] <= yf.sqrt(A['ij']))
        kernel.prepareUntilUnitTest(arch)
        kernel.prepareUntilCodeGen(BoundingBoxCostEstimator)
        assert kernel.nonZeroFlops == N * N


class TestSparseOperands:
    """An element-wise operation on a sparse operand is written out entry by
    entry, with a literal zero where the operand has no entry."""

    def test_a_sparse_operand_is_unrolled_with_zeros(self, tmp_path):
        import numpy as np
        from yateto import Tensor, Generator, useArchitectureIdentifiedBy
        from yateto.gemm_configuration import GeneratorCollection
        from yateto.memory import CSCMemoryLayout
        import yateto.functions as yf

        left = np.zeros((4, 4), dtype=bool)
        left[0, 0] = left[1, 1] = True
        right = np.zeros((4, 4), dtype=bool)
        right[0, 0] = right[3, 1] = True

        A = Tensor('A', (4, 4), spp=left)
        A.setMemoryLayout(CSCMemoryLayout)
        B = Tensor('B', (4, 4), spp=right)
        B.setMemoryLayout(CSCMemoryLayout)
        C = Tensor('C', (4, 4))

        arch = useArchitectureIdentifiedBy('dhsw')
        generator = Generator(arch)
        generator.add('sum', C['ij'] <= yf.add(A['ij'], B['ij']))
        generator.generate(str(tmp_path), gemm_cfg=GeneratorCollection([]))

        kernel = (tmp_path / 'kernel.cpp').read_text()
        # the union of the two patterns is written, and B contributes a literal
        # zero where it has no entry of its own
        assert 'C[0] = A[0] + B[0];' in kernel
        assert 'C[5] = A[1] + 0.0;' in kernel
        assert 'C[7] = 0.0 + B[1];' in kernel


class TestNarrowOperands:
    """A constant with zeros in it patterns narrower than the axis it sits on,
    and so does anything computed from it. Past its own end such an operand has
    no value stored, so the range is split and the structural zero goes into
    the expression as a literal."""

    TRACE = np.array([1.0, 1.0, 1.0, 0.0, 0.0, 0.0])

    def emit(self, arch, statement, tmp_path):
        generator = Generator(arch)
        generator.add('k', statement)
        generator.generate(str(tmp_path), gemm_cfg=GeneratorCollection([]))
        return (tmp_path / 'kernel.cpp').read_text()

    def test_a_summand_stopping_early_is_read_as_zero(self, arch, tmp_path):
        trace = Tensor('trace', (6,), self.TRACE)
        v = Tensor('v', (N,))
        A = Tensor('A', (N, 6))
        out = Tensor('out', (N, 6))
        code = self.emit(arch, out['ic'] <= yf.add(yf.mul(v['i'], trace['c']), A['ic']),
                         tmp_path)
        assert 'for (int _c = 0; _c < 3; ++_c)' in code
        assert 'for (int _c = 3; _c < 6; ++_c)' in code
        assert '= 0.0 + A[' in code

    def test_a_broadcast_summand_covers_the_whole_axis(self, arch, tmp_path):
        trace = Tensor('trace', (6,), self.TRACE)
        v = Tensor('v', (N,))
        out = Tensor('out', (N, 6))
        code = self.emit(arch, out['ic'] <= yf.add(v['i'], trace['c']), tmp_path)
        # the other summand is non-zero throughout, so the tail is computed and
        # not left to a memset
        assert 'out[1*_i + 6*_c] = v[1*_i] + 0.0;' in code
        assert 'memset(out' not in code

    def test_a_function_of_zero_is_computed_in_the_tail(self, arch, tmp_path):
        trace = Tensor('trace', (6,), self.TRACE)
        out = Tensor('out', (6,))
        code = self.emit(arch, out['c'] <= yf.exp(trace['c']), tmp_path)
        assert 'std::exp(0.0)' in code

    def test_a_product_stops_where_a_factor_does(self, arch, tmp_path):
        trace = Tensor('trace', (6,), self.TRACE)
        v = Tensor('v', (N,))
        out = Tensor('out', (N, 6))
        code = self.emit(arch, out['ic'] <= yf.mul(v['i'], trace['c']), tmp_path)
        # nothing to compute past the factor's end, so the tail is a memset
        assert 'for (int _c = 3; _c < 6; ++_c)' not in code
        assert 'memset(out' in code

    def test_an_index_letter_carrying_two_extents_is_still_an_error(self, arch, tmp_path):
        # the narrower bounds above are a matter of sparsity; an index letter
        # used for two different axes is caught while the indices are deduced
        wide = Tensor('wide', (N, 11))
        narrow = Tensor('narrow', (N, 6))
        out = Tensor('out', (N, 11))
        with pytest.raises(Exception, match='Index merge failed'):
            self.emit(arch, out['ic'] <= yf.add(wide['ic'], narrow['ic']), tmp_path)


    def test_a_product_with_something_that_goes_on_beyond_it(self, arch, tmp_path):
        """What the other factor has there is multiplied by a zero."""
        pattern = np.zeros((N, N), dtype=bool)
        pattern[1:4, :2] = True
        P, B, C = Tensor('P', (N, N), spp=pattern), Tensor('B', (N, N)), Tensor('C', (N, N))
        code = self.emit(arch, C['ij'] <= yf.mul(P['ij'], yf.abs(B['ij'])), tmp_path)
        assert re.search(r'for \(int _j = 0; _j < 2; \+\+_j\) \{\s*for \(int _i = 1; _i < 4; \+\+_i\) \{[^{}]*C\[', code)

    def test_a_fold_takes_the_zeros_beyond_its_operand_into_account(self, run_unit_tests):
        """The largest of some negative numbers and a zero is the zero."""
        pattern = np.zeros((N, N), dtype=bool)
        pattern[1:4, :2] = True
        P, A, u = Tensor('P', (N, N), spp=pattern), Tensor('A', (N, N)), Tensor('u', (N,))
        kernels = {}
        for name, fold in {'max': yf.max, 'min': yf.min, 'prod': yf.prod, 'sum': yf.sum}.items():
            kernels[name] = u['i'] <= fold(P['ij'], 'j')
            kernels[f'{name}Negative'] = u['i'] <= fold(-1.0 * yf.abs(P['ij']), 'j')
            kernels[f'{name}Added'] = u['i'] <= u['i'] + fold(P['ij'], 'j')
            kernels[f'{name}Whole'] = u['i'] <= u['i'] + fold(A['ij'], 'j')
        code = run_unit_tests(kernels)
        assert 'yateto::max<double>(_acc, 0.0)' in code and 'u[1*_i] = _acc * 0.0;' in code


class TestZeroScale:
    """A zero scale factor is a zero fill, and nothing at all where the result
    is accumulated into."""

    def emit(self, arch, statement, tmp_path):
        generator = Generator(arch)
        generator.add('k', statement)
        generator.generate(str(tmp_path), gemm_cfg=GeneratorCollection([]))
        return (tmp_path / 'kernel.cpp').read_text()

    def test_scaling_by_zero_fills_with_zero(self, arch, tmp_path):
        A = Tensor('A', (N, N))
        out = Tensor('out', (N, N))
        code = self.emit(arch, out['ij'] <= 0.0 * A['ij'], tmp_path)
        assert 'memset(out' in code
        assert 'A[' not in code[code.index('k::execute'):]

    def test_accumulating_a_zero_scale_is_nothing(self, arch, tmp_path):
        A = Tensor('A', (N, N))
        B = Tensor('B', (N, N))
        out = Tensor('out', (N, N))
        code = self.emit(arch, [out['ij'] <= B['ij'], out['ij'] <= out['ij'] + 0.0 * A['ij']],
                         tmp_path)
        body = code[code.index('k::execute'):]
        assert 'A[' not in body

    def test_a_zero_scale_inside_an_operation_stays_a_zero_operand(self, arch, tmp_path):
        A = Tensor('A', (N, N))
        B = Tensor('B', (N, N))
        out = Tensor('out', (N, N))
        code = self.emit(arch, out['ij'] <= yf.maximum(B['ij'], 0.0 * A['ij']), tmp_path)
        body = code[code.index('k::execute'):]
        # max(b, 0) is not b: the operand is gone, the operation is not
        assert 'yateto::max<double>(' in body
        assert ', 0.0)' in body
        assert 'A[' not in body


class TestSlicedOperandsOfASparseProduct:
    """A product with a sparse factor narrows its other operands to the
    factor's pattern, and a sliced operand has to keep that narrowing through
    the passes after it. Recomputed from the tensor under the slice, it was
    the whole window again: wider than the result, which the element-wise
    generator refuses."""

    def emit(self, arch, statement, tmp_path):
        generator = Generator(arch)
        generator.add('k', statement)
        generator.generate(str(tmp_path), gemm_cfg=GeneratorCollection([]))
        return (tmp_path / 'kernel.cpp').read_text()

    @pytest.fixture
    def tensors(self):
        table = np.zeros((N, N))
        table[1, 2] = -1.0
        table[4, 3] = 2.0
        return Tensor('T', (N, N), table), Tensor('Q', (N, N)), Tensor('P', (N, N))

    def test_a_sliced_dense_operand_is_narrowed_with_the_product(self, arch, tmp_path,
                                                                 tensors):
        T, Q, P = tensors
        code = self.emit(arch, P['kc'].subslice('c', 3, 5)
                         <= T['kc'].subslice('c', 2, 4) * Q['kc'].subslice('c', 3, 5), tmp_path)
        body = code[code.index('k::execute'):]
        # the product is non-zero in rows 1..4 of the window only
        assert re.search(r'for \(int _k = 1; _k < 5; \+\+_k\)', body)

    def test_the_narrowing_holds_for_the_eqspp_of_the_slice(self, arch, tensors):
        from yateto.ast.indices import BoundingBox
        from yateto.ast.node import SliceView
        T, Q, P = tensors
        kernel = Kernel('k', P['kc'].subslice('c', 3, 5)
                        <= T['kc'].subslice('c', 2, 4) * Q['kc'].subslice('c', 3, 5))
        kernel.prepareUntilUnitTest(arch)
        kernel.prepareUntilCodeGen(BoundingBoxCostEstimator)

        def slices(node):
            if isinstance(node, SliceView) and node.term().name() == 'Q':
                yield node
            for child in node:
                yield from slices(child)

        (view,) = list(slices(kernel.ast[0]))
        # T's two non-zeros in the window are in rows 1 and 4
        assert str(BoundingBox.fromSpp(view.eqspp())) == 'BoundingBox(Range(1, 5), Range(0, 2))'

    @pytest.mark.parametrize('columns', [3, 4, 5])
    def test_a_window_of_the_last_axis_leads_its_products(self, arch, tmp_path, columns):
        """The indices of a product are sorted, upper case first: the window of
        one column leads it. As wide as a vector, the axis under the window
        lets the product have an aligned stride there, and the order of the
        result turns it, by a cyclic permutation."""
        Q, R = (Tensor(name, (3, 3, columns)) for name in 'QR')
        n = Tensor('n', ())

        def column(i):
            return Q['stV'].subselect('V', i)

        code = self.emit(arch, R['stV'].subselect('V', 1)
                         <= column(1) - 2.0 * n[''] * (n[''] * column(1) + n[''] * column(2)),
                         tmp_path)
        body = code[code.index('k::execute'):]
        # Q and R have 3 rows and 3 columns in front of the axis of the window
        assert re.search(r'\bQ\[', body) and re.search(r'\bR\[', body)
