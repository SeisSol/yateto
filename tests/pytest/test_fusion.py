"""
Tests for the fusion of element-wise steps into one loop nest.

Most of what is worth testing is what fusion declines to do. A step that does
not walk an index space the others walk, or does not walk it under the same
guard, or needs what another iteration writes, or hands its work to someone
else, is left in a nest of its own -- and each of those is a way to generate
code that reads outside what an operand stores, that reads it too early, or
that runs a statement where it should not.
"""
from __future__ import annotations

import io
import contextlib
import pathlib
import re
import tempfile

import numpy as np
import pytest

import yateto.functions as yf
from yateto import Datatype, Generator, Scalar, Tensor, useArchitectureIdentifiedBy
from yateto.gemm_configuration import GeneratorCollection
from yateto.ir import fusion
from yateto.memory import CSCMemoryLayout

N = 6


def emit(statements, name='k'):
    """The generated kernel body for one kernel made of `statements`."""
    generator = Generator(useArchitectureIdentifiedBy('dhsw'))
    generator.add(name, statements)
    with tempfile.TemporaryDirectory() as out:
        with contextlib.redirect_stdout(io.StringIO()):
            generator.generate(out, gemm_cfg=GeneratorCollection([]))
        code = (pathlib.Path(out) / 'kernel.cpp').read_text()
    body = code[code.index(f'{name}::execute'):]
    return body[:body.index('\n  }\n')]


def buffered(body):
    """How much the kernel puts in memory for a later statement to read."""
    return body.count('_tmp')


def nests(body):
    return body.count('#pragma omp simd')


class TestFuses:
    def test_a_chain_over_one_index_space_becomes_one_nest(self):
        A = Tensor('A', (N, N))
        B = Tensor('B', (N, N))
        C = Tensor('C', (N, N))
        body = emit([C['ij'] <= yf.maximum(yf.sqrt(yf.add(A['ij'], B['ij'])), B['ij'])])
        assert nests(body) == 1
        assert buffered(body) == 0

    def test_a_scaling_is_a_step_like_any_other(self):
        """It is an element-wise multiplication seen from the control-flow
        graph, where it is an action's factor rather than a node. Leaving it
        out breaks a group wherever a kernel scales something mid-chain."""
        A = Tensor('A', (N, N))
        B = Tensor('B', (N, N))
        C = Tensor('C', (N, N))
        alpha = Scalar('alpha')
        body = emit([C['ij'] <= yf.add(alpha * A['ij'], yf.sqrt(B['ij']))])
        assert nests(body) == 1

    def test_an_intermediate_read_late_is_still_kept_in_a_register(self):
        """A chain is a tree, not a line: the first thing computed is often
        read by the last thing done. A group that stopped at the first result
        with a later reader would never grow past it."""
        A = Tensor('A', (N, N))
        B = Tensor('B', (N, N))
        C = Tensor('C', (N, N))
        body = emit([C['ij'] <= yf.where(yf.greater(yf.sqrt(B['ij']), B['ij']),
                                         yf.mul(A['ij'], B['ij']),
                                         A['ij'])])
        assert nests(body) == 1
        assert 'int8_t _buffer' not in body

    def test_statements_that_share_no_data_share_the_loop_all_the_same(self):
        A = Tensor('A', (N, N))
        B = Tensor('B', (N, N))
        C = Tensor('C', (N, N))
        D = Tensor('D', (N, N))
        body = emit([C['ij'] <= yf.sqrt(A['ij']), D['ij'] <= yf.abs(B['ij'])])
        assert nests(body) == 1


class TestPoints:
    """A value per point, and what all columns of a matrix make of it.

    The two walk different spaces and have the loop over the points in
    common, so that is the one they share. The columns are written out.
    """

    def test_a_value_per_point_goes_on_into_the_columns(self):
        a = Tensor('a', (N,))
        s = Tensor('s', (N,), temporary=True)
        B = Tensor('B', (N, N))
        C = Tensor('C', (N, N))
        body = emit([s['i'] <= yf.sqrt(a['i']), C['ij'] <= yf.mul(s['i'], B['ij'])])
        assert nests(body) == 1
        assert 'double const _v0 = std::sqrt(a[1*_i]);' in body
        assert f'C[1*_i + {N * (N - 1)}] = _v0 * B[1*_i + {N * (N - 1)}];' in body
        assert buffered(body) == 0 and 's[' not in body

    def test_columns_that_do_not_go_on_with_it_keep_their_loop(self):
        """Nothing is gained by writing them out."""
        a = Tensor('a', (N,))
        c = Tensor('c', (N,))
        B = Tensor('B', (N, N))
        C = Tensor('C', (N, N))
        body = emit([c['i'] <= yf.sqrt(a['i']), C['ij'] <= yf.abs(B['ij'])])
        assert nests(body) == 2

    def test_a_loop_does_not_get_longer_than_a_compiler_takes(self, monkeypatch):
        monkeypatch.setattr(fusion, 'MOST_ACCESSES', 2 * N + 4)
        a = Tensor('a', (N,))
        s = Tensor('s', (N,))
        B = Tensor('B', (N, N))
        C = Tensor('C', (N, N))
        D = Tensor('D', (N, N))
        # two accesses for the root and three for each column of a product
        statements = [s['i'] <= yf.sqrt(a['i']), C['ij'] <= yf.mul(s['i'], B['ij'])]
        assert nests(emit(statements)) == 2
        monkeypatch.setattr(fusion, 'MOST_ACCESSES', 3 * N + 2)
        assert nests(emit(statements)) == 1
        assert nests(emit(statements + [D['ij'] <= yf.mul(s['i'], C['ij'])])) == 2


class TestDeclines:
    def test_what_another_iteration_writes_ends_the_group(self):
        A = Tensor('A', (N, N))
        C = Tensor('C', (N, N))
        D = Tensor('D', (N, N))
        body = emit([C['ij'] <= yf.sqrt(A['ij']), D['ij'] <= yf.abs(C['ji'])])
        assert nests(body) == 2

    def test_what_another_iteration_reads_ends_the_group(self):
        A = Tensor('A', (N, N))
        B = Tensor('B', (N, N))
        C = Tensor('C', (N, N))
        body = emit([C['ij'] <= yf.abs(A['ji']), A['ij'] <= yf.sqrt(B['ij'])])
        assert nests(body) == 2

    def test_a_function_that_runs_entry_by_entry_stays_apart(self):
        """The compiler has no sine of several entries at once, and with one
        in it the whole loop would run entry by entry."""
        A = Tensor('A', (N, N))
        C = Tensor('C', (N, N))
        D = Tensor('D', (N, N))
        body = emit([C['ij'] <= yf.sqrt(A['ij']), D['ij'] <= yf.sin(C['ij'])])
        assert nests(body) == 2

    def test_a_different_index_space_ends_the_group(self):
        """Outer products grow the space step by step, so no two of them share
        a nest."""
        a = [Tensor(chr(ord('a') + k), (N,)) for k in range(4)]
        T = Tensor('T', (N,) * 4)
        body = emit([T['abcd'] <= a[0]['a'] * a[1]['b'] * a[2]['c'] * a[3]['d']])
        assert buffered(body) > 0

    def test_a_broadcast_operand_is_read_over_the_axes_it_has(self):
        """It is addressed over fewer axes than the nest walks, which is what
        a broadcast is and no reason to walk the space twice."""
        A = Tensor('A', (N, N))
        B = Tensor('B', (N, N))
        v = Tensor('v', (N,))
        C = Tensor('C', (N, N))
        body = emit([C['ij'] <= yf.add(yf.mul(A['ij'], v['i']), B['ij'])])
        assert nests(body) == 1
        assert buffered(body) == 0

    def test_a_sparse_operand_ends_the_group(self):
        """A sparse operand is written out entry by entry, not looped over."""
        pattern = np.zeros((N, N), dtype=bool)
        pattern[0, 0] = pattern[1, 1] = pattern[3, 2] = True
        P = Tensor('P', (N, N), spp=pattern)
        P.setMemoryLayout(CSCMemoryLayout)
        Q = Tensor('Q', (N, N), spp=pattern)
        Q.setMemoryLayout(CSCMemoryLayout)
        R = Tensor('R', (N, N))
        body = emit([R['ij'] <= yf.add(yf.maximum(P['ij'], Q['ij']), P['ij'])])
        assert buffered(body) > 0

    def test_a_different_guard_ends_the_group(self):
        """Two statements that do not run together may not share a nest."""
        A = Tensor('A', (N, N))
        C = Tensor('C', (N, N))
        flag = Tensor('flag', (), datatype=Datatype.BOOL)
        body = emit([yf.assignIf(flag[''], C['ij'], yf.sqrt(A['ij'])),
                     C['ij'] <= yf.add(A['ij'], A['ij'])])
        assert nests(body) == 2

    def test_an_operand_with_fewer_entries_splits_the_nest(self):
        """Every operand is read over the range of its nest. Where one has
        fewer entries than the others, the statement runs over the blocks on
        which it has all of them or none, and is a zero in the latter."""
        narrow = np.zeros((N, N), dtype=bool)
        narrow[1:3, 1:3] = True
        A = Tensor('A', (N, N))
        B = Tensor('B', (N, N), spp=narrow)
        C = Tensor('C', (N, N))
        body = emit([C['ij'] <= yf.maximum(yf.sqrt(A['ij']), B['ij'])])
        assert body.count('B[') == 1
        assert ', 0.0)' in body


class TestStaysCorrect:
    def test_the_factor_of_a_fused_scaling_reaches_the_signature(self):
        """It moves out of the action and into the step, and the kernel's
        scalars are collected from the action."""
        A = Tensor('A', (N, N))
        B = Tensor('B', (N, N))
        C = Tensor('C', (N, N))
        mean = Scalar('mean')
        body = emit([C['ij'] <= yf.add(mean * A['ij'], yf.sqrt(B['ij']))])
        assert 'mean' in body

    def test_a_guard_reads_the_temporary_it_is_decided_on(self):
        """No loop loads it, so by the loops alone nobody would need it, and
        its storage would be free for others before the last guard."""
        A, B, C, D, E = (Tensor(name, (N, N)) for name in 'ABCDE')
        flag = Tensor('flag', (), datatype=Datatype.BOOL, temporary=True)
        S = Tensor('S', (N, N), temporary=True)
        body = emit([flag[''] <= yf.any(yf.greater(A['ij'], B['ij']), 'ij'),
                     yf.assignIf(flag[''], C['ij'], yf.sqrt(A['ij'])),
                     S['ij'] <= A['ik'] * B['kj'],
                     D['ij'] <= S['ik'] * B['kj'],
                     yf.assignIf(flag[''], E['ij'], yf.sqrt(B['ij']))])
        storage = dict(re.findall(r'(\w+) = reinterpret_cast<\w+\*>\((\w+)\);', body))
        assert re.search(r'flag\[0\] = ', body)
        assert storage['flag'] != storage['S']


class TestReductionStep:
    """A reduction walks an axis of its own inside the nest.

    Only one that survives to the control-flow graph: a sum over a product is
    folded into a contraction long before, and reaches the GEMM backends
    instead. What is left is every other ring -- max, min, any, all, prod --
    and sums over something that is not a product.
    """

    def test_a_reduction_and_what_reads_it_share_a_nest(self):
        A = Tensor('A', (N, N))
        B = Tensor('B', (N, N))
        C = Tensor('C', (N,))
        body = emit([C['i'] <= yf.sqrt(yf.max(yf.mul(A['ij'], B['ij']), 'j'))])
        # the product walks a space of its own; the fold and the square root
        # reading it walk one together, so the consumer costs no nest
        assert nests(body) == 2
        assert 'yateto::max' in body and 'std::sqrt' in body

    def test_what_a_fold_computes_reaches_its_reader_as_a_value(self):
        """The fold and the store stand in the body of the nest, so what the
        store puts there the next statement has in hand already."""
        A = Tensor('A', (N, N))
        B = Tensor('B', (N, N))
        C = Tensor('C', (N,))
        body = emit([C['i'] <= yf.sqrt(yf.max(yf.mul(A['ij'], B['ij']), 'j'))])
        assert 'std::sqrt(_acc)' in body
        # `_tmp0` holds the product; nothing stands between fold and root
        assert '_tmp1' not in body

    def test_two_folds_in_one_nest_keep_their_accumulators_apart(self):
        A = Tensor('A', (N, N))
        B = Tensor('B', (N, N))
        C = Tensor('C', (N,))
        D = Tensor('D', (N,))
        body = emit([C['i'] <= yf.max(A['ij'], 'j'), D['i'] <= yf.min(B['ij'], 'j')])
        assert nests(body) == 1
        assert 'double _acc =' in body and 'double _acc1 =' in body

    def test_the_accumulator_starts_at_the_ring_s_neutral_element(self):
        A = Tensor('A', (N, N))
        C = Tensor('C', (N,))
        body = emit([C['i'] <= yf.sqrt(yf.max(A['ij'], 'j'))])
        assert 'infinity()' in body

    def test_a_reduction_whose_result_walks_another_space_stays_apart(self):
        """Its operand has one axis more than the nest; a step that walks a
        different space is a nest of its own."""
        A = Tensor('A', (N, N))
        B = Tensor('B', (N, N))
        C = Tensor('C', (N,))
        body = emit([C['i'] <= yf.max(yf.mul(A['ij'], B['ij']), 'j')])
        # the product is its own nest, the reduction another
        assert body.count('#pragma omp simd') == 2
