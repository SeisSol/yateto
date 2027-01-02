"""The products that go to PSpaMM where it says that it takes more of them.

With --capabilities, a PSpaMM can say that it takes any number of rows and
operands that lie anywhere in memory on all of its architectures, that it takes
a transposed B, and in which precisions it has kernels. Of one that does not
say so, yateto asks what it asked before: whole vectors of aligned operands on
hosts without masks, and no transposed operand. The loops of a tiny product,
which there are more of then, stay with the compiler.
"""
from __future__ import annotations

import re
import shutil

import numpy as np
import pytest

from yateto import Generator, GlobalRoutineCache, Tensor, useArchitectureIdentifiedBy
from yateto.codegen.gemm import gemmgen
from yateto.gemm_configuration import DENSE, GeneratorCollection, PSpaMM, Sparsity
from yateto.memory import CSCMemoryLayout
from yateto.type import Datatype

#: hosts of all kinds of vectors that PSpaMM knows
HOSTS = ['hsw', 'rome', 'avx2-128', 'skx', 'avx10-256', 'neon', 'apple-m1', 'sve256', 'a64fx', 'rvv256', 'lsx', 'lasx']

#: those of them on which it has always taken any rows of dense operands
MASKS = ['skx', 'avx10-256', 'sve256', 'a64fx']

#: what a PSpaMM says that takes more
SAYS = {
    'anyrows': True,
    'btranspose': True,
    'precisions': {'hsw': ['d', 's'], 'knl': ['d', 's', 'h', 'bf16'], 'skx': ['d', 's', 'h', 'bf16'],
                   'arm': ['d', 's', 'h'], 'arm_sve': ['d', 's', 'h', 'bf16'], 'rvv': ['d', 's', 'h', 'bf16'],
                   'lsx': ['d', 's'], 'lasx': ['d', 's']},
}


@pytest.fixture
def takes(monkeypatch):
    """Whether PSpaMM is asked for a product with `rows` rows on a host, if it says that it has `capabilities`."""
    def asked(host, capabilities, rows=8, sparseA=DENSE, sparseB=DENSE, transA=False, transB=False, aligned=False,
              datatype=Datatype.F64, columns=5, inner=9):
        monkeypatch.setattr(PSpaMM, 'capabilities', lambda self: capabilities)
        pspamm = PSpaMM(useArchitectureIdentifiedBy('d' + host))
        return pspamm.supported(rows, columns, inner, sparseA, sparseB, transA, transB, 1.0, 0.0, aligned, aligned,
                                datatype, datatype, datatype, 'cpu')
    return asked


class TestWhatPSpaMMIsAskedFor:
    @pytest.mark.parametrize('host', HOSTS)
    def test_any_rows_of_operands_that_lie_anywhere(self, takes, host):
        assert all(takes(host, SAYS, rows) for rows in range(1, 18))
        assert all(takes(host, {}, rows) for rows in range(1, 18)) == (host in MASKS)

    @pytest.mark.parametrize('host', HOSTS)
    def test_a_transposed_B(self, takes, host):
        sparse = Sparsity((1, 1))
        for sparseB in (DENSE, sparse):
            assert takes(host, SAYS, sparseB=sparseB, transB=True, aligned=True)
            assert not takes(host, {'anyrows': True}, sparseB=sparseB, transB=True, aligned=True)
            assert not takes(host, {}, sparseB=sparseB, transB=True, aligned=True)

    @pytest.mark.parametrize('host', HOSTS)
    def test_no_transposed_A(self, takes, host):
        assert not takes(host, SAYS, transA=True)

    @pytest.mark.parametrize('host, block', [('hsw', 2), ('skx', 8), ('neon', 2), ('sve256', 4), ('rvv256', 4)])
    def test_whole_vectors_of_a_sparse_A_that_it_reads(self, takes, host, block):
        for rows in (block, 2 * block, 2 * block + 1):
            assert takes(host, SAYS, rows, sparseA=Sparsity((block, 1)), aligned=True)
            assert not takes(host, SAYS, rows, sparseA=Sparsity((block // 2, 1)), aligned=True)

    @pytest.mark.parametrize('host, datatype, kernels', [
        ('hsw', Datatype.F16, False), ('hsw', Datatype.BF16, False), ('hsw', Datatype.F32, True),
        ('avx2-128', Datatype.F16, False), ('lasx', Datatype.F16, False),
        ('neon', Datatype.F16, True), ('neon', Datatype.BF16, False),
        ('skx', Datatype.BF16, True), ('avx10-256', Datatype.F16, True),
        ('sve256', Datatype.BF16, True), ('rvv256', Datatype.F16, True),
        ('skx', Datatype.I16, False), ('skx', Datatype.F128, False),
    ])
    def test_the_precisions_it_has_kernels_in(self, takes, host, datatype, kernels):
        assert takes(host, SAYS, 16, datatype=datatype) == kernels

    @pytest.mark.parametrize('datatype', [Datatype.F16, Datatype.BF16, Datatype.F32, Datatype.F64])
    def test_all_precisions_where_it_does_not_say(self, takes, datatype):
        assert takes('hsw', {}, 16, datatype=datatype, aligned=True)
        assert takes('skx', {}, 16, datatype=datatype, aligned=True)

    @pytest.mark.parametrize('host, register', [
        ('skx', 64), ('avx10-256', 32), ('rome', 32), ('avx2-128', 16), ('neon', 16), ('sve256', 32), ('lasx', 32),
    ])
    @pytest.mark.parametrize('datatype', [Datatype.F32, Datatype.F64])
    def test_no_tiny_product(self, takes, host, register, datatype):
        def asked(rows, columns, inner):
            return takes(host, {'anyrows': True}, rows, datatype=datatype, columns=columns, inner=inner)

        one = register // datatype.size()
        # columns that fill one register, or a half of it
        for rows in {one, one // 2, 1}:
            assert not asked(rows, 9, 4) and not asked(rows, 36, 1)
            assert asked(rows, 37, 1) and asked(rows, 5, 8)
        # that leave some of a register, or take more than one
        for rows in {3, one + 1, 2 * one, 10 * one}:
            assert not asked(rows, 2, 3) and not asked(rows, 1, 1)
            assert asked(rows, 7, 1) and asked(rows, 9, 4)
        assert asked(10 * one + 1, 1, 1)

    def test_a_tiny_product_where_it_does_not_say(self, takes):
        """The code for an older PSpaMM stays what it was."""
        assert takes('skx', {}, 1, columns=1, inner=1)
        assert takes('rome', {}, 2, columns=1, inner=1, aligned=True)

    def test_a_tiny_product_if_that_is_what_the_user_wants(self, takes, monkeypatch):
        monkeypatch.setattr(PSpaMM, 'tiny', lambda self, *product: False)
        assert takes('rome', SAYS, 1, columns=1, inner=1)


def sparse(name, shape, values=False):
    """A column has as many entries as its number, or as there are rows."""
    spp = np.zeros(shape, dtype=float if values else bool)
    for column in range(shape[1]):
        for i in range(min(column, shape[0])):
            row = (column + i) % shape[0]
            spp[row, column] = 0.3 + row + 2 * column if values else True
    return Tensor(name, shape, spp, memoryLayoutClass=CSCMemoryLayout)


def products():
    """Products with 1 to 9 rows, of operands that the layouts do not align."""
    found = {}
    B, turnedB = Tensor('B', (5, 3)), Tensor('BT', (3, 5))
    sparseB, turnedSparseB, longB = sparse('S', (5, 3)), sparse('ST', (3, 5)), sparse('L', (7, 5))
    for rows in range(1, 10):
        A, C = Tensor(f'A{rows}', (rows, 5)), Tensor(f'C{rows}', (rows, 3))
        more, wide = Tensor(f'M{rows}', (rows + 4, 5)), Tensor(f'W{rows}', (rows + 4, 3))
        found |= {
            f'dense{rows}': C['ij'] <= A['ik'] * B['kj'],
            f'turned{rows}': C['ij'] <= A['ik'] * turnedB['jk'],
            f'sparse{rows}': C['ij'] <= A['ik'] * sparseB['kj'],
            f'turnedSparse{rows}': C['ij'] <= C['ij'] + A['ik'] * turnedSparseB['jk'],
            # the values of the left operand are built in
            f'both{rows}': C['ij'] <= sparse(f'V{rows}', (rows, 5), True)['ik'] * turnedSparseB['jk'],
            # the pattern has entries below the rows that are multiplied
            f'part{rows}': C['ij'] <= A['ik'] * longB['jk'].subslice('j', 0, 3),
            # nothing else of the columns of the result changes
            f'window{rows}': wide['ij'].subslice('i', 1, rows + 1) <=
                             more['ik'].subslice('i', 3, rows + 3) * turnedB['jk'],
        }
    return found


def runs(*flags):
    try:
        with open('/proc/cpuinfo') as cpuinfo:
            return set(flags) <= set(cpuinfo.read().split())
    except OSError:
        return False


def pspammThatTakesMore():
    known = gemmgen.pspammCapabilities('pspamm-generator')
    if shutil.which('pspamm-generator') is None or not (known.get('anyrows') and known.get('btranspose')):
        pytest.skip('needs a PSpaMM that takes any rows and a transposed B')


class TestTheRoutines:
    @pytest.mark.parametrize('arch, flags', [
        ('dhsw', ('avx2', 'fma')), ('shsw', ('avx2', 'fma')),
        ('dskx', ('avx512f', 'avx512vl', 'avx512dq', 'avx512bw')),
    ])
    def test_give_what_plain_loops_give(self, run_unit_tests, monkeypatch, arch, flags):
        pspammThatTakesMore()
        monkeypatch.setattr(PSpaMM, 'tiny', lambda self, *product: False)
        if not runs(*flags):
            pytest.skip(f'needs a processor with {", ".join(flags)}')
        useArchitectureIdentifiedBy(arch)
        kernels = products()
        code = run_unit_tests(kernels, arch, tools=[PSpaMM], flags=[f'-m{flag}' for flag in flags])

        assert len(re.findall(r'\bpspamm_\w+\(', code)) == len(kernels)

    def test_count_the_operations_of_a_transposed_sparse_B(self, tmp_path, monkeypatch):
        """Those of the entries that the product multiplies."""
        pspammThatTakesMore()
        monkeypatch.setattr(PSpaMM, 'tiny', lambda self, *product: False)
        arch = useArchitectureIdentifiedBy('dhsw')
        g = Generator(arch)
        for name, kernel in products().items():
            if name in ('turnedSparse3', 'part3', 'both3'):
                g.add(name, kernel)
        g.generate(str(tmp_path), gemm_cfg=GeneratorCollection([PSpaMM(arch)]), routine_cache=GlobalRoutineCache())
        code = (tmp_path / 'kernel.h').read_text()
        flops = dict(re.findall(r'struct (\w+) \{.*?HardwareFlops = (\d+);', code, re.S))

        # five columns with 0, 1, 2, 3 and 3 entries, of which seven rows would have three in the first three
        assert flops == {'turnedSparse3': str(2 * 3 * 9), 'part3': str(2 * 3 * 3),
                         'both3': str(2 * (1 * 1 + 2 * 2 + 3 * 3 + 3 * 3))}
