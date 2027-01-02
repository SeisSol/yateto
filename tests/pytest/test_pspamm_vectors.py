"""The vectors PSpaMM works with where the rows fill none of the host's.

Without masks, as on AVX2 or NEON, PSpaMM takes whole vectors of rows only. The
layouts pad the rows to the vectors a build aligns to, and a build may align to
less than its host has: with two fused simulations in double precision, the
rows are the simulations, and nothing is to pad them. AVX2 has vectors of half
the width for those; what fills none of them is not for PSpaMM, but where it
builds the values of a sparse A in: the kernel for those masks the last rows
itself (see test_pspamm_values.py).

Of a sparse A that it reads, PSpaMM takes whole vectors, on every host. The
pattern has to be complete in the vectors of the routine then, and not in the
ones that the build aligns to.
"""
from __future__ import annotations

import os
import shutil
import subprocess

import numpy as np
import pytest

from yateto import Generator, Tensor
from yateto.arch import HostArchDefinition, deriveArchitecture, fixArchitectureGlobal
from yateto.codegen.gemm import gemmgen
from yateto.gemm_configuration import DENSE, GeneratorCollection, PSpaMM
from yateto.memory import AlignedCSCMemoryLayout
from yateto.type import Datatype


class TestTheArchitecture:
    @pytest.mark.parametrize('host', ['hsw', 'naples', 'rome', 'milan', 'avx2-256'])
    @pytest.mark.parametrize('rows, datatype, expected', [
        (4, Datatype.F64, 'hsw'),
        (12, Datatype.F64, 'hsw'),
        (2, Datatype.F64, 'hsw128'),
        (6, Datatype.F64, 'hsw128'),
        (3, Datatype.F64, None),
        (8, Datatype.F32, 'hsw'),
        (4, Datatype.F32, 'hsw128'),
        (2, Datatype.F32, None),
    ])
    def test_of_avx2_has_the_widest_vectors_that_the_rows_fill(self, host, rows, datatype, expected):
        assert gemmgen.pspammArch(host, rows, datatype) == expected

    @pytest.mark.parametrize('host, expected', [
        ('avx2-128', 'hsw128'), ('neon', 'arm'), ('apple-m1', 'arm'), ('thunderx2t99', 'arm'),
        ('lsx', 'lsx'), ('lasx', 'lsx'),
    ])
    def test_of_a_host_without_masks_takes_whole_vectors(self, host, expected):
        assert gemmgen.pspammArch(host, 2, Datatype.F64) == expected
        assert gemmgen.pspammArch(host, 1, Datatype.F64) is None

    @pytest.mark.parametrize('host, expected', [
        ('skx', 'skx'), ('knl', 'knl'), ('bergamo', 'skx'), ('turin', 'skx'), ('avx10-256', 'knl256'),
        ('a64fx', 'arm_sve512'), ('sve256', 'arm_sve256'), ('rvv256', 'rvv256'),
    ])
    def test_of_a_host_with_masks_takes_any_rows(self, host, expected):
        assert {gemmgen.pspammArch(host, rows, Datatype.F64) for rows in range(1, 9)} == {expected}

    @pytest.mark.parametrize('host, expected', [
        ('hsw', 'hsw'), ('rome', 'hsw'), ('avx2-256', 'hsw'), ('avx2-128', 'hsw128'),
    ])
    def test_of_avx2_takes_any_rows_where_the_routine_masks_the_last_ones(self, host, expected):
        assert {gemmgen.pspammArch(host, rows, Datatype.F64, ('hsw',)) for rows in range(1, 9)} == {expected}

    @pytest.mark.parametrize('host, expected', [
        ('hsw', 'hsw'), ('avx2-128', 'hsw128'), ('lasx', 'lasx'), ('lsx', 'lsx'), ('neon', 'arm'), ('skx', 'skx'),
    ])
    def test_is_the_one_of_the_host_where_any_rows_go(self, host, expected):
        assert gemmgen.pspammArch(host, None, Datatype.F64) == expected

    def test_of_another_host_does_not_change_with_the_masks_of_avx2(self):
        assert gemmgen.pspammArch('neon', 1, Datatype.F64, ('hsw',)) is None

    @pytest.mark.parametrize('host, datatype, tile, expected', [
        ('hsw', Datatype.F64, 8, 'hsw'), ('hsw', Datatype.F64, 4, 'hsw'), ('hsw', Datatype.F64, 2, 'hsw128'),
        ('hsw', Datatype.F64, 1, None), ('hsw', Datatype.F32, 4, 'hsw128'), ('avx2-128', Datatype.F64, 2, 'hsw128'),
        ('lasx', Datatype.F64, 4, 'lasx'), ('lasx', Datatype.F64, 2, 'lsx'), ('lsx', Datatype.F64, 1, None),
        ('neon', Datatype.F64, 2, 'arm'), ('apple-m1', Datatype.F32, 2, None),
        ('skx', Datatype.F64, 8, 'skx'), ('skx', Datatype.F64, 4, None), ('turin', Datatype.F32, 8, None),
        ('avx10-256', Datatype.F64, 4, 'knl256'), ('avx10-256', Datatype.F64, 2, None),
        ('a64fx', Datatype.F64, 4, None), ('sve256', Datatype.F64, 4, 'arm_sve256'), ('sve256', Datatype.F64, 2, None),
        ('rvv128', Datatype.F64, 2, 'rvv128'), ('rvv512', Datatype.F64, 4, None),
    ])
    def test_has_vectors_no_longer_than_the_blocks_of_a_sparse_A(self, host, datatype, tile, expected):
        assert gemmgen.pspammArch(host, 16, datatype, tile=tile) == expected


def aligned(name, alignment):
    """The architecture `name` in double precision, aligned to `alignment` bytes."""
    arch = deriveArchitecture(HostArchDefinition(name, 'F64', alignment, False), None)
    fixArchitectureGlobal(arch)
    return arch


@pytest.mark.parametrize('rows, takes', [(1, False), (2, True), (3, False), (4, True), (6, True)])
def test_the_tool_leaves_rows_that_fill_no_vector_to_others(monkeypatch, rows, takes):
    """Unless PSpaMM says that it takes any (see test_pspamm_products.py)."""
    monkeypatch.setattr(PSpaMM, 'capabilities', lambda self: {})
    pspamm = PSpaMM(aligned('rome', 16))

    assert takes == pspamm.supported(rows, 4, 8, DENSE, DENSE, False, False, 1.0, 0.0, True, True,
                                     Datatype.F64, Datatype.F64, Datatype.F64, 'cpu')


def inBlocks(rows, block):
    """A pattern with six columns that has every other block of rows, and in the next column the others."""
    pattern = np.zeros((rows, 6), dtype=bool)
    for column in range(6):
        for start in range(block * (column % 2), rows, 2 * block):
            pattern[start:start + block, column] = True
    return pattern


@pytest.mark.skipif(shutil.which('pspamm-generator') is None, reason='needs the program of PSpaMM')
@pytest.mark.parametrize('host, alignment, block, takes', [
    ('hsw', 32, 4, True), ('hsw', 16, 4, True), ('hsw', 16, 2, True), ('skx', 64, 8, True), ('skx', 32, 4, False),
])
def test_a_sparse_A_that_is_read_in_a_build_that_aligns_to_less(tmp_path, host, alignment, block, takes):
    """PSpaMM stops where a vector of its routine is not whole in the pattern."""
    arch = aligned(host, alignment)
    g = Generator(arch)
    A = Tensor('A', (8, 6), inBlocks(8, block), memoryLayoutClass=AlignedCSCMemoryLayout)
    B = Tensor('B', (6, 9))
    C = Tensor('C', (8, 9), alignStride=True)
    g.add('k', C['ij'] <= A['ik'] * B['kj'])
    g.generate(str(tmp_path), gemm_cfg=GeneratorCollection([PSpaMM(arch)]))

    assert takes == ('pspamm_asparse_' in (tmp_path / 'subroutine.cpp').read_text())


def runsAVX2():
    try:
        with open('/proc/cpuinfo') as cpuinfo:
            flags = cpuinfo.read().split()
    except OSError:
        return False
    return 'avx2' in flags and 'fma' in flags


@pytest.mark.skipif(shutil.which('pspamm-generator') is None or shutil.which('c++') is None or not runsAVX2(),
                    reason='needs the program of PSpaMM, a C++ compiler and AVX2')
@pytest.mark.parametrize('rows', [2, 6])
def test_a_routine_leaves_the_rows_behind_its_own_alone(tmp_path, rows):
    """Compiled and run: every row holds its product, and nothing is written behind the last one."""
    arch = aligned('hsw', 16)
    g = Generator(arch)
    A = Tensor('A', (rows, 13), alignStride=True)
    B = Tensor('B', (13, 3))
    C = Tensor('C', (rows, 3), alignStride=True)
    g.add('k', C['ij'] <= A['ik'] * B['kj'])
    out = tmp_path / 'out'
    out.mkdir()
    g.generate(str(out), gemm_cfg=GeneratorCollection([PSpaMM(arch)]))
    assert 'pspamm_' in (out / 'subroutine.cpp').read_text()

    (tmp_path / 'main.cpp').write_text(
        '#include <cstdio>\n#include "kernel.h"\n'
        'long long libxsmm_num_total_flops = 0;\nlong long pspamm_num_total_flops = 0;\n'
        'int main() {\n'
        f'  constexpr int M = {rows};\n'
        '  alignas(32) double A[M * 13], B[13 * 3], C[M * 3 + 8];\n'
        '  for (int i = 0; i < M * 13; ++i) A[i] = 1.0 + i % 7;\n'
        '  for (int i = 0; i < 13 * 3; ++i) B[i] = 2.0 - i % 4;\n'
        '  for (double& c : C) c = -77.0;\n'
        '  yateto::kernel::k krnl;\n  krnl.A = A;\n  krnl.B = B;\n  krnl.C = C;\n  krnl.execute();\n'
        '  int wrong = 0;\n'
        '  for (int j = 0; j < 3; ++j)\n    for (int i = 0; i < M; ++i) {\n'
        '      double sum = 0.0;\n      for (int k = 0; k < 13; ++k) sum += A[i + k * M] * B[k + j * 13];\n'
        '      wrong += sum == C[i + j * M] ? 0 : 1;\n    }\n'
        '  for (int i = M * 3; i < M * 3 + 8; ++i) wrong += C[i] == -77.0 ? 0 : 1;\n'
        '  std::printf("%d\\n", wrong);\n}\n')
    include = os.path.join(os.path.dirname(__file__), '..', '..', 'include')
    sources = [str(tmp_path / 'main.cpp')] + [str(out / name) for name in
                                              ('kernel.cpp', 'subroutine.cpp', 'init.cpp', 'pool.cpp', 'tensor.cpp')
                                              if (out / name).exists()]
    program = str(tmp_path / 'program')
    built = subprocess.run(['c++', '-std=c++17', '-mavx2', '-mfma', f'-I{include}', f'-I{out}', *sources, '-o', program],
                           capture_output=True, text=True)
    assert built.returncode == 0, built.stderr

    assert subprocess.run([program], check=True, capture_output=True, text=True).stdout == '0\n'
