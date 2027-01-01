"""Which tool a GEMM goes to when its sparse operand stores more than it multiplies.

A GEMM takes the rows it multiplies from where its operands overlap. A CSC
layout keeps whole columns, so in the columns the GEMM reads it can store
entries outside those rows, whose values lie among the ones the GEMM reads.
libxsmm takes the pattern it is given as all of the operand and rejects
entries outside the GEMM; such a GEMM goes to another tool, or to the code
yateto writes itself, which steps over them.

A layout by pattern stores such values as well, where the GEMM takes a part of
its rows: PSpaMM steps over them by a pattern that has them below the rows of the
GEMM. In a slice through a sparse tensor of a higher rank, the values of one
column lie apart, which no pattern says; no tool that counts them gets it.
"""
from __future__ import annotations

import numpy as np

from yateto import Generator, GlobalRoutineCache, Tensor, aspp, useArchitectureIdentifiedBy
from yateto.ast.indices import Indices, Range
from yateto.gemm_configuration import DENSE, LIBXSMM, GeneratorCollection, PSpaMM, Sparsity
from yateto.memory import CSCMemoryLayout, PatternMemoryLayout
from yateto.type import Datatype


def operands(outside=True):
    """C = A B, where A multiplies through its column 1 only: the GEMM takes
    row 1 of B. B keeps row 3 of its first column as well, unless `outside`
    is false."""
    sppA = np.zeros((8, 4))
    sppA[:, 1] = 1
    sppB = np.zeros((4, 2))
    sppB[1, 0] = sppB[1, 1] = 1
    if outside:
        sppB[3, 0] = 1
    A = Tensor('A', (8, 4), spp=sppA)
    B = Tensor('B', (4, 2), spp=sppB, memoryLayoutClass=CSCMemoryLayout)
    C = Tensor('C', (8, 2))
    return A, B, C


def generate(tmp_path, outside=True):
    """The routines the kernel C = A B calls, with libxsmm as the only tool, and its code."""
    arch = useArchitectureIdentifiedBy('dsnb')
    A, B, C = operands(outside)
    g = Generator(arch)
    g.add('k', C['ij'] <= A['ik'] * B['kj'])
    cache = GlobalRoutineCache()
    g.generate(outputDir=str(tmp_path), gemm_cfg=GeneratorCollection([LIBXSMM(arch)]),
               routine_cache=cache)
    return [name for name, _ in cache.cache.routines()], (tmp_path / 'kernel.cpp').read_text()


def libxsmmTakes(sparseB):
    libxsmm = LIBXSMM(useArchitectureIdentifiedBy('dsnb'))
    return libxsmm.supported(8, 2, 1, DENSE, sparseB, False, False, 1.0, 0.0, True, True,
                             Datatype.F64, Datatype.F64, Datatype.F64, 'cpu')


class TestEntriesOutsideTheGemm:
    def test_a_layout_tells_the_entries_outside_the_rows(self):
        _, B, _ = operands()
        layout = B.memoryLayout()

        assert layout.storesOutside(Range(1, 2), Range(0, 2))
        assert not layout.storesOutside(Range(1, 4), Range(0, 2))
        assert not layout.storesOutside(Range(1, 2), Range(1, 2))

    def test_libxsmm_leaves_such_an_operand_to_another_tool(self):
        _, B, _ = operands()

        assert not libxsmmTakes(Sparsity.of(B.memoryLayout(), Range(1, 2), Range(0, 2)))
        assert libxsmmTakes(Sparsity.of(B.memoryLayout(), Range(1, 4), Range(0, 2)))

    def test_the_kernel_reads_the_values_by_the_stored_pattern(self, tmp_path):
        routines, kernel = generate(tmp_path)

        assert not [name for name in routines if name.startswith('libxsmm')]
        # row 1 of each column: the first value of column 0, and the value of
        # column 1 behind the two values of column 0
        assert '* B[0 + 0];' in kernel
        assert '* B[0 + 2];' in kernel

    def test_the_operations_are_those_inside_the_product(self, tmp_path, monkeypatch):
        """The routine steps over the value in row 3."""
        monkeypatch.setattr(PSpaMM, 'tiny', lambda self, *product: False)
        arch = useArchitectureIdentifiedBy('dskx')
        A, B, C = operands()
        g = Generator(arch)
        g.add('k', C['ij'] <= A['ik'] * B['kj'])
        cache = GlobalRoutineCache()
        g.generate(outputDir=str(tmp_path), gemm_cfg=GeneratorCollection([PSpaMM(arch)]), routine_cache=cache)

        assert [name for name, _ in cache.cache.routines() if name.startswith('pspamm_bsparse_')]
        assert f'HardwareFlops = {2 * 8 * 2};' in (tmp_path / 'kernel.h').read_text()

    def test_an_operand_without_entries_outside_goes_to_libxsmm(self, tmp_path):
        routines, kernel = generate(tmp_path, outside=False)

        assert [name for name in routines if name.startswith('libxsmm_bsparse_')]


def patternLayout(pattern):
    return PatternMemoryLayout(None, pattern=pattern)


def numbered(spp):
    """The layout that stores the entries of `spp` one behind the other, column by column."""
    pattern = np.zeros(spp.shape, dtype=int, order='F')
    for i, entry in enumerate(sorted(zip(*np.nonzero(spp)), key=lambda e: e[::-1])):
        pattern[entry] = i + 1
    return patternLayout(pattern)


def byCounting(layout, rows, cols):
    """The values a tool finds for the entries of the window that counts them, as `countedEntries`
    tells it: (row, column) and where the layout has the value of it."""
    counted = layout.countedEntries(rows, cols)
    if counted is None:
        return {}
    first, entries = counted
    return {entry: first + i for i, entry in enumerate(entries) if entry[0] < rows.size()}


class TestAWindowOfALayoutByPattern:
    spp = np.array([[0, 1, 0, 1],
                    [1, 0, 0, 1],
                    [1, 1, 0, 0],
                    [1, 0, 1, 1]])

    def test_the_values_are_found_by_counting(self):
        layout = numbered(self.spp)

        for start in range(4):
            for stop in range(start + 1, 5):
                for left in range(4):
                    for right in range(left + 1, 5):
                        rows, cols = Range(start, stop), Range(left, right)
                        stored = {(int(r) - start, int(c) - left): layout.address((r, c))
                                  for r, c in np.argwhere(self.spp)
                                  if start <= r < stop and left <= c < right}
                        assert byCounting(layout, rows, cols) == stored

    def test_a_layout_tells_the_values_between_those_of_the_window(self):
        layout = numbered(self.spp)

        assert layout.storesOutside(Range(0, 2), Range(0, 4))
        assert not layout.storesOutside(Range(0, 4), Range(0, 4))
        # none lies between the values of one column
        assert not layout.storesOutside(Range(1, 3), Range(0, 1))

    def test_libxsmm_leaves_it_to_another_tool_and_pspamm_does_not(self):
        layout = numbered(self.spp)
        window = Sparsity.of(layout, Range(0, 2), Range(0, 4))

        assert window.outside and not window.scattered
        assert not libxsmmTakes(window)
        assert pspammTakes(window)


class TestAWindowOfAColumnLayout:
    spp = np.array([[0, 1, 0, 1],
                    [1, 0, 0, 1],
                    [1, 1, 0, 0],
                    [1, 0, 1, 1]])

    def test_the_values_are_found_by_counting_or_not_at_all(self):
        layout = CSCMemoryLayout(aspp.general(self.spp))

        for start in range(4):
            for stop in range(start + 1, 5):
                for left in range(4):
                    for right in range(left + 1, 5):
                        rows, cols = Range(start, stop), Range(left, right)
                        found = byCounting(layout, rows, cols)
                        stored = {(int(r) - start, int(c) - left): layout.address((r, c))
                                  for r, c in np.argwhere(self.spp)
                                  if start <= r < stop and left <= c < right}
                        above = self.spp[:start, left:right].any()
                        assert found == ({} if above else stored)
                        assert Sparsity.of(layout, rows, cols).scattered == (
                            above or not self.spp[:, left:right].any())

    def test_the_own_loops_step_over_all_entries_outside(self):
        layout = CSCMemoryLayout(aspp.general(self.spp))
        rows, cols = Range(1, 3), Range(0, 4)
        first = layout.subtensorOffset((1, 0))

        assert {(i + 1, j): first + index for index, (i, j) in layout.entriesRel(rows, cols)} == {
            (int(r), int(c)): layout.address((r, c)) for r, c in np.argwhere(self.spp)}


class TestASliceThroughASparseTensor:
    def slices(self):
        """The matrices B(k, :, :) of a tensor that stores the point k fastest."""
        tensor = PatternMemoryLayout(None, pattern=np.arange(1, 28).reshape((3, 3, 3), order='F'))
        return [tensor.unfold(Indices('kij', (3, 3, 3)), ['i'], ['j'], {'k': k}) for k in range(3)]

    def test_no_pattern_tells_where_the_values_are(self):
        for layout in self.slices():
            assert layout.countedEntries(Range(0, 3), Range(0, 3)) is None

    def test_no_tool_takes_it(self):
        for layout in self.slices():
            matrix = Sparsity.of(layout, Range(0, 3), Range(0, 3))
            assert matrix.scattered
            assert not libxsmmTakes(matrix)
            assert not pspammTakes(matrix)

    def test_one_value_is_a_pattern(self):
        layout = self.slices()[1]

        assert not Sparsity.of(layout, Range(0, 1), Range(0, 1)).scattered


class TestTwoSparseOperands:
    def test_the_operations_are_those_inside_the_product(self, tmp_path, monkeypatch):
        """The last column of A is empty, so the product ends before the last row of B, which has an
        entry there."""
        monkeypatch.setattr(PSpaMM, 'capabilities', lambda self: {'abake': True})
        arch = useArchitectureIdentifiedBy('dhsw')
        values = np.zeros((4, 4))
        values[0, 0] = values[1, 2] = values[3, 2] = 0.5
        sppB = np.zeros((4, 2))
        sppB[0, 0] = sppB[2, 0] = sppB[2, 1] = sppB[3, 1] = 1
        A = Tensor('A', (4, 4), values, memoryLayoutClass=CSCMemoryLayout)
        B = Tensor('B', (4, 2), sppB, memoryLayoutClass=CSCMemoryLayout)
        C = Tensor('C', (4, 2))
        g = Generator(arch)
        g.add('k', C['ij'] <= A['ik'] * B['kj'])
        cache = GlobalRoutineCache()
        g.generate(outputDir=str(tmp_path), gemm_cfg=GeneratorCollection([PSpaMM(arch)]), routine_cache=cache)

        (routine,) = [name for name, _ in cache.cache.routines()]
        assert routine.startswith('pspamm_absparse_')
        products = np.count_nonzero(values, axis=0) @ np.count_nonzero(sppB, axis=1)
        assert f'HardwareFlops = {2 * products};' in (tmp_path / 'kernel.h').read_text()


def pspammTakes(sparseB):
    pspamm = PSpaMM(useArchitectureIdentifiedBy('dhsw'))
    return pspamm.supported(8, 4, 4, DENSE, sparseB, False, False, 1.0, 0.0, True, True,
                            Datatype.F64, Datatype.F64, Datatype.F64, 'cpu')
