"""
Tests for ``yateto.memory`` - the dense memory layout backend.

``DenseMemoryLayout`` is Yateto's representation of how a tensor is laid
out in C++ memory: shape, bounding box (the "interesting" sub-rectangle
inside the full shape, e.g. the non-zero rows of a sparse matrix),
column-major strides, and optional leading-dimension alignment for
vectorisation.

The layout drives:

* address computation inside generated C++ code
* which dimensions may be fused into a single GEMM "m" / "n" / "k"
* whether a tensor can be vectorised along a given axis
* how permutations propagate through strength-reduced AST nodes
"""
from __future__ import annotations

import itertools

import pytest

from yateto.ast.indices import BoundingBox, Indices, Range
from yateto.aspp import dense as aspp_dense, general as aspp_general
from yateto.memory import DenseMemoryLayout

import numpy as np


# ---------------------------------------------------------------------------
# Construction
# ---------------------------------------------------------------------------


class TestConstruction:
    def test_default_bbox_is_full_shape(self):
        ml = DenseMemoryLayout((3, 4))
        assert ml.shape() == (3, 4)
        assert ml.bbox() == BoundingBox([Range(0, 3), Range(0, 4)])

    def test_explicit_bbox(self):
        bb = BoundingBox([Range(1, 3), Range(0, 2)])
        ml = DenseMemoryLayout((4, 4), boundingBox=bb)
        # Strides are computed from the bbox, not the full shape: only
        # the non-zero sub-rectangle of an optimised sparse tensor needs
        # storage.
        assert ml.stride()[0] == 1
        assert ml.stride()[1] == bb[0].size()

    def test_from_dense_spp(self):
        ml = DenseMemoryLayout.fromSpp(aspp_dense((5, 6)))
        assert ml.shape() == (5, 6)
        # Fully dense -> bounding box equals full shape.
        assert ml.bbox() == BoundingBox([Range(0, 5), Range(0, 6)])

    def test_from_sparse_spp_shrinks_bbox(self):
        # Only a small sub-block is nonzero; the layout should contract
        # its bounding box accordingly.
        arr = np.zeros((5, 6), dtype=bool)
        arr[1:3, 2:5] = True
        ml = DenseMemoryLayout.fromSpp(aspp_general(arr))
        assert ml.shape() == (5, 6)
        assert ml.bbox()[0] == Range(1, 3)
        assert ml.bbox()[1] == Range(2, 5)


# ---------------------------------------------------------------------------
# Strides and addresses
# ---------------------------------------------------------------------------


class TestStridesAndAddresses:
    def test_strides_are_column_major(self):
        # Yateto uses column-major (Fortran) order so that the leading
        # dimension is unit-stride, matching how GEMMs expect matrices.
        ml = DenseMemoryLayout((3, 4, 5))
        assert ml.stride() == (1, 3, 12)

    def test_address_linear(self):
        ml = DenseMemoryLayout((3, 4))
        # Column-major: linear = i + 3*j
        assert ml.address((0, 0)) == 0
        assert ml.address((1, 0)) == 1
        assert ml.address((0, 1)) == 3
        assert ml.address((2, 3)) == 2 + 3 * 3

    def test_address_with_bbox_offset(self):
        # When the bbox doesn't start at zero, the address is relative to
        # the bbox start (subtracts bbox.start per dim).
        bb = BoundingBox([Range(1, 4), Range(2, 6)])
        ml = DenseMemoryLayout((4, 6), boundingBox=bb)
        assert ml.address((1, 2)) == 0
        # (1,2) is the bbox origin - linear address 0.
        assert ml.address((2, 2)) == 1  # unit stride along first dim
        assert ml.address((1, 3)) == ml.stride()[1]

    def test_address_rejects_out_of_bbox(self):
        bb = BoundingBox([Range(1, 4), Range(2, 6)])
        ml = DenseMemoryLayout((4, 6), boundingBox=bb)
        with pytest.raises(AssertionError):
            ml.address((0, 0))

    def test_required_reals(self):
        # ``requiredReals`` is the allocation size: stride[-1] * bbox[-1].size()
        ml = DenseMemoryLayout((3, 4))
        assert ml.requiredReals() == 12
        # Sparse variant with smaller bbox allocates less.
        bb = BoundingBox([Range(0, 2), Range(0, 3)])
        ml = DenseMemoryLayout((3, 4), boundingBox=bb)
        assert ml.requiredReals() == 6


# ---------------------------------------------------------------------------
# Alignment
# ---------------------------------------------------------------------------


class TestAlignment:
    def test_alignment_false_without_arch(self):
        # Without an architecture registered globally, the layout cannot
        # claim aligned-stride and ``mayVectorizeDim`` returns False.
        ml = DenseMemoryLayout((5, 3))
        assert ml.alignedStride() is False
        assert ml.mayVectorizeDim(0) is False

    def test_aligned_stride_with_arch(self, arch):
        # ``dhsw`` has 32B alignment -> 4 aligned doubles.  A 5-entry
        # leading dim gets extended to 8 when alignStride=True.
        ml = DenseMemoryLayout((5, 3), alignStride=True)
        assert ml.bbox()[0].size() == 8  # 5 -> aligned up to 8
        assert ml.alignedStride() is True

    def test_rows_that_start_between_two_vectors(self, arch):
        # Rows 1 to 12 are three vectors long and lie one after the other,
        # but row 4 is the fourth one stored: a loop that starts at a
        # multiple of the vector length does not start on an aligned address.
        rows = lambda start, stop: DenseMemoryLayout((16, 3), boundingBox=BoundingBox([Range(start, stop), Range(0, 3)]))
        assert rows(1, 13).alignedStride() is False
        assert rows(4, 12).alignedStride() is True

    def test_windows_that_start_between_two_vectors(self, arch):
        ml = DenseMemoryLayout((16, 3))
        assert ml.subslice(0, 1, 9).alignedStride() is False
        assert ml.subslice(0, 4, 12).alignedStride() is True
        assert ml.subslice(1, 1, 2).alignedStride() is True

    def test_may_vectorize_when_dim_is_aligned(self, arch):
        ml = DenseMemoryLayout((8, 3))  # 8 is a multiple of 4
        assert ml.mayVectorizeDim(0) is True

    def test_may_not_vectorize_when_dim_misaligned(self, arch):
        ml = DenseMemoryLayout((7, 3))
        assert ml.mayVectorizeDim(0) is False


# ---------------------------------------------------------------------------
# mayFuse - contiguity predicate for LoopOverGEMM
# ---------------------------------------------------------------------------


class TestFusion:
    def test_single_position_always_fuses(self):
        ml = DenseMemoryLayout((3, 4, 5))
        assert ml.mayFuse([1]) is True

    def test_consecutive_indices_fuse_in_column_major(self):
        # In column-major layout, stride[i+1] == shape[i] * stride[i].
        # So consecutive positions fuse - this is what lets Yateto fold
        # multi-index GEMM operands into a single "m" dimension.
        ml = DenseMemoryLayout((3, 4, 5))
        assert ml.mayFuse([0, 1]) is True
        assert ml.mayFuse([1, 2]) is True
        assert ml.mayFuse([0, 1, 2]) is True

    def test_non_consecutive_does_not_fuse(self):
        ml = DenseMemoryLayout((3, 4, 5))
        # Skipping the middle index breaks contiguity.
        assert ml.mayFuse([0, 2]) is False


class TestDefuse:
    """A GEMM runs over several indices as over one. The ranges of these say
    which box of its result it writes; the rest is cleared before."""

    @staticmethod
    def window():
        from yateto.memory import MemoryLayoutView

        # rows 4 to 9 of ten, each of two entries
        return MemoryLayoutView(DenseMemoryLayout((2, 10, 3)), 1, 4, 10)

    def test_a_view_counts_from_the_start_of_its_window(self):
        ranges = self.window().defuse(Range(0, 12), Indices('slq', (2, 6, 3)), {'s', 'l'})
        assert ranges == {'s': Range(0, 2), 'l': Range(0, 6)}

    # six entries are three rows of two, not a row of six
    @pytest.mark.parametrize('rows', [1, 3, 4, 5])
    def test_a_range_may_end_before_the_window(self, rows):
        ranges = self.window().defuse(Range(0, 2 * rows), Indices('slq', (2, 6, 3)), {'s', 'l'})
        assert ranges == {'s': Range(0, 2), 'l': Range(0, rows)}

    def test_a_view_of_a_view(self):
        from yateto.memory import MemoryLayoutView

        inner = MemoryLayoutView(self.window(), 1, 2, 5)
        ranges = inner.defuse(Range(0, 4), Indices('slq', (2, 3, 3)), {'s', 'l'})
        assert ranges == {'s': Range(0, 2), 'l': Range(0, 2)}

    def test_a_view_of_another_index_passes_it_on(self):
        from yateto.memory import MemoryLayoutView

        view = MemoryLayoutView(DenseMemoryLayout((2, 10, 3)), 2, 1, 3)
        ranges = view.defuse(Range(0, 20), Indices('slq', (2, 10, 2)), {'s', 'l'})
        assert ranges == {'s': Range(0, 2), 'l': Range(0, 10)}


# ---------------------------------------------------------------------------
# Permutation
# ---------------------------------------------------------------------------


class TestPermutation:
    def test_permute_reorders_shape_and_bbox(self):
        bb = BoundingBox([Range(1, 3), Range(0, 4), Range(0, 5)])
        ml = DenseMemoryLayout((3, 4, 5), boundingBox=bb)
        pm = ml.permuted((2, 0, 1))
        # Shape and bbox must follow the permutation.
        assert pm.shape() == (5, 3, 4)
        assert pm.bbox()[0] == Range(0, 5)
        assert pm.bbox()[1] == Range(1, 3)
        assert pm.bbox()[2] == Range(0, 4)

    @pytest.mark.parametrize("axis", range(3))
    @pytest.mark.parametrize("permutation", list(itertools.permutations(range(3))))
    def test_a_window_goes_with_its_axis(self, axis, permutation):
        """A cyclic permutation is not its own inverse: the window has to be
        looked up in it, or it ends up on another axis."""
        base = DenseMemoryLayout((4, 5, 6))
        window = base.subslice(axis, 1, 3).permuted(permutation)
        expected = base.permuted(permutation).subslice(permutation.index(axis), 1, 3)
        assert window.shape() == expected.shape()
        for entry in np.ndindex(*expected.shape()):
            assert window.address(entry) == expected.address(entry)


# ---------------------------------------------------------------------------
# Address string formatting (used to emit C++)
# ---------------------------------------------------------------------------


class TestAddressString:
    def test_address_string_simple(self):
        ml = DenseMemoryLayout((3, 4))
        idx = Indices("ij", (3, 4))
        s = ml.addressString(idx)
        # Should mention both index letters with their strides.
        assert "_i" in s
        assert "_j" in s

    def test_scalar_address_string(self):
        ml = DenseMemoryLayout(())  # 0-D tensor
        idx = Indices("", ())
        assert ml.addressString(idx) == "0"


# ---------------------------------------------------------------------------
# Global arch state isolation (via the fixture)
# ---------------------------------------------------------------------------


class TestAlignmentArchIsolation:
    def test_fixture_resets_arch(self, arch):
        from yateto.memory import MemoryLayout
        assert MemoryLayout.DEFAULT_ALIGNMENT_ARCH is not None

    def test_fresh_test_starts_without_arch(self):
        # This test uses no ``arch`` fixture and must see a reset default.
        # (If this fails, the ``arch`` fixture's teardown is broken.)
        from yateto.memory import MemoryLayout
        assert MemoryLayout.DEFAULT_ALIGNMENT_ARCH is None


class TestRankZeroLayout:
    """A layout with no axes still has to answer every question asked of it."""

    def test_alignment_is_not_promised_where_there_is_no_column(self):
        from yateto.memory import DenseMemoryLayout
        layout = DenseMemoryLayout(())
        assert layout.alignedStride() is False
        assert layout.mayVectorizeDim(0) is False

    def test_a_rank_zero_layout_may_ask_for_alignment(self):
        """`alignStride` reaches every layout the generator builds, including
        the ones with nothing to align."""
        from yateto.memory import DenseMemoryLayout
        layout = DenseMemoryLayout((), alignStride=True)
        assert layout.requiredReals() == 1

    def test_a_rank_zero_tensor_with_values_reaches_the_generator(self):
        import io
        import contextlib
        import tempfile
        from yateto import Generator, Tensor, useArchitectureIdentifiedBy
        from yateto.gemm_configuration import GeneratorCollection

        A = Tensor('A', (8, 8))
        C = Tensor('C', (8, 8))
        factor = Tensor('factor', (), spp={(): 2.5})
        generator = Generator(useArchitectureIdentifiedBy('dhsw'))
        generator.add('k', C['ij'] <= factor[''] * A['ij'])
        with tempfile.TemporaryDirectory() as out:
            with contextlib.redirect_stdout(io.StringIO()):
                generator.generate(out, gemm_cfg=GeneratorCollection([]))


class TestPack:
    """``pack`` turns a value dictionary into the flat array the layout describes."""

    def test_values_land_at_their_addresses(self):
        layout = DenseMemoryLayout((2, 2))
        packed = layout.pack({(0, 0): 1.0, (1, 1): 2.0})

        assert packed == [1.0, 0, 0, 2.0]

    def test_length_is_the_storage_requirement(self):
        layout = DenseMemoryLayout((3, 4))

        assert len(layout.pack({})) == layout.requiredReals()

    def test_unmapped_slots_hold_the_fill(self):
        layout = DenseMemoryLayout((2, 2))

        assert layout.pack({}, fill=7) == [7, 7, 7, 7]

    def test_entries_are_not_rendered(self):
        """Whatever went in comes back; spelling it is the emitter's business."""
        layout = DenseMemoryLayout((2, 2))
        packed = layout.pack({(0, 0): 'nan'})

        assert packed[0] == 'nan'


# ---------------------------------------------------------------------------
# addressesIn -- what clearing a layout, or a window of one, has to clear
# ---------------------------------------------------------------------------


class TestAddressesIn:
    def test_the_whole_layout_in_entry_order(self):
        ml = DenseMemoryLayout((3, 2))
        assert ml.addressesIn() == [0, 1, 2, 3, 4, 5]

    def test_a_box_restricts_per_dimension(self):
        ml = DenseMemoryLayout((3, 2))
        assert ml.addressesIn([Range(1, 3), None]) == [1, 2, 4, 5]

    def test_a_view_answers_for_its_window_only(self):
        from yateto.memory import MemoryLayoutView

        view = MemoryLayoutView(DenseMemoryLayout((3, 4)), 1, 1, 3)
        # columns 1 and 2 of a 3x4 column-major block
        assert view.addressesIn() == [3, 4, 5, 6, 7, 8]

    def test_a_box_on_a_view_is_in_the_view_s_coordinates(self):
        from yateto.memory import MemoryLayoutView

        view = MemoryLayoutView(DenseMemoryLayout((3, 4)), 1, 1, 3)
        assert view.addressesIn([None, Range(1, 2)]) == [6, 7, 8]

    def test_a_view_of_a_view_composes_the_shifts(self):
        from yateto.memory import MemoryLayoutView

        outer = MemoryLayoutView(DenseMemoryLayout((3, 4)), 1, 1, 4)
        inner = MemoryLayoutView(outer, 1, 1, 2)
        # column 1 of columns 1..3 is column 2 of the tensor
        assert inner.addressesIn() == [6, 7, 8]

    def test_a_view_of_a_view_is_the_window_it_shows(self):
        from yateto.memory import MemoryLayoutView

        tensor = DenseMemoryLayout((3, 4))
        inner = MemoryLayoutView(MemoryLayoutView(tensor, 1, 1, 4), 1, 1, 2)
        assert inner.relranges() == ([0, 2], [3, 3])
        assert inner == MemoryLayoutView(tensor, 1, 2, 3)
        assert not inner == MemoryLayoutView(tensor, 1, 1, 2)

    def test_a_sparse_base_names_its_non_zeros(self):
        from yateto.memory import CSCMemoryLayout, MemoryLayoutView

        pattern = np.zeros((3, 4), dtype=bool)
        pattern[0, 0] = pattern[2, 1] = pattern[1, 2] = pattern[2, 3] = True
        base = CSCMemoryLayout.fromSpp(aspp_general(pattern))
        view = MemoryLayoutView(base, 1, 1, 3)
        assert view.addressesIn() == sorted([base.address((2, 1)), base.address((1, 2))])


class TestSparseCompatibility:
    def test_a_pattern_may_start_after_the_layout(self):
        from yateto.memory import CSCMemoryLayout

        pattern = np.zeros((4, 4), dtype=bool)
        pattern[0, 0] = pattern[2, 1] = pattern[3, 2] = True
        layout = CSCMemoryLayout.fromSpp(aspp_general(pattern))

        held = pattern.copy()
        held[0, 0] = False
        assert layout.isCompatible(aspp_general(held))

        other = held.copy()
        other[2, 2] = True
        assert not layout.isCompatible(aspp_general(other))


class TestNotWrittenAddresses:
    def test_a_view_leaves_the_box_it_writes(self):
        from yateto.memory import MemoryLayoutView

        view = MemoryLayoutView(DenseMemoryLayout((3, 4)), 1, 1, 3)
        # it writes its column 0, column 1 of the tensor; column 2 is left
        written = BoundingBox([Range(0, 3), Range(0, 1)])
        assert sorted(view.notWrittenAddresses(written)) == [6, 7, 8]

    def test_a_view_answers_within_what_its_base_stores(self):
        from yateto.memory import MemoryLayoutView

        # 20 of 22 rows stored, and a window of rows 1 to 21: the window
        # reaches past what the base stores, by two rows
        base = DenseMemoryLayout((22, 2), BoundingBox([Range(0, 20), Range(0, 2)]))
        view = MemoryLayoutView(base, 0, 1, 22)
        assert view.notWrittenAddresses(BoundingBox([Range(0, 19), Range(0, 2)])) == []
        assert sorted(view.notWrittenAddresses(BoundingBox([Range(0, 17), Range(0, 2)]))) == \
            [base.address((18, 0)), base.address((19, 0)), base.address((18, 1)), base.address((19, 1))]

    def test_what_is_not_stored_cannot_be_written(self):
        layout = DenseMemoryLayout((4, 4))
        with pytest.raises(AssertionError, match='choose that one first'):
            layout.notWrittenAddresses(BoundingBox([Range(0, 8), Range(0, 4)]))


class TestAlignmentArchIsCarriedByTheLayout:
    """Two architectures at once.

    A layout is built against one architecture and keeps it. Nothing that is
    done to the default afterwards, and nothing another layout is built
    against, may change what a layout already handed out addresses for.
    """

    def _arch(self, name):
        from yateto.arch import getArchitectureIdentifiedBy

        return getArchitectureIdentifiedBy(name)

    def test_two_layouts_hold_their_own_architecture(self):
        narrow = self._arch("dhsw")   # 32 byte vectors, 4 doubles
        wide = self._arch("dskx")     # 64 byte vectors, 8 doubles
        assert narrow.alignedReals != wide.alignedReals

        spp = aspp_dense((5, 3))
        a = DenseMemoryLayout.fromSpp(spp, alignStride=True, alignmentArch=narrow)
        b = DenseMemoryLayout.fromSpp(spp, alignStride=True, alignmentArch=wide)

        assert a.stridei(1) == narrow.alignedUpper(5)
        assert b.stridei(1) == wide.alignedUpper(5)
        assert a.alignmentArch() is narrow
        assert b.alignmentArch() is wide

    def test_an_explicit_architecture_beats_the_default(self):
        from yateto.memory import MemoryLayout

        MemoryLayout.setAlignmentArch(self._arch("dhsw"))
        try:
            wide = self._arch("dskx")
            layout = DenseMemoryLayout.fromSpp(aspp_dense((5, 3)),
                                               alignStride=True,
                                               alignmentArch=wide)
            assert layout.alignmentArch() is wide
            assert layout.stridei(1) == wide.alignedUpper(5)
        finally:
            MemoryLayout.DEFAULT_ALIGNMENT_ARCH = None

    def test_a_later_default_does_not_reach_an_existing_layout(self):
        from yateto.memory import MemoryLayout

        narrow = self._arch("dhsw")
        MemoryLayout.setAlignmentArch(narrow)
        try:
            layout = DenseMemoryLayout.fromSpp(aspp_dense((5, 3)), alignStride=True)
            stride = layout.stridei(1)

            MemoryLayout.setAlignmentArch(self._arch("dskx"))

            assert layout.alignmentArch() is narrow
            assert layout.stridei(1) == stride
            assert layout.alignedStride()
        finally:
            MemoryLayout.DEFAULT_ALIGNMENT_ARCH = None

    @pytest.mark.parametrize("derive", [
        lambda ml: ml.permuted((1, 0)),
        lambda ml: ml.withDummyDimension(),
        lambda ml: ml.withDummyDimension(front=True),
        lambda ml: ml.subslice(1, 0, 2),
    ])
    def test_derived_layouts_inherit_the_architecture(self, derive):
        from yateto.memory import MemoryLayout

        narrow = self._arch("dhsw")
        layout = DenseMemoryLayout.fromSpp(aspp_dense((5, 3)),
                                           alignStride=True,
                                           alignmentArch=narrow)

        MemoryLayout.setAlignmentArch(self._arch("dskx"))
        try:
            assert derive(layout).alignmentArch() is narrow
        finally:
            MemoryLayout.DEFAULT_ALIGNMENT_ARCH = None

    def test_sparse_layouts_hold_their_own_architecture(self):
        from yateto.memory import CSCMemoryLayout, PatternMemoryLayout

        pattern = np.zeros((9, 2), dtype=bool)
        pattern[0, 0] = True
        pattern[5, 1] = True
        spp = aspp_general(pattern)

        narrow = self._arch("dhsw")
        wide = self._arch("dskx")

        csc = {arch.alignedReals: CSCMemoryLayout(spp, alignStride=True, alignmentArch=arch)
               for arch in (narrow, wide)}
        assert csc[narrow.alignedReals].requiredReals() == 2 * narrow.alignedReals
        assert csc[wide.alignedReals].requiredReals() == 2 * wide.alignedReals

        pat = PatternMemoryLayout(spp, alignStride=True, alignmentArch=wide)
        assert pat.alignmentArch() is wide
        assert pat.requiredReals() == 2 * wide.alignedReals
