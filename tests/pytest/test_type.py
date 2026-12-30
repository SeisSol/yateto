"""
Tests for ``yateto.type`` - the frontend types users interact with.

This is the DSL's **surface** layer: ``Tensor``, ``Scalar``, and ``Collection``
are the objects that the Python operator-overloading machinery wraps into an
AST.  Name validation, grouping, sparsity storage and the shape invariants
belong to this layer - not to any of the downstream passes.
"""
from __future__ import annotations

import numpy as np
import pytest

from yateto import Tensor, Scalar
from yateto.memory import DenseMemoryLayout
from yateto.type import AddressingMode, Collection, Datatype, IdentifiedType, TensorAttributes


# ---------------------------------------------------------------------------
# Name validation
# ---------------------------------------------------------------------------


class TestTensorNames:
    """Tensor names follow a strict regexp: ``<base>[(g1,g2,...)]``."""

    @pytest.mark.parametrize(
        "name",
        [
            "A",
            "AB",
            "foo",
            "A0",
            "A_1",
            "A(0)",
            "A(1)",
            "A(0,1)",
            "A(10)",
            "A(0,1,2,3)",
        ],
    )
    def test_valid_names_accepted(self, name):
        Tensor(name, (2, 2))  # must not raise

    @pytest.mark.parametrize(
        "name",
        [
            "",          # empty
            "0A",        # leading digit
            "_A",        # leading underscore
            "A(01)",     # leading zero in group index (regex disallows)
            "A()",       # empty group
            "A(,)",      # empty group index
            "A(-1)",     # negative group
            "A-B",       # invalid char
            "A(1,)",     # trailing comma
        ],
    )
    def test_invalid_names_rejected(self, name):
        with pytest.raises(ValueError):
            Tensor(name, (2, 2))

    def test_group_extraction(self):
        assert Tensor("A", (2, 2)).group() == ()
        assert Tensor("A(3)", (2, 2)).group() == (3,)
        assert Tensor("A(1,2,3)", (2, 2)).group() == (1, 2, 3)

    def test_base_name_extraction(self):
        assert Tensor("foo(1,2)", (2, 2)).baseName() == "foo"
        assert Tensor("foo", (2, 2)).baseName() == "foo"
        assert Tensor("foo42", (2, 2)).baseName() == "foo42"

    def test_is_valid_name_classmethod(self):
        assert Tensor.isValidName("A(0)")
        assert not Tensor.isValidName("0A")


# ---------------------------------------------------------------------------
# Shape invariants
# ---------------------------------------------------------------------------


class TestTensorShape:
    def test_shape_must_be_tuple(self):
        with pytest.raises(ValueError, match="shape must be a tuple"):
            Tensor("A", [2, 2])  # list, not tuple
        with pytest.raises(ValueError, match="shape must be a tuple"):
            Tensor("A", 42)  # int

    def test_shape_entries_must_be_positive(self):
        with pytest.raises(ValueError, match="smaller than 1"):
            Tensor("A", (0, 2))
        with pytest.raises(ValueError, match="smaller than 1"):
            Tensor("A", (2, -1))

    def test_shape_is_stored_as_tuple(self):
        t = Tensor("A", (3, 4, 5))
        assert t.shape() == (3, 4, 5)
        assert isinstance(t.shape(), tuple)

    def test_zero_dimensional_tensor_is_allowed(self):
        # A scalar tensor: shape == ().  Used by reductions.
        t = Tensor("A", ())
        assert t.shape() == ()


# ---------------------------------------------------------------------------
# Namespacing
# ---------------------------------------------------------------------------


class TestTensorNamespace:
    def test_default_namespace_is_empty_string(self):
        t = Tensor("A", (2, 2))
        assert t.namespace == ""
        assert t.prefix() == ""
        assert t.nameWithNamespace() == "A"

    def test_explicit_namespace_is_used_as_cpp_prefix(self):
        t = Tensor("A", (2, 2), namespace="foo")
        assert t.namespace == "foo"
        assert t.prefix() == "foo::"
        assert t.nameWithNamespace() == "foo::A"
        assert t.baseNameWithNamespace() == "foo::A"

    def test_split_base_name_with_namespace(self):
        # classmethod that undoes the ``foo::bar`` encoding
        prefix, base = IdentifiedType.splitBasename("foo::bar")
        assert prefix == "foo::"
        assert base == "bar"
        prefix, base = IdentifiedType.splitBasename("bar")
        assert prefix == ""
        assert base == "bar"


# ---------------------------------------------------------------------------
# Sparsity patterns
# ---------------------------------------------------------------------------


class TestTensorSparsity:
    def test_dense_default(self):
        t = Tensor("A", (3, 3))
        # Without an explicit spp, the tensor is dense.
        assert t.spp().is_dense()
        # Dense sparsity reports count_nonzero == total size.
        assert t.spp().count_nonzero() == 9

    def test_dict_sparsity_with_bool_values(self):
        spp = {(0, 0): True, (1, 1): True, (2, 2): True}
        t = Tensor("A", (3, 3), spp=spp)
        assert t.spp().count_nonzero() == 3
        # No numerical values stored, as bool dict means pattern only
        assert t.values() is None

    def test_dict_sparsity_with_float_values(self):
        # Providing floats means Yateto also records the literal values.
        spp = {(0, 0): 1.0, (1, 1): 2.0, (2, 2): 3.0}
        t = Tensor("A", (3, 3), spp=spp)
        assert t.spp().count_nonzero() == 3
        assert t.values() == {(0, 0): 1.0, (1, 1): 2.0, (2, 2): 3.0}
        assert t.is_compute_constant() is True

    def test_ndarray_sparsity(self):
        arr = np.eye(4, dtype=bool)
        t = Tensor("A", (4, 4), spp=arr)
        assert t.spp().count_nonzero() == 4

    def test_float_ndarray_keeps_values(self):
        arr = np.eye(3)  # float64 identity
        t = Tensor("A", (3, 3), spp=arr)
        # Yateto extracts nonzero float values as strings (for codegen).
        assert t.values() is not None
        assert len(t.values()) == 3

    def test_values_as_ndarray_roundtrip(self):
        spp = {(0, 0): 1.5, (1, 2): -2.0}
        t = Tensor("A", (3, 3), spp=spp)
        arr = t.values_as_ndarray()
        assert arr.shape == (3, 3)
        assert arr[0, 0] == pytest.approx(1.5)
        assert arr[1, 2] == pytest.approx(-2.0)
        # All other entries remain zero.
        arr[0, 0] = 0
        arr[1, 2] = 0
        assert np.all(arr == 0)

    def test_bad_sparsity_shape_raises(self):
        wrong = np.ones((2, 2), dtype=bool)
        with pytest.raises(ValueError):
            Tensor("A", (3, 3), spp=wrong)

    def test_is_compute_constant_false_for_plain_tensor(self):
        assert Tensor("A", (3, 3)).is_compute_constant() is False


# ---------------------------------------------------------------------------
# Tensor identity / hashing / equality
# ---------------------------------------------------------------------------


class TestTensorIdentity:
    def test_hash_covers_only_what_cannot_change(self):
        # The sparsity pattern and the memory layout are set after
        # construction, so hashing them would lose a tensor already sitting in
        # a set.
        t = Tensor("A", (2, 2))
        before = hash(t)
        t.setMemoryLayout(DenseMemoryLayout, alignStride=True)
        assert hash(t) == before

    def test_equal_tensors_hash_alike(self):
        assert hash(Tensor("A", (2, 2))) == hash(Tensor("A", (2, 2)))

    def test_equality_by_name(self):
        t1 = Tensor("A", (2, 2))
        t2 = Tensor("A", (2, 2))
        assert t1 == t2

    def test_shape_is_part_of_the_identity(self):
        assert Tensor("A", (2, 2)) != Tensor("A", (3, 3))

    def test_addressing_is_part_of_the_identity(self):
        direct = Tensor("A", (2, 2), addressing=AddressingMode.DIRECT)
        indirect = Tensor("A", (2, 2), addressing=AddressingMode.INDIRECT)
        assert direct != indirect

    def test_comparison_against_a_non_tensor(self):
        # returning NotImplemented lets Python fall back rather than raise
        assert (Tensor("A", (2, 2)) == None) is False
        assert (Tensor("A", (2, 2)) == 3) is False

    def test_inequality_by_name(self):
        assert (Tensor("A", (2, 2)) == Tensor("B", (2, 2))) is False


# ---------------------------------------------------------------------------
# Memory layout attached to tensor
# ---------------------------------------------------------------------------


class TestTensorMemoryLayout:
    def test_memory_layout_is_set(self):
        t = Tensor("A", (3, 4))
        ml = t.memoryLayout()
        assert ml is not None
        assert ml.shape() == (3, 4)

    def test_aligned_stride_requires_arch(self, arch):
        # With the arch fixture (sets DenseMemoryLayout's global alignment),
        # we can request an aligned leading dimension.
        t = Tensor("A", (5, 3), alignStride=True)
        assert t.memoryLayout().alignedStride() is True


# ---------------------------------------------------------------------------
# Scalar
# ---------------------------------------------------------------------------


class TestScalar:
    def test_basic(self):
        s = Scalar("alpha")
        assert s.name() == "alpha"
        assert s.baseName() == "alpha"

    def test_scalar_group(self):
        s = Scalar("alpha(2)")
        assert s.group() == (2,)

    def test_invalid_scalar_name(self):
        with pytest.raises(ValueError):
            Scalar("0alpha")


# ---------------------------------------------------------------------------
# Tensor attributes
# ---------------------------------------------------------------------------


class TestTensorAttributes:
    """What the caller states about a tensor's data: checked like the kernel's.

    Every one of them only permits: a tensor that claims nothing is no different
    from one before there were attributes.
    """

    def test_no_attributes_is_no_claim(self):
        attrs = Tensor("A", (2, 2)).attributes()
        assert attrs.timeInvariant is False
        assert attrs.padded is None
        assert attrs.as_dict() == {}
        assert attrs == TensorAttributes()

    def test_a_tensor_can_claim_to_stay_the_same_over_the_time_loop(self):
        star = Tensor("star", (9, 9), attrs={"temporal": "invariant"})
        assert star.attributes().timeInvariant is True
        assert star.attributes().as_dict() == {"temporal": "invariant"}

    def test_an_unknown_attribute_is_rejected_with_the_known_ones(self):
        # A misspelt claim does nothing, and nothing tells it from a claim
        # that was never made.
        with pytest.raises(ValueError, match=r"'temporl'.*known are 'padded', 'temporal'"):
            Tensor("A", (2, 2), attrs={"temporl": "invariant"})

    def test_a_value_the_attribute_does_not_take_is_rejected(self):
        with pytest.raises(ValueError, match=r"'temporal' takes 'invariant', not 'constant'"):
            Tensor("A", (2, 2), attrs={"temporal": "constant"})

    def test_attributes_can_be_set_after_construction(self):
        # A parser makes most of SeisSol's matrices, and it takes none.
        star = Tensor("star(0)", (9, 9))
        star.setAttributes({"temporal": "invariant"})
        assert star.attributes().timeInvariant is True
        star.setAttributes(None)
        assert star.attributes().as_dict() == {}

    def test_setting_them_is_checked_as_well(self):
        with pytest.raises(ValueError, match="'temporl'"):
            Tensor("A", (2, 2)).setAttributes({"temporl": "invariant"})

    def test_a_temporary_cannot_stay_the_same_over_the_time_loop(self):
        # It lives for one call.
        with pytest.raises(ValueError, match="temporary"):
            Tensor("T", (2, 2), temporary=True, attrs={"temporal": "invariant"})

    @pytest.mark.parametrize("size", [16, 32, 64, 128])
    def test_a_tensor_can_claim_the_rest_of_its_last_block(self, size):
        trace = Tensor("trace", (10, 9), attrs={"padded": size})
        assert trace.attributes().padded == size
        assert trace.attributes().as_dict() == {"padded": size}
        assert not trace.attributes().timeInvariant
        # Whoever allocates the memory sees to it: the tensor is no larger.
        assert trace.memoryLayout().requiredReals() == 90

    @pytest.mark.parametrize("size, singles, doubles",
                             [(None, 90, 90), (16, 92, 90), (32, 96, 92), (64, 96, 96), (128, 96, 96)])
    def test_the_room_of_a_tensor_ends_with_its_last_block(self, size, singles, doubles):
        attrs = TensorAttributes(None if size is None else {"padded": size})
        assert attrs.room(90, Datatype.F32) == singles
        assert attrs.room(90, Datatype.F64) == doubles
        assert attrs.room(0, Datatype.F64) == 0

    @pytest.mark.parametrize("size", [0, 24, "32", True])
    def test_a_block_has_one_of_the_sizes_there_are(self, size):
        with pytest.raises(ValueError, match="'padded' takes 16, 32, 64, 128, not"):
            Tensor("trace", (10, 9), attrs={"padded": size})

    def test_a_temporary_has_nothing_behind_it_to_claim(self):
        with pytest.raises(ValueError, match="temporary"):
            Tensor("T", (2, 2), temporary=True, attrs={"padded": 32})

    def test_a_tensor_can_make_both_claims(self):
        star = Tensor("star", (9, 9), attrs={"temporal": "invariant", "padded": 64})
        assert star.attributes().timeInvariant and star.attributes().padded == 64

    def test_a_scalar_takes_attributes_too(self):
        scale = Scalar("scale", attrs={"temporal": "invariant"})
        assert scale.attributes().timeInvariant is True

    def test_they_are_not_part_of_the_identity(self):
        # Set after construction, so hashing them would lose a tensor already
        # sitting in a set; and they say something about the data, not which
        # tensor this is.
        plain = Tensor("A", (2, 2))
        claimed = Tensor("A", (2, 2), attrs={"temporal": "invariant"})
        before = hash(plain)
        plain.setAttributes({"temporal": "invariant"})
        assert hash(plain) == before
        assert Tensor("A", (2, 2)) == claimed

    def test_as_dict_does_not_alias_the_input(self):
        source = {"temporal": "invariant"}
        attrs = TensorAttributes(source)
        attrs.as_dict()["temporal"] = "variant"
        source["temporal"] = "variant"
        assert attrs.timeInvariant is True

    def test_equality_is_by_content(self):
        assert TensorAttributes({"temporal": "invariant"}) == TensorAttributes({"temporal": "invariant"})
        assert TensorAttributes({"temporal": "invariant"}) != TensorAttributes()

    def test_every_known_attribute_permits(self):
        # The export lists every attribute as safe to ignore, which only holds
        # while each one permits. One that changes what the stored numbers mean
        # needs a field of its own and an interface version, not an entry here
        # (TensorAttributes, ExportGenerator); this is the place that notices.
        assert set(TensorAttributes.KNOWN) == {"padded", "temporal"}


# ---------------------------------------------------------------------------
# Collection
# ---------------------------------------------------------------------------


class TestCollection:
    def test_set_and_get(self):
        c = Collection()
        c["foo"] = Tensor("foo", (2, 2))
        assert "foo" in c
        assert c["foo"].name() == "foo"

    def test_containsName(self):
        c = Collection()
        c["A"] = Tensor("A", (2, 2))
        assert c.containsName("A")
        assert not c.containsName("B")

    def test_containsName_rejects_invalid_names(self):
        c = Collection()
        with pytest.raises(ValueError):
            c.containsName("0bad")

    def test_group_classmethod(self):
        # Collection.group returns a single int for 1-tuple groups, a
        # tuple otherwise, and () for non-grouped names.  This mirrors how
        # ``Generator.add`` dispatches ``A(0)`` vs ``A(0,1)``.
        assert Collection.group("A") == ()
        assert Collection.group("A(3)") == 3
        assert Collection.group("A(1,2)") == (1, 2)

    def test_update_merges_collections(self):
        a = Collection()
        a["A"] = Tensor("A", (2, 2))
        b = Collection()
        b["B"] = Tensor("B", (3, 3))
        a.update(b)
        assert "A" in a and "B" in a


# ---------------------------------------------------------------------------
# Literal spelling
# ---------------------------------------------------------------------------


class TestDatatypeLiteral:
    """``Datatype.literal`` turns a stored value into C++ source text.

    Its input is whatever ``Tensor.values()`` holds, and that is a string, so
    every case below has to survive the string spelling as well as the number.
    """

    @pytest.mark.parametrize("value", ["nan", float("nan")])
    def test_nan_is_routed_through_limits(self, value):
        assert Datatype.F64.literal(value) == "std::numeric_limits<double>::quiet_NaN()"

    @pytest.mark.parametrize("value", ["inf", float("inf")])
    def test_infinity_is_routed_through_limits(self, value):
        assert Datatype.F64.literal(value) == "std::numeric_limits<double>::infinity()"

    @pytest.mark.parametrize("value", ["-inf", float("-inf")])
    def test_negative_infinity_keeps_its_sign(self, value):
        assert Datatype.F64.literal(value) == "-std::numeric_limits<double>::infinity()"

    def test_single_precision_keeps_its_suffix(self):
        assert Datatype.F32.literal("0.25") == "0.25f"

    def test_integers_are_spelled_as_integers(self):
        """A float spelling in an integer array would be a narrowing error."""
        assert Datatype.I32.literal("3.0") == "static_cast<int32_t>(3LL)"

    def test_integers_saturate_at_infinity(self):
        assert Datatype.I32.literal("inf") == "std::numeric_limits<int32_t>::max()"

    @pytest.mark.parametrize(
        "value,expected", [("0.0", "false"), ("1.0", "true"), ("nan", "false")]
    )
    def test_bool_reads_the_number_not_the_string(self, value, expected):
        """Every non-empty string is truthy, so the number has to be looked at."""
        assert Datatype.BOOL.literal(value) == expected

    def test_double_round_trips(self):
        assert float(Datatype.F64.literal("0.1")) == 0.1

    @pytest.mark.parametrize("value", [
        10.030594405594405,   # a stiffness matrix entry; needs 17 digits
        0.30000000000000004,  # 0.1 + 0.2
        1.2345678901234567,
        -2.2250738585072014e-308,
        1.7976931348623157e+308,
        5e-324,
    ])
    def test_a_double_that_needs_seventeen_digits_survives(self, value):
        assert float(Datatype.F64.literal(value)) == value

    def test_every_double_survives(self):
        """Not a sample of tidy numbers: bit patterns, which is what a matrix holds."""
        import random
        import struct

        rng = random.Random(20260917)
        for _ in range(2000):
            bits = rng.getrandbits(64)
            value = struct.unpack("<d", struct.pack("<Q", bits))[0]
            if value != value or value in (float("inf"), float("-inf")):
                continue
            assert float(Datatype.F64.literal(value)) == value

    def test_a_numpy_scalar_is_spelled_as_a_number(self):
        """`repr` of a numpy scalar names its type, which is not C++."""
        import numpy as np

        literal = Datatype.F64.literal(np.float64(0.1))

        assert literal == "0.1"
        assert float(literal) == 0.1
    def test_quad_literal_goes_through_the_macro(self):
        """A bare ``q`` suffix is GCC's own dialect and is rejected under
        -std=c++17; ``f128`` is rejected by clang. The macro in Type.h carries
        whichever suffix fits the spelling ``f128_ty`` resolved to."""
        literal = Datatype.F128.literal("1.25")
        assert "YATETO_F128_C(" in literal
        assert not literal.rstrip(")").endswith("q")

    @pytest.mark.parametrize("datatype", [Datatype.F16, Datatype.BF16])
    def test_half_literals_are_cast_from_a_plain_literal(self, datatype):
        """Neither format has a literal suffix, so the value is spelled as a
        double and narrowed."""
        literal = datatype.literal("1.25")
        assert literal.startswith("static_cast<yateto::")
        assert "1.25" in literal


class TestAddressingPredicates:
    """What the codegen asks a mode, rather than which mode it is."""

    def test_the_memory_modes_are_storage(self):
        for mode in (AddressingMode.DIRECT, AddressingMode.STRIDED,
                     AddressingMode.INDIRECT):
            assert mode.hasStorage()
            assert not mode.isPassedByValue()

    def test_a_by_value_mode_is_not_storage(self):
        assert not AddressingMode.SCALAR.hasStorage()
        assert AddressingMode.SCALAR.isPassedByValue()

    def test_a_tensor_that_states_no_mode_has_storage(self):
        assert Tensor('A', (2, 2)).hasStorage()

    def test_a_scalar_has_no_storage(self):
        assert not Scalar('a').hasStorage()
        assert Scalar('a').isPassedByValue()


class TestTensorIdentityAcrossNamespaces:
    """Two tensor sets, one per target, is two tensors and not one."""

    def _pair(self):
        return (Tensor("kDivM", (10, 10), namespace="cpu"),
                Tensor("kDivM", (10, 10), namespace="gpu"))

    def test_the_namespace_tells_them_apart(self):
        cpu, gpu = self._pair()

        assert cpu != gpu
        assert len({cpu, gpu}) == 2

    def test_they_keep_their_own_layout(self):
        from yateto.arch import getArchitectureIdentifiedBy
        from yateto.memory import DenseMemoryLayout

        narrow = getArchitectureIdentifiedBy("dhsw")
        wide = getArchitectureIdentifiedBy("dskx")
        cpu, gpu = self._pair()
        cpu.setMemoryLayout(DenseMemoryLayout, alignStride=True, alignmentArch=narrow)
        gpu.setMemoryLayout(DenseMemoryLayout, alignStride=True, alignmentArch=wide)

        collected = {cpu: "cpu", gpu: "gpu"}

        assert len(collected) == 2
        assert cpu.memoryLayout().stridei(1) != gpu.memoryLayout().stridei(1)

    def test_one_namespace_is_still_one_tensor(self):
        assert Tensor("kDivM", (10, 10)) == Tensor("kDivM", (10, 10))
        assert len({Tensor("kDivM", (10, 10)), Tensor("kDivM", (10, 10))}) == 1

    def test_a_shape_still_tells_them_apart(self):
        assert Tensor("a", (4, 4), namespace="cpu") != Tensor("a", (4, 5), namespace="cpu")
