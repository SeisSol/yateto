"""
Tests for ``yateto.generator`` - the orchestrator that ties everything
together.

``Generator`` is the user-facing top-level object.  Users call
``g.add("mykernel", C['ij'] <= A['ik'] * B['kj'])`` to register kernels
and ``g.generate(outdir)`` to spit out C++.  Between those two,
``Kernel`` objects carry the ASTs and run them through
``prepareUntilUnitTest`` and ``prepareUntilCodeGen``.

These tests exercise the Python side of that pipeline - stopping
**before** any C++ emission - so they can run without a compiler
toolchain.  The C++ generation side is tested by the GitHub Actions
``yateto-cpu.yml`` workflow.
"""
from __future__ import annotations

import os
import tempfile

import pytest

from yateto import Tensor, Generator, simpleParameterSpace, parameterSpaceFromRanges
from yateto.generator import Kernel, KernelFamily


# ---------------------------------------------------------------------------
# Kernel name validation
# ---------------------------------------------------------------------------


class TestKernelNames:
    @pytest.mark.parametrize(
        "name",
        ["matmul", "K1", "my_kernel", "foo0", "A"],
    )
    def test_valid_names(self, name):
        assert Kernel.isValidName(name)

    @pytest.mark.parametrize(
        "name",
        ["0foo", "foo(1)", "foo-bar", ""],
    )
    def test_invalid_names(self, name):
        assert not Kernel.isValidName(name)


class TestKernelFamilyNames:
    @pytest.mark.parametrize(
        "name",
        ["family(0)", "family(1)", "kfam(12)"],
    )
    def test_valid_family_names(self, name):
        # A KernelFamily name must be ``<base>(<nat>)``.
        assert KernelFamily.isValidName(name)

    @pytest.mark.parametrize(
        "name",
        ["family", "family()", "family(0,1)"],
    )
    def test_invalid_family_names(self, name):
        # Note: ``family(0,1)`` is a *tensor* group name, not a family
        # name.  Family names have exactly one parenthesised nat.
        assert not KernelFamily.isValidName(name)


# ---------------------------------------------------------------------------
# Kernel construction & prepareUntilUnitTest
# ---------------------------------------------------------------------------


class TestKernelPreparation:
    def test_construction_stores_ast_as_list(self):
        A = Tensor("A", (4, 4))
        B = Tensor("B", (4, 4))
        C = Tensor("C", (4, 4))
        kernel = Kernel("k", C["ij"] <= A["ik"] * B["kj"])
        # Internally the AST is always stored as a list (even for a
        # single-statement kernel).
        assert isinstance(kernel.ast, list)
        assert len(kernel.ast) == 1

    def test_construction_accepts_list_of_asts(self):
        A = Tensor("A", (4, 4))
        B = Tensor("B", (4, 4))
        C = Tensor("C", (4, 4))
        ast_list = [
            C["ij"] <= A["ij"],
            B["ij"] <= C["ij"],
        ]
        kernel = Kernel("k", ast_list)
        assert len(kernel.ast) == 2

    def test_default_target_is_cpu(self):
        A = Tensor("A", (2, 2))
        kernel = Kernel("k", A["ij"] <= A["ij"])
        assert kernel.target == "cpu"

    def test_rejects_invalid_target(self):
        A = Tensor("A", (2, 2))
        with pytest.raises(ValueError, match="target platform"):
            Kernel("k", A["ij"] <= A["ij"], target="fpga")

    def test_prepareUntilUnitTest_populates_cfg(self, arch):
        A = Tensor("A", (4, 4))
        B = Tensor("B", (4, 4))
        C = Tensor("C", (4, 4))
        kernel = Kernel("k", C["ij"] <= A["ik"] * B["kj"])
        assert kernel.cfg is None
        kernel.prepareUntilUnitTest(arch)
        # After prepare, cfg is populated: the statements the kernel is made
        # of, in the order they run.
        assert kernel.cfg is not None
        assert all(action.result is not None for action in kernel.cfg)

    def test_prepareUntilCodeGen_populates_nonzero_flops(self, arch):
        from yateto.ast.cost import BoundingBoxCostEstimator
        A = Tensor("A", (8, 8))
        B = Tensor("B", (8, 8))
        C = Tensor("C", (8, 8))
        kernel = Kernel("k", C["ij"] <= A["ik"] * B["kj"])
        kernel.prepareUntilUnitTest(arch)
        kernel.prepareUntilCodeGen(BoundingBoxCostEstimator)
        # The exact flop count for a dense 8x8 matmul is 960 - same
        # value we pinned down in test_ast_visitor.
        assert kernel.nonZeroFlops == 960

    def test_statements_shared_by_two_kernels_are_optimized_once_each(self, arch):
        # The same statements added to two kernels -- as for one kernel per
        # target -- must not be optimized twice: the passes rewrite the AST in
        # place, and the second kernel would permute the operand of the GEMM
        # the first one built, leaving its transposition flag stale.
        import numpy as np
        import yateto.functions as yf
        from yateto.ast.cost import BoundingBoxCostEstimator
        from yateto.ast.node import LoopOverGEMM

        N = 35
        Q = Tensor("Q", (N, 11), alignStride=True)
        epsInit = Tensor("epsInit", (6,))
        voigt = Tensor("voigt", (6,), np.array([1.0, 1.0, 1.0, 2.0, 2.0, 2.0]))
        eps = Tensor("eps", (N, 6), alignStride=True, temporary=True)
        i2 = Tensor("i2", (N,), alignStride=True, temporary=True)
        statements = [
            eps["lc"] <= yf.add(Q["lc"].subslice("c", 0, 6), epsInit["c"]),
            i2["l"] <= yf.mul(eps["lc"], eps["lc"]) * voigt["c"],
        ]
        kernels = [Kernel("first", statements), Kernel("second", statements)]
        # the order Generator.generate prepares them in
        for kernel in kernels:
            kernel.prepareUntilUnitTest(arch)
        for kernel in kernels:
            kernel.prepareUntilCodeGen(BoundingBoxCostEstimator)

        def nodes(node):
            yield node
            for child in node:
                yield from nodes(child)

        owned = [{id(n) for ast in kernel.ast for n in nodes(ast)} for kernel in kernels]
        assert not owned[0] & owned[1]
        gemms = [n for kernel in kernels for ast in kernel.ast for n in nodes(ast)
                 if isinstance(n, LoopOverGEMM)]
        assert len(gemms) == 2
        for gemm in gemms:
            A = gemm.leftTerm().indices
            assert gemm.transA() == (A.find(gemm._m[0]) > A.find(gemm._k[0]))


# ---------------------------------------------------------------------------
# Prefetch argument
# ---------------------------------------------------------------------------


class TestKernelPrefetch:
    def test_accepts_tensor(self):
        A = Tensor("A", (4, 4))
        P = Tensor("P", (4, 4))
        kernel = Kernel("k", A["ij"] <= A["ij"], prefetch=P)
        # kernel.prefetch() is stored as a list internally.
        assert kernel.prefetch() == [P]

    def test_accepts_list_of_tensors(self):
        A = Tensor("A", (4, 4))
        P1 = Tensor("P1", (4, 4))
        P2 = Tensor("P2", (4, 4))
        kernel = Kernel("k", A["ij"] <= A["ij"], prefetch=[P1, P2])
        assert kernel.prefetch() == [P1, P2]

    def test_rejects_invalid_prefetch(self):
        A = Tensor("A", (4, 4))
        with pytest.raises(ValueError, match="Prefetch must"):
            Kernel("k", A["ij"] <= A["ij"], prefetch="some string")


# ---------------------------------------------------------------------------
# Parameter spaces (helpers)
# ---------------------------------------------------------------------------


class TestParameterSpace:
    def test_simple_parameter_space(self):
        # simpleParameterSpace(a, b) -> cartesian product range(a) x range(b)
        ps = simpleParameterSpace(2, 3)
        assert len(ps) == 6
        assert (0, 0) in ps
        assert (1, 2) in ps
        assert (1, 3) not in ps

    def test_parameter_space_from_ranges(self):
        ps = parameterSpaceFromRanges([0, 2], [1, 3])
        assert sorted(ps) == [(0, 1), (0, 3), (2, 1), (2, 3)]


# ---------------------------------------------------------------------------
# Generator - registration
# ---------------------------------------------------------------------------


class TestGeneratorRegistration:
    def test_add_kernel(self, arch):
        A = Tensor("A", (4, 4))
        B = Tensor("B", (4, 4))
        C = Tensor("C", (4, 4))
        g = Generator(arch)
        g.add("matmul", C["ij"] <= A["ik"] * B["kj"])
        assert len(g.kernels()) == 1
        assert g.kernels()[0].name == "matmul"

    def test_add_family_member_creates_family(self, arch):
        A = Tensor("A", (4, 4))
        B = Tensor("B", (4, 4))
        C = Tensor("C", (4, 4))
        g = Generator(arch)
        # "foo(0)" is a family-indexed kernel; the generator should detect
        # that and create a ``KernelFamily`` rather than a single Kernel.
        g.add("foo(0)", C["ij"] <= A["ij"] + B["ij"])
        g.add("foo(1)", C["ij"] <= A["ij"] - B["ij"])
        # foo(0) and foo(1) both belong to the "foo" family.
        assert len(g.kernels()) == 2
        # Family dispatches by internal renaming: we don't see "foo(0)"
        # as a top-level kernel.
        assert not any(k.name == "foo(0)" for k in g.kernels())

    def test_add_rejects_invalid_kernel_name(self, arch):
        A = Tensor("A", (4, 4))
        g = Generator(arch)
        with pytest.raises(ValueError, match="Kernel name invalid"):
            g.add("0bad", A["ij"] <= A["ij"])

    def test_arch_is_attached(self, arch):
        g = Generator(arch)
        assert g.arch() is arch


# ---------------------------------------------------------------------------
# KernelFamily
# ---------------------------------------------------------------------------


class TestKernelFamily:
    def test_linear_dispatch_math(self):
        # The family's linear index formula: index = sum_i p_i * stride_i
        # Used to map a multi-index group to a single numeric id.
        stride = (1, 3, 9)
        assert KernelFamily.linear(stride, (0, 0, 0)) == 0
        assert KernelFamily.linear(stride, (1, 0, 0)) == 1
        assert KernelFamily.linear(stride, (0, 1, 0)) == 3
        assert KernelFamily.linear(stride, (1, 1, 1)) == 1 + 3 + 9

    def test_family_base_name(self):
        assert KernelFamily.baseName("foo(3)") == "foo"

    def test_family_group_extraction(self):
        assert KernelFamily.group("foo(5)") == 5

    def test_stride_default(self):
        f = KernelFamily()
        assert f.stride() == (1,)


# ---------------------------------------------------------------------------
# Generator.generate smoke test
# ---------------------------------------------------------------------------


class TestGeneratorGenerateSmoke:
    """``Generator.generate`` emits C++ files.  We don't compile them
    here, but the call should run end-to-end without error on a simple
    kernel and the expected output files must materialise.
    """

    def test_generate_writes_expected_files(self, arch, tmp_path):
        A = Tensor("A", (8, 8))
        B = Tensor("B", (8, 8))
        C = Tensor("C", (8, 8))
        g = Generator(arch)
        g.add("matmul", C["ij"] <= A["ik"] * B["kj"])
        g.generate(str(tmp_path))

        # These are the canonical files emitted by the generator.
        # (The exact list is documented in ``Generator.FileNames``.)
        expected = {
            "tensor.h",
            "tensor.cpp",
            "init.h",
            "init.cpp",
            "kernel.h",
            "kernel.cpp",
        }
        present = set(os.listdir(str(tmp_path)))
        missing = expected - present
        assert not missing, f"missing files: {missing}"

    def test_generate_writes_kernel_class(self, arch, tmp_path):
        # Regression: the generated ``kernel.h`` must declare a struct
        # named like our kernel.  This catches gross breakage in the
        # codegen without requiring a C++ compiler.
        A = Tensor("A", (8, 8))
        B = Tensor("B", (8, 8))
        C = Tensor("C", (8, 8))
        g = Generator(arch)
        g.add("matmul", C["ij"] <= A["ik"] * B["kj"])
        g.generate(str(tmp_path))

        kernel_h = (tmp_path / "kernel.h").read_text()
        # The generator emits a ``struct matmul`` in a ``namespace kernel``.
        assert "matmul" in kernel_h
        assert "namespace kernel" in kernel_h or "kernel::" in kernel_h


class TestGroupedTemporaries:
    """A temporary that belongs to a group is a local pointer like any other.

    Its name was its tensor's -- `T(0)` -- which reads a member of a group
    where the tensor is handed to the kernel, but declares a function where it
    is a local: `double* T(0);`. Kernel and unit test failed to compile alike.
    """

    N = 4

    def generate(self, tmp_path, build):
        from yateto.arch import useArchitectureIdentifiedBy
        from yateto.gemm_configuration import GeneratorCollection
        g = Generator(useArchitectureIdentifiedBy('dhsw'))
        build(g)
        g.generate(str(tmp_path), gemm_cfg=GeneratorCollection([]))
        return {p.name: p.read_text() for p in tmp_path.iterdir() if p.is_file()}

    def tensors(self):
        N = self.N
        A = Tensor('A', (N, N))
        C = Tensor('C', (N, N))
        M = [Tensor(f'M({i})', (N, N)) for i in range(2)]
        T = [Tensor(f'T({i})', (N, N), temporary=True) for i in range(2)]
        return A, C, M, T

    def test_the_group_is_part_of_the_local_name(self, tmp_path):
        A, C, M, T = self.tensors()
        files = self.generate(tmp_path, lambda g: g.add('k', [
            T[0]['ij'] <= M[0]['ik'] * A['kj'],
            T[1]['ij'] <= M[1]['ik'] * A['kj'],
            C['ij'] <= T[0]['ik'] * T[1]['kj']]))
        for name in ('kernel.cpp', 'KernelTest.t.h'):
            assert 'double* T_0;' in files[name], name
            assert 'double* T_1;' in files[name], name
            assert 'T(0)' not in files[name] and 'T(1)' not in files[name], name
        # a group handed to the kernel keeps its accessor
        assert '= M(0);' in files['kernel.cpp']

    def test_in_a_family_too(self, tmp_path):
        A, C, M, T = self.tensors()
        files = self.generate(tmp_path, lambda g: g.addFamily(
            'fam', simpleParameterSpace(2),
            lambda i: [T[i]['ij'] <= M[i]['ik'] * A['kj'], C['ij'] <= T[i]['ik'] * A['kj']]))
        assert 'double* T_0;' in files['kernel.cpp']
        assert 'double* T_1;' in files['kernel.cpp']

    def test_a_tensor_called_what_the_temporary_is_called_is_refused(self, tmp_path):
        A, C, M, T = self.tensors()
        clash = Tensor('T_0', (self.N, self.N))
        with pytest.raises(ValueError, match='"T_0" is used with two different kinds'):
            self.generate(tmp_path, lambda g: g.add('k', [
                T[0]['ij'] <= A['ik'] * clash['kj'], C['ij'] <= T[0]['ij']]))


class TestTemporaryWrittenThroughViews:
    """A temporary written a window at a time is one buffer.

    The buffer was looked up by the window a store writes, and two windows of
    one temporary are two different views of it: the second window got a
    buffer of its own, the pointer was declared once per window -- which does
    not compile -- and a read of the whole temporary saw only the windows
    stored into the buffer it was pointed at last.
    """

    N = 4

    def generate(self, tmp_path, build):
        from yateto.arch import useArchitectureIdentifiedBy
        from yateto.gemm_configuration import GeneratorCollection
        g = Generator(useArchitectureIdentifiedBy('dhsw'))
        build(g)
        g.generate(str(tmp_path), gemm_cfg=GeneratorCollection([]))
        return {p.name: p.read_text() for p in tmp_path.iterdir() if p.is_file()}

    def test_the_windows_share_one_buffer(self, tmp_path):
        import re
        N = self.N
        A = Tensor('A', (N, 2))
        B = Tensor('B', (N, N))
        C = Tensor('C', (N, N))
        D = Tensor('D', (2, N))
        T = Tensor('T', (N, 2), temporary=True)
        files = self.generate(tmp_path, lambda g: g.add('k', [
            T['ij'].subslice('j', 0, 1) <= A['ij'].subslice('j', 0, 1),
            T['ij'].subslice('j', 1, 2) <= B['ik'] * A['kj'].subslice('j', 1, 2),
            C['il'] <= T['ij'] * D['jl']]))
        for name in ('kernel.cpp', 'KernelTest.t.h'):
            assert files[name].count('double* T;') == 1, name
            buffers = set(re.findall(r'\bT = reinterpret_cast<double\*>\((_buffer\d+)\);', files[name]))
            assert len(buffers) == 1, (name, buffers)


class TestCostEstimatorPerTarget:
    """Which estimator a kernel is reassociated with.

    A machine that runs one contraction at a time and one that runs thousands
    do not agree about which of two orderings is cheaper, so they need not be
    given the same estimator.
    """

    @staticmethod
    def _estimators():
        """Two that disagree: one counts the box, one counts the shape."""
        from yateto.ast.cost import BoundingBoxCostEstimator, ShapeCostEstimator

        return BoundingBoxCostEstimator, ShapeCostEstimator

    def test_one_estimator_covers_every_target(self):
        from yateto.generator import costEstimatorFor

        box, _ = self._estimators()

        assert costEstimatorFor(box, 'cpu') is box
        assert costEstimatorFor(box, 'gpu') is box

    def test_a_mapping_covers_them_apart(self):
        from yateto.generator import costEstimatorFor

        box, shape = self._estimators()
        given = {'cpu': box, 'gpu': shape}

        assert costEstimatorFor(given, 'cpu') is box
        assert costEstimatorFor(given, 'gpu') is shape

    def test_a_target_left_out_of_a_mapping_is_refused(self):
        from yateto.generator import costEstimatorFor

        box, _ = self._estimators()

        with pytest.raises(ValueError, match='gpu'):
            costEstimatorFor({'cpu': box}, 'gpu')

    def test_each_kernel_takes_the_one_for_its_own_target(self, tmp_path):
        import numpy as np

        from yateto import Generator, Tensor, useArchitectureIdentifiedBy
        from yateto.ast.cost import BoundingBoxCostEstimator
        from yateto.gemm_configuration import GeneratorCollection

        arch = useArchitectureIdentifiedBy('dhsw', 'dsm_86', 'cuda')

        seen = []

        class Watching(BoundingBoxCostEstimator):
            target = None

            def __init__(self, *args, **kwargs):
                seen.append(type(self).target)
                super().__init__(*args, **kwargs)

        forCpu = type('ForCpu', (Watching,), {'target': 'cpu'})
        forGpu = type('ForGpu', (Watching,), {'target': 'gpu'})

        A, B, C = (Tensor('A', (8, 8), np.eye(8)), Tensor('B', (8, 8)),
                   Tensor('C', (8, 8)))
        g = Generator(arch)
        g.add('host', C['ij'] <= A['ik'] * B['kj'], target='cpu')
        g.add('device', C['ij'] <= A['ik'] * B['kj'], target='gpu')
        g.generate(str(tmp_path), gemm_cfg=GeneratorCollection([]),
                   cost_estimator={'cpu': forCpu, 'gpu': forGpu})

        assert 'cpu' in seen
        assert 'gpu' in seen


class TestGeneratorCollection:
    """What the collection hands out reaches the generated file.

    The headers a tool asks for are written into the kernel source, so the
    order the tools come back in is part of the output. Two runs of the same
    generator that differ in it produce two different files and defeat every
    cache downstream.
    """

    class _Tool:
        def __init__(self, name):
            self.name = name
            self.includes = [f'{name}.h']

        def supported(self, *args, **kwargs):
            return True

        def preference(self, *args, **kwargs):
            return len(self.name)

    def test_the_tools_that_took_a_product_keep_the_order_they_took_one_in(self):
        from yateto.gemm_configuration import GeneratorCollection
        tools = [self._Tool(name) for name in ('a', 'bb', 'ccc')]
        arguments = (8, 8, 8, False, False, False, False, 1.0, 0.0, True, True,
                     None, None, None, 'cpu')
        for order in ([2, 0, 1], [1, 2, 0]):
            collection = GeneratorCollection([tools[position] for position in order])
            # each call picks the tool with the highest preference among those
            # the collection was given, so taking one away picks the next
            picked = []
            while collection.gemmTools:
                picked.append(collection.getGemmTool(*arguments))
                collection.gemmTools = [tool for tool in collection.gemmTools
                                        if tool is not picked[-1]]
            assert list(collection.selected) == picked
