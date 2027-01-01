"""What yateto hands to gemmforge and chainforge.

Neither is a dependency of the test suite, so these tests check yateto's side
of the interface: the spelling of an addressing mode the forges read, the
description the fused-GEMM factory builds for them, and how a GEMM's scale
factor reaches gemmforge.
"""

import io

import pytest

from yateto import aspp, ir
from yateto.arch import useArchitectureIdentifiedBy
from yateto.ast.indices import Indices
from yateto.codegen.code import Cpp
from yateto.codegen.common import BatchedOperationsAux
from yateto.codegen.fused_gemms import chain
from yateto.description import IndexedTensorDescription
from yateto.memory import DenseMemoryLayout, MemoryLayout
from yateto.type import AddressingMode, Datatype


class Term:
    def __init__(self, addressing=None, is_compute_constant=False, is_temporary=False):
        self.addressing = addressing
        self.is_compute_constant = is_compute_constant
        self.is_temporary = is_temporary


class TestForgeAddressing:
    """gemmforge and chainforge name the modes as strings of their own."""

    @pytest.mark.parametrize('term, spelled', [
        (Term(is_compute_constant=True), 'none'),
        (Term(is_temporary=True), 'strided'),
        (Term(), 'pointer_based'),
        (Term(addressing=AddressingMode.DIRECT), 'none'),
        (Term(addressing=AddressingMode.STRIDED), 'strided'),
        (Term(addressing=AddressingMode.INDIRECT), 'pointer_based'),
    ])
    def test_the_modes_they_read_are_spelled_their_way(self, term, spelled):
        assert BatchedOperationsAux.forge_addressing(term) == spelled

    @pytest.mark.parametrize('mode', [AddressingMode.SCALAR, AddressingMode.IMMEDIATE])
    def test_a_mode_they_cannot_read_is_refused(self, mode):
        with pytest.raises(ValueError, match='cannot read an operand addressed as'):
            BatchedOperationsAux.forge_addressing(Term(addressing=mode))


class TestFusedGemmsDescription:
    """A chain of GEMMs is described the way the generators iterate it."""

    def test_the_generator_gets_the_products_as_they_are_stated(self, monkeypatch):
        seen = {}

        class Generator:
            def generate(self, cpp, routineCache):
                return 0

        def generator(arch, descr, gemm_cfg, target, attrs=None):
            seen['descr'] = descr
            return Generator()

        monkeypatch.setattr(chain, 'available', lambda gemm_cfg, target: True)
        monkeypatch.setattr(chain, 'generator', generator)

        def operand(name, indices, temporary=False):
            return IndexedTensorDescription(name, Indices(indices, (4, 4)), DenseMemoryLayout((4, 4)),
                                            aspp.dense((4, 4)), is_temporary=temporary, datatype=Datatype.F64)

        def product(result, left, right, **kwargs):
            return ir.LoopOverGEMM(result, [left, right], generator=Generator(), **kwargs)

        arch = useArchitectureIdentifiedBy('dhsw', 'dsm_86', 'cuda')
        T = operand('_tmp0', 'il', temporary=True)
        first = product(T, operand('A', 'ik'), operand('B', 'kl'))
        last = product(operand('D', 'ij'), T, operand('C', 'lj'), alpha=2.0, add=True)
        region = chain.fuseChains(ir.Region([first, last]), arch, None, 'gpu')
        fused, = region
        assert isinstance(fused, ir.FusedGEMMs)
        assert list(seen['descr']) == [first, last] and seen['descr'].last is last
        assert seen['descr'].datatype == Datatype.F64
        assert fused.result.name == 'D' and fused.add and fused.alpha == 2.0


class TestGemmForgeFactors:
    """How a GEMM's scale factor reaches gemmforge.

    gemmforge spells the name of a routine with int(alpha), and takes a factor
    it cannot spell so by the name of an argument. A stand-in records what it
    is handed and names the routine the same way.
    """

    @pytest.fixture
    def forge(self, monkeypatch):
        import sys
        import types
        from yateto.codegen.gemm import gemmgen

        seen = {}

        class Generator:
            def __init__(self, vm):
                pass

            def set(self, transA, transB, a, b, c, alpha, beta):
                seen['alpha'] = alpha

            def get_base_name(self):
                return f'gemm_alpha_{int(seen["alpha"])}'

        class VM:
            def get_headers(self):
                return []

        fake = types.ModuleType('gemmforge')
        fake.YatetoInterface = types.SimpleNamespace(produce_dense_matrix=lambda *args, **kwargs: None)
        fake.vm_factory = lambda *args, **kwargs: VM()
        fake.GemmGenerator = Generator
        fake.GenerationError = RuntimeError
        monkeypatch.setitem(sys.modules, 'gemmforge', fake)
        monkeypatch.setattr(gemmgen, 'gf_spec', True)
        yield seen
        MemoryLayout.DEFAULT_ALIGNMENT_ARCH = None

    def call(self, statement):
        from yateto import Tensor
        from yateto.ast.cost import BoundingBoxCostEstimator
        from yateto.codegen.cache import RoutineCache
        from yateto.codegen.datacache import DataCache
        from yateto.codegen.visitor import OptimizedKernelGenerator
        from yateto.gemm_configuration import GemmForge, GeneratorCollection
        from yateto.generator import Kernel

        arch = useArchitectureIdentifiedBy('dhsw', 'dsm_86', 'cuda')
        A, B, C = (Tensor(name, (8, 8)) for name in 'ABC')
        kernel = Kernel('k', statement(A, B, C), target='gpu')
        kernel.prepareUntilUnitTest(arch)
        kernel.prepareUntilCodeGen(BoundingBoxCostEstimator, productsAsGemms=True)
        outline = OptimizedKernelGenerator(arch, RoutineCache(), DataCache(), {}).generateKernelOutline(
            kernel.nonZeroFlops, kernel.cfg, GeneratorCollection([GemmForge(arch)]), 'gpu')
        return next(line for line in outline.function.splitlines() if 'gemm_alpha' in line).strip()

    def test_a_factor_known_now_is_part_of_the_routine(self, forge):
        call = self.call(lambda A, B, C: C['ij'] <= 2.0 * A['ik'] * B['kj'])
        assert forge['alpha'] == 2.0 and call.startswith('gemm_alpha_2(const_cast')

    def test_a_factor_known_at_run_time_is_an_argument(self, forge):
        from yateto import Scalar
        call = self.call(lambda A, B, C: C['ij'] <= Scalar('s') * A['ik'] * B['kj'])
        assert int(forge['alpha']) == 0 and forge['alpha'] == 'alpha'
        assert call.startswith('gemm_alpha_0(s, ')

    def test_so_is_a_negative_one(self, forge):
        # its value would spell a minus into the routine's name
        call = self.call(lambda A, B, C: C['ij'] <= -2.0 * A['ik'] * B['kj'])
        assert forge['alpha'] == 'alpha'
        assert call.startswith('gemm_alpha_0(-2.0, ')


class TestChainForgeFactors:
    """How the scale factor of a chain of GEMMs reaches chainforge.

    chainforge writes a number into the kernel. It takes anything else by the
    name of an argument, and joins the arguments of its call as strings. A
    stand-in does the same.
    """

    @pytest.fixture
    def forge(self, monkeypatch):
        import sys
        from types import SimpleNamespace
        from unittest.mock import MagicMock
        from yateto.codegen.fused_gemms.factory import GBSpec

        seen = {}

        class Generator:
            def __init__(self, gemms, context):
                seen['factors'] = [gemm.alpha for gemm in gemms]

            def register(self):
                pass

            def get_base_name(self):
                return 'chain'

            def generate_call_site(self, matrices, offsets, alpha, beta, *rest):
                factors = [factor for factor in (alpha, beta) if not isinstance(factor, float)]
                return f'chain({", ".join(factors + list(matrices.values()))});'

        common = MagicMock(GemmDescr=lambda alpha, **_: SimpleNamespace(alpha=alpha, compute_flops=lambda: 0))
        for name, module in {'chainforge': MagicMock(),
                             'chainforge.interfaces': MagicMock(),
                             'chainforge.common': common,
                             'chainforge.backend': MagicMock(),
                             'chainforge.backend.generator': MagicMock(Generator=Generator)}.items():
            monkeypatch.setitem(sys.modules, name, module)
        # what imports chainforge does so again, here and after the test
        monkeypatch.delitem(sys.modules, 'yateto.codegen.fused_gemms.external_generator', raising=False)
        monkeypatch.setattr(GBSpec, 'gb_spec', True)
        yield seen
        sys.modules.pop('yateto.codegen.fused_gemms.external_generator', None)
        MemoryLayout.DEFAULT_ALIGNMENT_ARCH = None

    def call(self, factor):
        from yateto import Tensor
        from yateto.ast.cost import FusedGemmsBoundingBoxCostEstimator
        from yateto.codegen.cache import RoutineCache
        from yateto.codegen.datacache import DataCache
        from yateto.codegen.visitor import OptimizedKernelGenerator
        from yateto.gemm_configuration import GemmForge, GeneratorCollection
        from yateto.generator import Kernel

        arch = useArchitectureIdentifiedBy('dhsw', 'dsm_86', 'cuda')
        A, B, C, D = (Tensor(name, (8, 8)) for name in 'ABCD')
        kernel = Kernel('k', D['ij'] <= factor * A['ik'] * B['kl'] * C['lj'], target='gpu')
        kernel.prepareUntilUnitTest(arch)
        kernel.prepareUntilCodeGen(FusedGemmsBoundingBoxCostEstimator, True, True)
        outline = OptimizedKernelGenerator(arch, RoutineCache(), DataCache(), {}).generateKernelOutline(
            kernel.nonZeroFlops, kernel.cfg, GeneratorCollection([GemmForge(arch)]), 'gpu')
        return next(line for line in outline.function.splitlines() if 'chain(' in line).strip()

    @pytest.mark.parametrize('factor', [2.0, 2])
    def test_a_number_is_part_of_the_kernel(self, forge, factor):
        call = self.call(factor)
        assert forge['factors'] == [1.0, 2.0] and '2' not in call

    @pytest.mark.parametrize('name', ['s', 's(1)'])
    def test_a_factor_known_at_run_time_is_an_argument(self, forge, name):
        from yateto import Scalar
        call = self.call(Scalar(name))
        assert forge['factors'] == [1.0, 'alpha'] and call.startswith(f'chain({name}, ')
