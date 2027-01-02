# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: BSD-3-Clause

"""A device layout rule: how a build lays out its tensors for the device code
generator that states it.

The rule's author is the exporter (`device_layout_rule(arch)`, read through
`ExportFactory.layoutRuleOf`), and a build opts into it by handing it to its
architecture (`Architecture.setLayoutRule`) before it declares a tensor. A
tensor that aligns then pads its columns to the rule's `columns` and rounds
its element's storage up to the rule's `base`, on the host and the device
alike; one that does not align stays as it is. The host kernels take the
narrower columns as given: their generators are asked about the host's width,
and LIBXSMM is kept off an operand that is not aligned to it. Without a rule
every build is laid out as it was.
"""

import re

import numpy as np
import pytest

from yateto import Generator, GlobalRoutineCache, Tensor
from yateto.arch import Alignment, LayoutRule, useArchitectureIdentifiedBy
from yateto.ast.indices import BoundingBox, Range
from yateto.codegen.factory import ExportFactory, ExportGenerator
from yateto.codegen.gemm.factory import Description
from yateto.codegen.common import TensorDescription
from yateto.gemm_configuration import (DENSE, LIBXSMM, LIBXSMM_JIT, Eigen, GeneratorCollection,
                                       PSpaMM)
from yateto.memory import (AlignedCSCMemoryLayout, AlignedPatternMemoryLayout, DenseMemoryLayout,
                           MemoryLayout)
from yateto.type import AddressingMode, Datatype

RULE = LayoutRule(16, 64)


@pytest.fixture(autouse=True)
def _hermetic():
  yield
  MemoryLayout.DEFAULT_ALIGNMENT_ARCH = None


def _arch(rule=RULE, host='hsw', precision='s'):
  return useArchitectureIdentifiedBy(precision + host, precision + 'sm_86', 'cuda', layoutRule=rule)


def _exporter(declares=True, stated=RULE.asDict()):
  """An exporter class that records what it is handed and states `stated`."""

  class Exporter(ExportGenerator):
    DEVICE_LAYOUTS = declares
    descriptions = []

    @classmethod
    def device_layout_rule(cls, arch):
      return stated

    def add_kernel(self, description):
      Exporter.descriptions.append(description)

    def generate(self, cpp, cache):
      cpp('// collected')

  return Exporter


def _generate(tmp_path, arch, kernels, exporter=None, tools=(), cache=None):
  generator = Generator(arch)
  for name, ast, target in kernels:
    generator.add(name, ast, target=target)
  generator.generate(str(tmp_path), gemm_cfg=GeneratorCollection(list(tools)),
                     routine_exporters={} if exporter is None else {'gpu': exporter},
                     routine_cache=cache, unit_tests=())
  return {path.name: path.read_text() for path in tmp_path.iterdir() if path.is_file()}


class TestTheRule:
  def test_its_numbers(self):
    assert RULE.asDict() == {'columns': 16, 'base': 64}
    assert LayoutRule.fromDict({'base': 64, 'columns': 16}) == RULE
    assert RULE.alignment(4) == Alignment(16, 4, 64)

  @pytest.mark.parametrize('stated', [{'columns': 16}, {'columns': 16, 'base': 64, 'scale': 1},
                                      [16, 64]])
  def test_a_mapping_other_than_its_two_keys_is_refused(self, stated):
    with pytest.raises(ValueError, match='exactly columns, base'):
      LayoutRule.fromDict(stated)

  @pytest.mark.parametrize('columns,base', [(16, 40), (0, 64), (16.0, 64), (True, 64)])
  def test_numbers_that_cannot_lay_out_are_refused(self, columns, base):
    with pytest.raises(ValueError):
      LayoutRule(columns, base)


class TestTheArchitecture:
  def test_without_a_rule_the_layouts_align_to_it(self):
    arch = _arch(rule=None)
    assert arch.layoutRule is None
    assert arch.layoutAlignment() is arch
    assert arch.cpuAlignment() is arch
    assert MemoryLayout.DEFAULT_ALIGNMENT_ARCH is arch

  def test_with_a_rule_they_align_to_its_width(self):
    arch = _arch()
    assert arch.layoutAlignment() == Alignment(16, 4, 64)
    assert MemoryLayout.DEFAULT_ALIGNMENT_ARCH == Alignment(16, 4, 64)
    assert arch.cpuAlignment() is arch.hostAlignment
    assert arch.cpuAlignment().alignment == 32

  def test_a_build_for_the_host_alone_has_none(self):
    with pytest.raises(ValueError, match='host alone'):
      useArchitectureIdentifiedBy('shsw', layoutRule=RULE)

  def test_a_rule_is_a_layout_rule(self):
    with pytest.raises(ValueError, match='LayoutRule'):
      _arch(rule={'columns': 16, 'base': 64})


class TestTheLayouts:
  def test_an_aligned_tensor_pads_its_columns_to_the_rule(self):
    _arch()
    Q = Tensor('Q', (20, 9), alignStride=True)
    layout = Q.memoryLayout()
    assert layout.bboxi(0) == Range(0, 20)
    assert layout.alignedStride()
    # 180 entries, rounded up to 16 single-precision values: 768 bytes
    assert layout.requiredReals() == 192
    assert layout.roundsElements()

  def test_and_without_the_rule_to_the_device_s_width(self):
    _arch(rule=None)
    layout = Tensor('Q', (20, 9), alignStride=True).memoryLayout()
    assert layout.bboxi(0) == Range(0, 32)
    assert layout.requiredReals() == 288
    assert not layout.roundsElements()

  def test_a_tensor_that_does_not_align_stays_as_it_is(self):
    _arch()
    layout = Tensor('X', (20, 9)).memoryLayout()
    assert layout.bboxi(0) == Range(0, 20)
    assert layout.requiredReals() == 180
    assert not layout.roundsElements()

  def test_in_double_precision(self):
    _arch(precision='d')
    layout = Tensor('Q', (35, 9), alignStride=True).memoryLayout()
    # 36 rows of 16 bytes each column, 324 entries, rounded up to 8 doubles
    assert layout.bboxi(0) == Range(0, 36)
    assert layout.requiredReals() == 328

  @pytest.mark.parametrize('layoutClass', [AlignedCSCMemoryLayout, AlignedPatternMemoryLayout])
  def test_an_aligned_sparse_layout_takes_blocks_of_the_rule_s_columns(self, layoutClass):
    _arch()
    pattern = np.zeros((9, 9), dtype=bool)
    pattern[0, :] = pattern[:, 0] = True
    S = Tensor('S', (9, 9), spp=pattern)
    S.setMemoryLayout(layoutClass)
    layout = S.memoryLayout()
    # column 0 whole (rows 0..8 in blocks of four: 12), the others the block of
    # row 0 (4 each): 44 entries, rounded up to 48
    assert layout.requiredReals() == 48
    assert layout.roundsElements()


class TestTheExporter:
  def test_states_the_rule_it_reads_in(self):
    assert ExportFactory.layoutRuleOf(_exporter(), _arch()) == RULE

  @pytest.mark.parametrize('exporter', [_exporter(declares=False), _exporter(stated=None), None])
  def test_or_none(self, exporter):
    assert ExportFactory.layoutRuleOf(exporter, _arch()) is None

  def test_without_the_method(self):
    class Plain(ExportGenerator):
      DEVICE_LAYOUTS = True
    assert ExportFactory.layoutRuleOf(Plain, _arch()) is None

  def test_a_rule_yateto_cannot_read_is_refused_by_name(self):
    with pytest.raises(ValueError, match='Exporter states a device layout rule'):
      ExportFactory.layoutRuleOf(_exporter(stated={'columns': 16, 'base': 64, 'scale': 2}), _arch())


class TestTheBuild:
  def test_follows_the_rule_its_device_code_generator_states(self, tmp_path):
    arch = _arch()
    Q = Tensor('Q', (20, 9), alignStride=True)
    files = _generate(tmp_path, arch, [('gpuK', Q['kp'] <= 2.0 * Q['kp'], 'gpu')], _exporter())
    sizes = re.findall(r'struct Q \{.*?Size = (\d+);', files['tensor.h'], re.S)
    assert sizes == ['192']

  @pytest.mark.parametrize('exporter', [None, _exporter(declares=False), _exporter(stated=None),
                                        _exporter(stated={'columns': 32, 'base': 64})])
  def test_and_no_other(self, tmp_path, exporter):
    arch = _arch()
    Q = Tensor('Q', (20, 9), alignStride=True)
    with pytest.raises(ValueError, match='laid out by LayoutRule'):
      _generate(tmp_path, arch, [('cpuK', Q['kp'] <= 2.0 * Q['kp'], 'cpu')], exporter)

  def test_a_strided_operand_states_its_rounded_stride(self, tmp_path):
    arch = _arch()
    exporter = _exporter()
    Q = Tensor('Q', (20, 9), alignStride=True, addressing=AddressingMode.STRIDED)
    P = Tensor('P', (20, 9), alignStride=True)
    _generate(tmp_path, arch, [('gpuK', Q['kp'] <= 2.0 * P['kp'], 'gpu')], exporter)
    bindings = {t['name']: t['binding'] for t in exporter.descriptions[0]['tensors']}
    # one element of Q takes 192 values, not the 180 the box holds
    assert bindings['Q']['stride'] == 192
    # P is reached through a pointer of its own: no stride to state
    assert bindings['P']['stride'] is None

  def test_and_without_a_rule_states_none(self, tmp_path):
    arch = _arch(rule=None)
    exporter = _exporter()
    Q = Tensor('Q', (20, 9), alignStride=True, addressing=AddressingMode.STRIDED)
    _generate(tmp_path, arch, [('gpuK', Q['kp'] <= 2.0 * Q['kp'], 'gpu')], exporter)
    binding = next(t['binding'] for t in exporter.descriptions[0]['tensors'] if t['name'] == 'Q')
    assert binding['stride'] is None


def _description(arch, rowsA, rowsC, alignedStart=True):
  """C(rowsC x 4) = A(rowsA x 6) B(6 x 4), both A and C aligned layouts, the
  GEMM over the first `rowsA` rows."""
  A = DenseMemoryLayout.fromSpp(_dense((rowsA, 6)), alignStride=True)
  B = DenseMemoryLayout.fromSpp(_dense((6, 4)))
  C = DenseMemoryLayout.fromSpp(_dense((rowsC, 4)), alignStride=True)
  term = lambda name, layout, shape: TensorDescription(name, layout, _dense(shape), datatype=Datatype.F32)
  return Description(result=term('C', C, (rowsC, 4)), leftTerm=term('A', A, (rowsA, 6)),
                     rightTerm=term('B', B, (6, 4)), transA=False, transB=False, alpha=1.0,
                     beta=0.0, arch=arch, alignedStartA=alignedStart, alignedStartC=alignedStart)


def _dense(shape):
  from yateto import aspp
  return aspp.dense(shape)


class TestTheHostKernels:
  def test_an_operand_aligned_to_the_rule_alone_is_not_aligned_for_the_host(self):
    # 20 rows of single precision: 80-byte columns, a multiple of 16 bytes but
    # not of the host's 32
    gemm = _description(_arch(), 20, 20)
    assert not gemm.alignedA and not gemm.alignedC
    assert gemm.mnk()[0] == Range(0, 20)

  def test_one_aligned_to_the_host_s_width_is(self):
    # 56 rows: 224-byte columns, seven times the host's 32 bytes
    gemm = _description(_arch(), 56, 56)
    assert gemm.alignedA and gemm.alignedC
    assert gemm.mnk()[0] == Range(0, 56)

  def test_m_is_not_widened_past_what_the_operands_store(self):
    # 52 rows padded to 52 by the rule; on the host's 32 bytes (8 values) 52
    # would widen to 56, past what both operands store
    gemm = _description(_arch(), 52, 52)
    assert not gemm.alignedA and not gemm.alignedC
    assert gemm.mnk()[0] == Range(0, 52)
    _arch()
    stored = DenseMemoryLayout.fromSpp(_dense((52, 6)), alignStride=True)
    assert not Description._holds(stored, Range(0, 56))
    assert Description._holds(stored, Range(0, 52))
    # and a window into it holds what its start leaves of it
    assert not Description._holds(stored.subslice(0, 8, 52), Range(0, 48))
    assert Description._holds(stored.subslice(0, 8, 52), Range(0, 44))

  def test_without_a_rule_the_run_s_width_as_before(self):
    gemm = _description(_arch(rule=None), 20, 20)
    # padded to 32 rows by the device's 64 bytes, and widened to them
    assert gemm.alignedA and gemm.alignedC
    assert gemm.mnk()[0] == Range(0, 32)

  @pytest.mark.parametrize('tool', [LIBXSMM, LIBXSMM_JIT])
  def test_libxsmm_is_refused_where_a_or_c_is_not_aligned_for_the_host(self, tool):
    arch = _arch()
    libxsmm = tool(arch)
    takes = lambda alignedA, alignedC: libxsmm.supported(
      20, 4, 6, DENSE, DENSE, False, False, 1.0, 0.0, alignedA, alignedC,
      Datatype.F32, Datatype.F32, Datatype.F32, 'cpu')
    assert takes(True, True)
    assert not takes(False, True)
    assert not takes(True, False)

  @pytest.mark.parametrize('tool', [LIBXSMM, LIBXSMM_JIT])
  def test_and_not_without_a_rule(self, tool):
    libxsmm = tool(_arch(rule=None))
    assert libxsmm.supported(20, 4, 6, DENSE, DENSE, False, False, 1.0, 0.0, False, False,
                             Datatype.F32, Datatype.F32, Datatype.F32, 'cpu')

  def test_eigen_maps_by_the_host_s_width(self):
    eigen = Eigen(_arch())
    assert eigen.align(56, True) == 'Aligned32'
    assert eigen.align(20, True) == 'Unaligned'
    assert Eigen(_arch(rule=None)).align(32, True) == 'Aligned64'

  def test_pspamm_takes_whole_vectors_of_the_host(self):
    # on AVX-512 PSpaMM takes unaligned operands; its tile is the host's 16
    # single-precision values, not the rule's 4
    pspamm = PSpaMM(_arch(host='skx'))
    assert pspamm.supported(20, 4, 6, DENSE, DENSE, False, False, 1.0, 0.0, False, False,
                            Datatype.F32, Datatype.F32, Datatype.F32, 'cpu')
    assert _arch(host='skx').cpuAlignment().alignedReals == 16


class TestTheHostKernelsChooseTheirTools:
  """Which tool the GEMMs of a host kernel go to under the rule."""

  def _routines(self, tmp_path, host, rows):
    arch = _arch(host=host)
    A = Tensor('A', (rows, 6), alignStride=True)
    B = Tensor('B', (6, 4))
    C = Tensor('C', (rows, 4), alignStride=True)
    cache = GlobalRoutineCache()
    _generate(tmp_path, arch, [('cpuK', C['ij'] <= A['ik'] * B['kj'], 'cpu')], _exporter(),
              tools=[LIBXSMM(arch), PSpaMM(arch)], cache=cache)
    return [name for name, _ in cache.cache.routines()]

  def test_libxsmm_keeps_off_and_pspamm_takes_it_on_avx512(self, tmp_path):
    routines = self._routines(tmp_path, 'skx', 20)
    assert not [name for name in routines if name.startswith('libxsmm')]
    assert [name for name in routines if name.startswith('pspamm')]

  def test_and_the_generic_code_on_avx2(self, tmp_path, monkeypatch):
    # a PSpaMM that does not say more is asked for aligned operands on AVX2,
    # which these are not
    monkeypatch.setattr(PSpaMM, 'capabilities', lambda self: {})
    assert self._routines(tmp_path, 'hsw', 20) == []

  def test_or_pspamm_where_it_takes_operands_that_lie_anywhere(self, tmp_path):
    if not PSpaMM(_arch(host='hsw')).anyRows():
      pytest.skip('needs a PSpaMM that says so')
    routines = self._routines(tmp_path, 'hsw', 20)
    assert [name for name in routines if name.startswith('pspamm')]

  def test_an_operand_aligned_for_the_host_still_goes_to_libxsmm(self, tmp_path):
    routines = self._routines(tmp_path, 'hsw', 56)
    assert [name for name in routines if name.startswith('libxsmm')]
