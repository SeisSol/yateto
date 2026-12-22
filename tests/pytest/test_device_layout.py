# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: BSD-3-Clause

"""A tensor's device layout: how the device holds its data, apart from the host.

A tensor has a host layout (`memoryLayout`) and a device layout
(`deviceLayout`), which is the host's unless one is set. Only the kernels that
a device code generator declaring as much (`ExportGenerator.DEVICE_LAYOUTS`)
generates for the device are generated against the device layout; every other
kernel, the headers, the views and the initialization code read the host's.
Without a device layout of its own a tensor is described as it always was.
"""

import copy
import re

import numpy as np
import pytest

from yateto import Generator, GeneratorCollection, Tensor
from yateto.arch import Alignment, useArchitectureIdentifiedBy
from yateto.ast.cost import BoundingBoxCostEstimator
from yateto.ast.indices import BoundingBox, Range
from yateto.ast.visitor import UseDeviceLayouts
from yateto.codegen.factory import ExportFactory, ExportGenerator
from yateto.generator import Kernel
from yateto.memory import CSCMemoryLayout, DenseMemoryLayout, MemoryLayout


@pytest.fixture(autouse=True)
def _hermetic():
  yield
  # as the `arch` fixture does: no alignment architecture leaks into the next test
  MemoryLayout.DEFAULT_ALIGNMENT_ARCH = None


def _arch():
  # A device that pads to 64 bytes, eight doubles: 20 rows are held as 24.
  return useArchitectureIdentifiedBy('dhsw', 'dsm_86', 'cuda')


def _narrow(tensor):
  """The tensor's host layout with its columns padded to 16 bytes only."""
  return tensor.memoryLayout().realigned(Alignment(16, 8))


def _collector(declares):
  """An exporter class that records what it is handed, declaring device
  layouts or not."""

  class Collector(ExportGenerator):
    DEVICE_LAYOUTS = declares
    descriptions = []

    def add_kernel(self, description):
      Collector.descriptions.append(description)

    def generate(self, cpp, cache):
      cpp('// collected')

  return Collector


def _generate(tmp_path, kernels, exporters, unit_tests=()):
  """Generate `kernels` (name, AST, target) into `tmp_path`, the device ones
  through `exporters`; the files written, by name."""
  arch = _arch()
  generator = Generator(arch)
  for name, ast, target in kernels:
    generator.add(name, ast, target=target)
  generator.generate(str(tmp_path), gemm_cfg=GeneratorCollection([]),
                     routine_exporters=exporters, unit_tests=unit_tests)
  files = {path.name: path.read_text() for path in tmp_path.iterdir() if path.is_file()}
  return files


def _storage(description, name):
  tensor = next(t for t in description['tensors'] if t['name'] == name)
  return tensor['storage'], tensor['alignment']


@pytest.fixture
def tensors():
  _arch()
  Q = Tensor('Q', (20, 9), alignStride=True)
  R = Tensor('R', (20, 9), alignStride=True)
  return Q, R


class TestTheTensor:
  def test_without_one_the_device_holds_it_as_the_host_does(self, tensors):
    Q, _ = tensors
    assert Q.deviceLayout() is Q.memoryLayout()
    assert Q.layoutFor(True) is Q.layoutFor(False)

  def test_a_device_layout_of_its_own(self, tensors):
    Q, _ = tensors
    narrow = _narrow(Q)
    Q.setDeviceLayout(narrow)
    assert Q.deviceLayout() is narrow
    assert Q.layoutFor(True) is narrow
    assert Q.layoutFor(False) is Q.memoryLayout()
    assert Q.memoryLayout().requiredReals() == 24 * 9
    assert narrow.requiredReals() == 20 * 9

  def test_none_returns_to_the_host_layout(self, tensors):
    Q, _ = tensors
    Q.setDeviceLayout(_narrow(Q))
    Q.setDeviceLayout(None)
    assert Q.deviceLayout() is Q.memoryLayout()

  def test_a_layout_of_another_shape_is_refused(self, tensors):
    Q, _ = tensors
    with pytest.raises(ValueError, match='shape'):
      Q.setDeviceLayout(DenseMemoryLayout((20, 8)))

  def test_a_layout_that_drops_entries_is_refused(self, tensors):
    Q, _ = tensors
    short = DenseMemoryLayout((20, 9), BoundingBox([Range(0, 16), Range(0, 9)]))
    with pytest.raises(ValueError, match='every entry'):
      Q.setDeviceLayout(short)

  def test_a_view_or_anything_else_is_refused(self, tensors):
    Q, _ = tensors
    with pytest.raises(ValueError, match='storage of a whole tensor'):
      Q.setDeviceLayout(Q.memoryLayout().subslice(0, 0, 10))
    with pytest.raises(ValueError, match='storage of a whole tensor'):
      Q.setDeviceLayout('dense')

  def test_a_new_host_layout_is_refused_while_one_is_set(self, tensors):
    Q, _ = tensors
    Q.setDeviceLayout(_narrow(Q))
    host = Q.memoryLayout()
    with pytest.raises(ValueError, match='device layout of its own'):
      Q.setMemoryLayout(DenseMemoryLayout)
    with pytest.raises(ValueError, match='device layout of its own'):
      Q.setGroupSpp(Q.spp())
    assert Q.memoryLayout() is host
    Q.setDeviceLayout(None)
    Q.setMemoryLayout(DenseMemoryLayout)
    assert Q.memoryLayout() is not host

  def test_a_copy_of_the_tensor_keeps_it(self, tensors):
    Q, _ = tensors
    narrow = _narrow(Q)
    Q.setDeviceLayout(narrow)
    assert copy.copy(Q).deviceLayout() is narrow


class TestTheDeclaration:
  def test_an_exporter_class_declares_it(self):
    assert ExportFactory.readsDeviceLayouts(_collector(True))
    assert not ExportFactory.readsDeviceLayouts(_collector(False))

  def test_the_default_is_the_host_layout(self):
    assert ExportGenerator.DEVICE_LAYOUTS is False
    assert not ExportFactory.readsDeviceLayouts(ExportGenerator)
    assert not ExportFactory.readsDeviceLayouts(None)

  def test_a_factory_function_declares_it_by_carrying_it(self):
    def make(arch, attrs=None):
      return _collector(True)(arch, attrs)
    assert not ExportFactory.readsDeviceLayouts(make)
    make.DEVICE_LAYOUTS = True
    assert ExportFactory.readsDeviceLayouts(make)

  def test_only_true_declares_it(self):
    # Not whatever is truthy: a stand-in that has every attribute would
    # otherwise declare it without anyone having said so.
    class Truthy:
      DEVICE_LAYOUTS = 1
    assert not ExportFactory.readsDeviceLayouts(Truthy)


class TestTheKernels:
  def test_a_declaring_exporter_describes_its_kernels_in_the_device_layout(self, tmp_path, tensors):
    Q, R = tensors
    Q.setDeviceLayout(_narrow(Q))
    exporter = _collector(True)
    _generate(tmp_path, [('gpuCopy', R['kp'] <= Q['kp'], 'gpu')], {'gpu': exporter})
    description, = exporter.descriptions
    assert _storage(description, 'Q') == ({'shape': [20, 9], 'type': 'bbox', 'start': [0, 0],
                                            'sizes': [20, 9]}, 16)
    # a tensor without a device layout of its own is described as the host holds it
    assert _storage(description, 'R') == ({'shape': [24, 9], 'type': 'bbox', 'start': [0, 0],
                                            'sizes': [24, 9]}, 64)

  def test_an_exporter_that_does_not_declare_it_gets_the_host_layout(self, tmp_path, tensors):
    Q, R = tensors
    Q.setDeviceLayout(_narrow(Q))
    exporter = _collector(False)
    _generate(tmp_path, [('gpuCopy', R['kp'] <= Q['kp'], 'gpu')], {'gpu': exporter})
    description, = exporter.descriptions
    assert _storage(description, 'Q')[0]['sizes'] == [24, 9]
    assert _storage(description, 'Q')[1] == 64

  def test_a_kernel_for_the_host_reads_the_host_layout_whoever_generates_it(self, tmp_path, tensors):
    Q, R = tensors
    Q.setDeviceLayout(_narrow(Q))
    exporter = _collector(True)
    _generate(tmp_path, [('cpuCopy', R['kp'] <= Q['kp'], 'cpu')], {'cpu': exporter})
    description, = exporter.descriptions
    assert _storage(description, 'Q')[0]['sizes'] == [24, 9]

  def test_the_headers_describe_the_host_layout(self, tmp_path, tensors):
    Q, R = tensors
    Q.setDeviceLayout(_narrow(Q))
    files = _generate(tmp_path, [('gpuCopy', R['kp'] <= Q['kp'], 'gpu'),
                                 ('cpuCopy', R['kp'] <= Q['kp'], 'cpu')],
                      {'gpu': _collector(True)})
    sizes = re.findall(r'struct Q \{.*?Size = (\d+);', files['tensor.h'], re.S)
    assert sizes == [str(24 * 9)]
    # and the host kernel addresses the host's columns
    cpu = files['kernel.cpp'].split('void kernel::cpuCopy::execute()')[1].split('void kernel::')[0]
    assert '24*_b' in cpu and '20*_b' not in cpu

  def test_the_kernel_says_how_many_bytes_it_reads_as_it_reads_them(self, tmp_path, tensors):
    Q, R = tensors
    Q.setDeviceLayout(_narrow(Q))
    files = _generate(tmp_path, [('gpuCopy', R['kp'] <= Q['kp'], 'gpu'),
                                 ('cpuCopy', R['kp'] <= Q['kp'], 'cpu')],
                      {'gpu': _collector(True)})
    inbound = dict(re.findall(r'struct (\w+) \{.*?InboundBytes = (\d+);', files['kernel.h'], re.S))
    assert inbound == {'gpuCopy': str(20 * 9 * 8), 'cpuCopy': str(24 * 9 * 8)}

  def test_the_device_may_hold_a_tensor_in_another_kind_of_layout(self, tmp_path):
    _arch()
    pattern = np.zeros((9, 9), dtype=bool)
    pattern[0, :] = pattern[:, 0] = True
    S = Tensor('S', (9, 9), spp=pattern)
    S.setMemoryLayout(CSCMemoryLayout)
    S.setDeviceLayout(DenseMemoryLayout.fromSpp(S.spp()))
    X = Tensor('X', (9, 9))
    gpu, cpu = _collector(True), _collector(True)
    _generate(tmp_path, [('gpuCopy', X['ij'] <= S['ij'], 'gpu'),
                         ('cpuCopy', X['ij'] <= S['ij'], 'cpu')],
              {'gpu': gpu, 'cpu': cpu})
    assert _storage(gpu.descriptions[0], 'S')[0]['type'] == 'bbox'
    assert _storage(cpu.descriptions[0], 'S')[0]['type'] == 'spp'

  def test_without_device_layouts_of_their_own_nothing_changes(self, tmp_path):
    """The declaration alone changes no description: every tensor's device
    layout is its host layout, so the kernel is the one there was."""
    _arch()
    values = np.arange(1.0, 401.0).reshape(20, 20)
    pattern = np.zeros((20, 9), dtype=bool)
    pattern[:10, :] = True

    def kernels():
      M = Tensor('M', (20, 20), values, alignStride=True)
      P = Tensor('P', (20, 9), spp=pattern)
      P.setMemoryLayout(CSCMemoryLayout)
      Q = Tensor('Q', (20, 9), alignStride=True)
      R = Tensor('R', (20, 9), alignStride=True)
      return [('gpuK', R['kp'] <= M['kl'] * Q['lp'] + P['kp'], 'gpu')]

    descriptions = []
    for declares in (True, False):
      out = tmp_path / str(declares)
      out.mkdir()
      exporter = _collector(declares)
      _generate(out, kernels(), {'gpu': exporter})
      descriptions.append(exporter.descriptions)
    assert descriptions[0] == descriptions[1]

  def test_a_constant_read_on_both_sides_is_pooled_as_each_reads_it(self, tmp_path):
    _arch()
    M = Tensor('M', (20, 20), np.arange(1.0, 401.0).reshape(20, 20), alignStride=True)
    Q = Tensor('Q', (20, 9), alignStride=True)
    R = Tensor('R', (20, 9), alignStride=True)
    files = _generate(tmp_path, [('gpuK', R['kp'] <= M['kl'] * Q['lp'], 'gpu'),
                                 ('cpuK', R['kp'] <= M['kl'] * Q['lp'], 'cpu')],
                      {'gpu': _collector(True)})
    assert '[480]' in files['pool.h'] and '[400]' not in files['pool.h']

    M.setDeviceLayout(_narrow(M))
    again = tmp_path / 'again'
    again.mkdir()
    files = _generate(again, [('gpuK', R['kp'] <= M['kl'] * Q['lp'], 'gpu'),
                              ('cpuK', R['kp'] <= M['kl'] * Q['lp'], 'cpu')],
                      {'gpu': _collector(True)})
    # one entry per arrangement a kernel reads: 24 rows for the host, 20 for
    # the device; init::M::Values stays the host's
    assert '[480]' in files['pool.h'] and '[400]' in files['pool.h']
    assert '(&Values)[480]' in files['init.h']
    # and each kernel binds the one it reads
    sizes = dict(re.findall(r'double const (M_\w+)\[(\d+)\];', files['pool.h']))
    entries = dict(re.findall(r'result\.(M_\w+) = .*?offsetof\(poolstorage::Storage, (M_\w+)\)',
                              files['pool.cpp']))
    bound = dict(re.findall(r'struct (\w+) \{.*?bindGlobals\(.*?\{\s*M = pool\.(M_\w+);',
                            files['kernel.h'], re.S))
    assert {kernel: sizes[entries[member]] for kernel, member in bound.items()} == \
        {'gpuK': '400', 'cpuK': '480'}


class TestTheOptimization:
  def test_the_ast_of_a_device_kernel_reads_the_device_layout(self, tensors):
    Q, R = tensors
    narrow = _narrow(Q)
    Q.setDeviceLayout(narrow)
    for deviceLayouts, expected in ((True, narrow), (False, Q.memoryLayout())):
      kernel = Kernel('k', R['kp'] <= Q['kp'], target='gpu')
      kernel.prepareUntilUnitTest(_arch())
      kernel.prepareUntilCodeGen(BoundingBoxCostEstimator, False, deviceLayouts=deviceLayouts)
      assert kernel.ast[0][1].memoryLayout() is expected

  def test_the_flag_survives_a_copy(self, tensors):
    Q, R = tensors
    ast = R['kp'] <= Q['kp']
    UseDeviceLayouts().visit(ast)
    assert ast[0].onDevice and ast[1].onDevice
    copied = copy.deepcopy(ast)
    assert copied[0].onDevice and copied[1].onDevice

  def test_two_tensors_of_one_name_agree_on_the_device_layout(self, tensors):
    Q, R = tensors
    twin = Tensor('Q', (20, 9), alignStride=True)
    twin.setDeviceLayout(_narrow(twin))
    kernel = Kernel('k', R['kp'] <= Q['kp'] + twin['kp'], target='gpu')
    with pytest.raises(ValueError, match='two different device layouts'):
      kernel.prepareUntilUnitTest(_arch())


class TestTheUnitTests:
  def test_a_device_test_refuses_an_operand_held_otherwise(self, tmp_path, tensors):
    Q, R = tensors
    Q.setDeviceLayout(_narrow(Q))
    with pytest.raises(NotImplementedError, match='copy Q to the device'):
      _generate(tmp_path, [('gpuCopy', R['kp'] <= Q['kp'], 'gpu')],
                {'gpu': _collector(True)}, unit_tests=('doctest',))

  def test_a_device_test_is_written_where_the_two_hold_it_alike(self, tmp_path, tensors):
    Q, R = tensors
    files = _generate(tmp_path, [('gpuCopy', R['kp'] <= Q['kp'], 'gpu')],
                      {'gpu': _collector(True)}, unit_tests=('doctest',))
    assert 'gpuCopy' in files['test-kernel.cpp']

  def test_a_constant_the_kernel_binds_comes_from_the_pool(self, tmp_path):
    _arch()
    M = Tensor('M', (20, 20), np.arange(1.0, 401.0).reshape(20, 20), alignStride=True)
    M.setDeviceLayout(_narrow(M))
    Q = Tensor('Q', (20, 9), alignStride=True)
    R = Tensor('R', (20, 9), alignStride=True)
    files = _generate(tmp_path, [('gpuK', R['kp'] <= M['kl'] * Q['lp'], 'gpu')],
                      {'gpu': _collector(True)}, unit_tests=('doctest',))
    assert 'bindGlobals' in files['test-kernel.cpp']
