"""Device kernels written in the language of tinytc.

Without an exporter for the device, the products, the chains of products and
the copies of a kernel for a oneAPI device go to the tiny tensor compiler as
text. tinytc itself is not needed to write that text, and not a dependency of
the test suite: what is checked here is what it is given.
"""

import re

import pytest

from yateto import Generator, Scalar, Tensor
from yateto.arch import useArchitectureIdentifiedBy
from yateto.codegen.gemm.gemmgen import tinytcGemmGen
from yateto.codegen.tiny_tensor_language import Dump
from yateto.gemm_configuration import GeneratorCollection, tinytc
from yateto.memory import MemoryLayout
from yateto.type import AddressingMode, Datatype


@pytest.fixture(params=['d', 's'])
def precision(request):
  yield request.param
  # layouts built by other tests align against the default again
  MemoryLayout.DEFAULT_ALIGNMENT_ARCH = None


def generate(precision, tmp_path, statements):
  """The functions for tinytc and the prototypes of their wrappers, of one kernel."""
  arch = useArchitectureIdentifiedBy(f'{precision}hsw', f'{precision}pvc', 'oneapi')
  g = Generator(arch)
  g.add('k', statements, target='gpu')
  g.generate(str(tmp_path), 'test', gemm_cfg=GeneratorCollection([tinytc(arch)]))
  text = (tmp_path / 'gpulike_subroutine.cpp').read_text()
  functions = re.findall(r'\n(func @.*?\n\})\)tinytc', text, re.S)
  prototypes = re.findall(r'^void tinytc_wrapper_\w+\((.*)\) \{$', text, re.M)
  # the names carry a hash of the text
  return [re.sub(r'@(\w+?)_[0-9a-f]{64}', r'@\1', f) for f in functions], prototypes


def test_a_chain_keeps_its_intermediate_result_on_the_device(precision, tmp_path):
  A, B, C = Tensor('A', (9, 7)), Tensor('B', (7, 5)), Tensor('C', (9, 5))
  D = Tensor('D', (5, 5))
  [function], [prototype] = generate(precision, tmp_path,
                                     C['ij'] <= C['ij'] + A['ik'] * B['kl'] * D['lj'])
  real, ctype = {'d': ('f64', 'double'), 's': ('f32', 'float')}[precision]
  assert function.startswith('func @fused_gemm(')
  assert f'alloca : memref<{real}x7x5, strided<1,7>, local>' in function
  products = re.findall(r'gemm\.n\.n (%\d+), %\d+, %\d+, (%\d+), %\d+', function)
  constants = dict(re.findall(rf'(%\d+) = constant (\S+) : {real}', function))
  assert [(constants[a], constants[b]) for a, b in products] == [('1.0', '0.0'), ('1.0', '1.0')]
  for operand in 'ABD':
    assert f'{ctype} const** {operand}, long extraOffset_{operand}' in prototype
  assert f'{ctype}** C, long extraOffset_C' in prototype


def test_a_chain_takes_a_factor_known_at_run_time_from_the_caller(precision, tmp_path):
  A, B, C = Tensor('A', (9, 7)), Tensor('B', (7, 5)), Tensor('C', (9, 5))
  D, s = Tensor('D', (5, 5)), Scalar('s(1)')
  [function], [prototype] = generate(precision, tmp_path, C['ij'] <= s * A['ik'] * B['kl'] * D['lj'])
  real, ctype = {'d': ('f64', 'double'), 's': ('f32', 'float')}[precision]
  assert function.startswith(f'func @fused_gemm(%alpha: {real},')
  first, last = re.findall(r'gemm\.n\.n (%\w+), ', function)
  assert f'{first} = constant 1.0 : {real}' in function and last == '%alpha'
  assert f'{ctype} alpha, {ctype} const** ' in prototype
  [call] = re.findall(r'tinytc_wrapper_\w+\((.*)\);', (tmp_path / 'kernel.cpp').read_text())
  assert 's(1)' in call.split(', ')


@pytest.mark.parametrize('add', [False, True])
def test_a_copy_takes_its_factor_from_the_caller(precision, add, tmp_path):
  C, E, s = Tensor('C', (9, 5)), Tensor('E', (9, 5)), Scalar('s')
  scaled = s * E['ij']
  [function], [prototype] = generate(precision, tmp_path,
                                     C['ij'] <= (C['ij'] + scaled if add else scaled))
  real, ctype = {'d': ('f64', 'double'), 's': ('f32', 'float')}[precision]
  assert function.startswith(f'func @copyscaleadd(%alpha: {real},')
  assert f'%5 = constant {"1.0" if add else "0.0"} : {real}\n  axpby.n %alpha, %3, %5, %4' in function
  assert f'{ctype} alpha, {ctype} const** A, long extraOffset_A, {ctype}** B' in prototype


@pytest.mark.parametrize('beta', [0.0, 1.0])
@pytest.mark.parametrize('datatype', [Datatype.F32, Datatype.F64], ids=str)
def test_a_single_product_reads_each_operand_the_way_it_is_addressed(datatype, beta):
  description = {'M': 9, 'N': 5, 'K': 7, 'alpha': 1.0, 'beta': beta, 'transA': False, 'transB': False}
  for name, ld, dist, addressing in (('A', 9, 63, AddressingMode.INDIRECT),
                                     ('B', 7, 35, AddressingMode.DIRECT),
                                     ('C', 9, 45, AddressingMode.STRIDED)):
    description.update({f'LD{name}': ld, f'dist{name}': dist, f'addr{name}': addressing,
                        f'datatype{name}': datatype})
  assert Dump().visit(tinytcGemmGen(None, description)).split('\n') == [
    f'func @gemm(%alpha: {datatype},',
    f'           %Abatch: group<memref<{datatype}x9x7, strided<1,9>>x?, offset: ?>,',
    f'           %Bbatch: memref<{datatype}x7x5, strided<1,7>>,',
    f'           %Cbatch: memref<{datatype}x9x5x?, strided<1,9,45>>) {{',
    '  %0 = group_id.x : index',
    f'  %1 = load %Abatch[%0] : memref<{datatype}x9x7, strided<1,9>>',
    f'  %2 = subview %Bbatch[0:?,0:?] : memref<{datatype}x7x5, strided<1,7>>',
    f'  %3 = subview %Cbatch[0:?,0:?,%0] : memref<{datatype}x9x5, strided<1,9>>',
    f'  %4 = constant {beta} : {datatype}',
    '  gemm.n.n %alpha, %1, %2, %4, %3',
    '}']
