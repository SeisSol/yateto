"""
A name stands for one tensor in the generated code: for one definition in
``tensor.h`` and one table of values.  Kernels may each build an object of
their own for the same tensor; two that differ under one name are an error,
as the kernels of one of them would work with what belongs to the other.
"""
from __future__ import annotations

import re

import numpy as np
import pytest

from yateto import Generator, Scalar, Tensor
from yateto.gemm_configuration import GeneratorCollection
from yateto.memory import CSCMemoryLayout
from yateto.type import AddressingMode, Datatype

VALUES = {(0, 0): '1.0', (0, 1): '2.0', (1, 1): '3.0'}


@pytest.fixture
def generate(arch, tmp_path):
    """Generates kernels (name -> statement); returns the headers by name."""

    def _generate(kernels, **options):
        generator = Generator(arch)
        for name, kernel in kernels.items():
            generator.add(name, kernel)
        generator.generate(str(tmp_path), gemm_cfg=GeneratorCollection([]), unit_tests=(), **options)
        return {name: (tmp_path / f'{name}.h').read_text() for name in ('tensor', 'init', 'kernel')}

    return _generate


def product(name, matrix):
    """A kernel with a result of its own and `matrix` as its first operand."""
    rows, columns = matrix.shape()
    other = Tensor(f'B{name}', (columns, 4))
    return Tensor(f'R{name}', (rows, 4))['ij'] <= matrix['ik'] * other['kj']


@pytest.mark.parametrize('build', [
    lambda: Tensor('A', (2, 2)),
    lambda: Tensor('A', (2, 2), spp=dict(VALUES)),
    lambda: Tensor('A', (2, 2), spp=np.array([[1.0, 2.0], [0.0, 3.0]])),
    lambda: Tensor('A', (2, 2), spp=dict(VALUES), memoryLayoutClass=CSCMemoryLayout),
])
def test_the_same_tensor_may_be_built_twice(generate, build):
    twice = generate({'first': product('1', build()), 'second': product('2', build())})
    shared = build()
    once = generate({'first': product('1', shared), 'second': product('2', shared)})
    assert twice == once


def test_the_same_value_may_be_spelled_differently(generate):
    respelled = {(0, 0): '1', (0, 1): 2.0, (1, 1): '3.000'}
    generate({'first': product('1', Tensor('A', (2, 2), spp=dict(VALUES))),
              'second': product('2', Tensor('A', (2, 2), spp=respelled))})


def test_the_data_type_of_the_architecture_may_be_named(generate, arch):
    generate({'first': product('1', Tensor('A', (2, 2))),
              'second': product('2', Tensor('A', (2, 2), datatype=arch.datatype))})


def test_the_occurrences_may_be_addressed_differently(generate):
    generate({'first': product('1', Tensor('A', (2, 2), spp=dict(VALUES))),
              'second': product('2', Tensor('A', (2, 2), spp=dict(VALUES),
                                            addressing=AddressingMode.INDIRECT))})


@pytest.mark.parametrize('second, conflict', [
    (Tensor('A', (3, 2)), 'the shapes (2, 2) and (3, 2)'),
    (Tensor('A', (2, 2)), 'different sparsity patterns'),
    (Tensor('A', (2, 2), spp=np.array([[True, True], [False, True]])), 'different values'),
    (Tensor('A', (2, 2), spp={**VALUES, (1, 1): '4.0'}), 'different values'),
    (Tensor('A', (2, 2), spp=dict(VALUES), memoryLayoutClass=CSCMemoryLayout), 'the memory layouts'),
])
def test_two_tensors_of_one_name_are_an_error(generate, second, conflict):
    first = Tensor('A', (2, 2), spp=dict(VALUES))
    with pytest.raises(ValueError, match=re.escape(conflict)) as error:
        generate({'first': product('1', first), 'second': product('2', second)})
    assert 'the name A,' in str(error.value)
    assert '(in the kernel first and in the kernel second)' in str(error.value)


def test_so_are_two_layouts_on_the_device(generate):
    first, second = (Tensor('A', (2, 2), spp=dict(VALUES)) for _ in range(2))
    second.setDeviceLayout(CSCMemoryLayout.fromSpp(second.spp()))
    with pytest.raises(ValueError, match='with the memory layouts .* on the device'):
        generate({'first': product('1', first), 'second': product('2', second)})


def test_so_are_two_data_types(generate):
    result, single = (Tensor(name, (2, 2), datatype=Datatype.F32) for name in ('R2', 'A'))
    with pytest.raises(ValueError, match='with the data types f64 and f32'):
        generate({'first': product('1', Tensor('A', (2, 2))), 'second': result['ij'] <= single['ij']})


def test_they_are_an_error_within_one_kernel(generate):
    first = Tensor('A', (2, 2), spp=dict(VALUES))
    second = Tensor('A', (2, 2), spp={**VALUES, (1, 1): '4.0'})
    with pytest.raises(ValueError, match=r'\(in the kernel both\)'):
        generate({'both': Tensor('R', (2, 2))['ij'] <= first['ik'] * second['kj']})


def test_the_members_of_a_family_may_differ_but_not_one_member(generate):
    def member(group, value):
        return Tensor(f'A({group})', (2, 2), spp={**VALUES, (1, 1): value})

    generate({'step(0)': product('1', member(0, '3.0')), 'step(1)': product('2', member(1, '4.0'))})
    with pytest.raises(ValueError, match=re.escape('the name A(0)')):
        generate({'step(0)': product('1', member(0, '3.0')), 'step(1)': product('2', member(0, '4.0'))})


def test_a_tensor_that_is_included_counts_as_well(generate):
    included = Tensor('A', (2, 2), spp={**VALUES, (1, 1): '4.0'})
    with pytest.raises(ValueError, match='in include_tensors and in the kernel first'):
        generate({'first': product('1', Tensor('A', (2, 2), spp=dict(VALUES)))}, include_tensors={included})


def test_namespaces_keep_names_apart(generate):
    first = Tensor('A', (2, 2), namespace='one')
    second = Tensor('A', (3, 2), namespace='two')
    headers = generate({'first': product('1', first), 'second': product('2', second)})
    for namespace, rows in (('one', 2), ('two', 3)):
        inside = headers['tensor'].split(f'namespace {namespace}')[1]
        assert re.search(r'struct A \{\s*constexpr static unsigned const Shape\[2\] = \{(\d), 2\}',
                         inside)[1] == str(rows)


def test_values_handed_over_are_no_tensors(generate):
    matrix = Tensor('A', (2, 2))
    generate({'first': Tensor('R1', (2, 2))['ij'] <= Scalar('s') * matrix['ij'],
              'second': Tensor('R2', (2, 2))['ij'] <= Scalar('s') * matrix['ij']})
