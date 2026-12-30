"""The member of a family that a number picks while the kernel runs.

`family.chosen(number)` stands for one of the tensors that the family has along
its last axis (`ChosenTensor`), and every element of a batch has a number of its
own. What these tests pin: that a statement reads that very member, held against
NumPy for every number; what an exporter is told of it, `offset_from`; that the
kernel is handed the family and the number and nothing else; and what is refused.
"""
from __future__ import annotations

import pathlib
import shutil
import subprocess

import numpy as np
import pytest

from test_export import export
from yateto import Generator, Scalar, Tensor, useArchitectureIdentifiedBy
from yateto import functions as yf
from yateto.gemm_configuration import GeneratorCollection
from yateto.memory import CSCMemoryLayout
from yateto.type import AddressingMode, Datatype, strided

ROWS, MODES, COLUMNS, MEMBERS = 3, 5, 2, 4


def selection():
    """For each member the entries it takes, one per row, with a weight."""
    values = np.zeros((ROWS, MODES, MEMBERS))
    for member in range(MEMBERS):
        for row in range(ROWS):
            values[row, (2 * row + member) % MODES, member] = 1.0 + member + row
    return values


def family(name='E', **kwargs):
    return Tensor(name, (ROWS, MODES, MEMBERS), spp=selection(), **kwargs)


def number(name='number', **kwargs):
    return Tensor(name, (), datatype=Datatype.I32, **kwargs)


@pytest.fixture
def operands():
    return Tensor('I', (MODES, COLUMNS)), Tensor('T', (ROWS, COLUMNS))


class TestValues:
    """What a kernel on the host computes with each of the members."""

    KERNELS = {
        # the numbers of the family are in memory, or stated as part of the code
        'product': lambda E, I, T, n: T['mq'] <= E['mc'] * I['cq'],
        'twoMembers': lambda E, I, T, n: T['mq'] <= 2.0 * E['mc'] * I['cq'] - n['mc'] * I['cq'],
        'window': lambda E, I, T, n: T['mq'].subslice('m', 0, 2) <= E['mc'].subslice('m', 1, 3) * I['cq'],
        'function': lambda E, I, T, n: T['mq'] <= yf.sum(yf.abs(-1.0 * E['mc']) * I['cq'], 'c'),
    }
    EXPECTED = {
        'product': lambda E, I, T, n: E @ I,
        'twoMembers': lambda E, I, T, n: 2.0 * E @ I - n @ I,
        'window': lambda E, I, T, n: np.concatenate([(E @ I)[1:3], T[2:]]),
        'function': lambda E, I, T, n: np.abs(E) @ I,
    }

    @pytest.mark.skipif(shutil.which('c++') is None, reason='needs a C++ compiler')
    @pytest.mark.parametrize('arch', ['dhsw', 'shsw'])
    @pytest.mark.parametrize('stored', [{}, {'alignStride': True}, {'addressing': AddressingMode.IMMEDIATE}],
                             ids=['memory', 'aligned', 'code'])
    def test_each_number_reads_its_member(self, tmp_path, operands, arch, stored):
        generator = Generator(useArchitectureIdentifiedBy(arch))
        E, (I, T) = family(**stored), operands
        first, second = number('number(0)'), number('number(1)')
        for name, kernel in self.KERNELS.items():
            generator.add(name, kernel(E.chosen(first), I, T, E.chosen(second)))
        generator.generate(str(tmp_path), gemm_cfg=GeneratorCollection([]))

        rng = np.random.default_rng(1)
        values = {'I': rng.random(I.shape()), 'T': rng.random(T.shape())}
        spelled = {name: ', '.join(map(repr, entries.flatten(order='F').tolist())) for name, entries in values.items()}
        code = '''
#include "init.h"
#include "kernel.h"
#include "pool.h"
#include <cstdint>
#include <cstdio>
int main() {
  for (int32_t first = 0; first < 4; ++first) {
    for (int32_t second = 0; second < 4; ++second) {
''' + ''.join(f'''
      {{
        real const I[] = {{{spelled["I"]}}};
        real T[] = {{{spelled["T"]}}};
        yateto::kernel::{name} kernel;
        kernel.bindGlobals(yateto::Pool::host());
        kernel.I = I;
        kernel.T = T;
        kernel.number(0) = &first;{" kernel.number(1) = &second;" if name == "twoMembers" else ""}
        kernel.execute();
        for (real value : T) std::printf("%.9g ", static_cast<double>(value));
        std::printf("\\n");
      }}''' for name in self.KERNELS) + '\n    }\n  }\n}\n'
        (tmp_path / 'main.cpp').write_text(code.replace('real', 'double' if arch[0] == 'd' else 'float'))

        include = pathlib.Path(__file__).resolve().parents[2] / 'include'
        sources = [str(tmp_path / f'{name}.cpp') for name in ('main', 'init', 'tensor', 'kernel', 'pool', 'subroutine')]
        built = subprocess.run(['c++', '-std=c++17', '-O1', '-fopenmp-simd', f'-I{include}', f'-I{tmp_path}', *sources,
                                '-o', str(tmp_path / 'run')], capture_output=True, text=True)
        assert built.returncode == 0, built.stderr[-3000:]
        lines = iter(subprocess.run([str(tmp_path / 'run')], capture_output=True, text=True, check=True).stdout.splitlines())

        members = selection()
        for first in range(MEMBERS):
            for second in range(MEMBERS):
                for name in self.KERNELS:
                    have = np.array(next(lines).split(), dtype=float).reshape(T.shape(), order='F')
                    expected = self.EXPECTED[name](members[:, :, first], values['I'], values['T'], members[:, :, second])
                    np.testing.assert_allclose(have, expected, rtol=1e-6, atol=1e-6, err_msg=f'{name} {first} {second}')

    @pytest.mark.parametrize('arch', ['dhsw', 'shsw'])
    def test_the_generated_tests_choose_members_that_exist(self, run_unit_tests, operands, arch):
        I, T = operands
        kernels = {}
        for i in range(6):
            E = family(f'E{i}', addressing=AddressingMode.IMMEDIATE if i % 2 else None)
            kernels[f'k{i}'] = T['mq'] <= E.chosen(number('number(0)'))['mc'] * I['cq'] \
                + E.chosen(number('number(1)'))['mc'] * I['cq']
        run_unit_tests(kernels, arch)


class TestDescription:
    """What an exporter is told."""

    def test_the_family_starts_at_the_number_of_the_element(self, operands):
        I, T = operands
        it = export([T['mq'] <= family().chosen(number('side(1)'))['mc'] * I['cq']])
        (operation,) = it.operations
        chosen, integral = operation['args']
        assert chosen['name'] == 'E'
        assert chosen['bbox'] == [[0, 0, 0], [ROWS, MODES, 1]]
        assert chosen['offset'] == [0, 0, 0]
        assert chosen['offset_from'] == [None, None, 'side(1)']
        assert chosen['sliced']
        # an axis that no other operand has, and that the result does not have
        assert operation['target'] == [[0, -1, -2], [-1, 1]]
        assert operation['permute'] == [[0, 1, 2], [0, 1]]
        assert integral['offset_from'] is None

    def test_the_tensors_are_the_family_and_the_number(self, operands):
        I, T = operands
        placed = number('side(1)', addressing=strided(stride=4, offset=1))
        E = family(addressing=AddressingMode.IMMEDIATE)
        tensors = {tensor['name']: tensor for tensor in export([T['mq'] <= E.chosen(placed)['mc'] * I['cq']]).tensors}
        assert {name for name in tensors if not name.startswith('_')} == {'E', 'side(1)', 'I', 'T'}
        assert tensors['E']['residence'] == 'code'
        assert tensors['E']['storage']['shape'] == [ROWS, MODES, MEMBERS]
        assert len(tensors['E']['values']['data']) == ROWS * MEMBERS
        assert tensors['side(1)']['datatype'] == 'i32'
        assert tensors['side(1)']['binding'] == {'stride': 4, 'offset': 1, 'slots': 1, 'slot': 0}

    def test_two_occurrences_share_the_family(self, operands):
        I, T = operands
        E = family()
        it = export([T['mq'] <= E.chosen(number('side(0)'))['mc'] * I['cq']
                     + E.chosen(number('side(1)'))['mc'] * I['cq']])
        assert [ref['offset_from'][-1] for operation in it.operations for ref in operation['args']
                if ref['name'] == 'E'] == ['side(0)', 'side(1)']
        assert [tensor['name'] for tensor in it.tensors].count('E') == 1

    def test_a_window_of_a_member_shifts_the_other_axes(self, operands):
        I, T = operands
        it = export([T['mq'].subslice('m', 0, 2) <= family().chosen(number())['mc'].subslice('m', 1, 3) * I['cq']])
        (chosen,) = [ref for ref in it.operations[-1]['args'] if ref['name'] == 'E']
        assert chosen['offset'] == [1, 0, 0]
        assert chosen['bbox'][1][0] == 2 and chosen['bbox'][1][2] == 1
        assert chosen['offset_from'] == [None, None, 'number']

    def test_a_fold_states_how_far_the_chosen_axis_goes(self):
        it = export([Tensor('sums', (ROWS,))['m'] <= yf.sum(family().chosen(number())['mc'], 'c')])
        (fold,) = [operation for operation in it.operations if operation['type'] == 'reduction']
        assert fold['extents'] == [ROWS, MODES, 1]
        assert len(fold['args'][0]['indices']) == 3


class TestInterface:
    @staticmethod
    def header(tmp_path, kernel, target='cpu'):
        generator = Generator(useArchitectureIdentifiedBy('dhsw', 'dsm_86', 'cuda'))
        generator.add('choice', kernel, target=target)
        generator.generate(str(tmp_path), gemm_cfg=GeneratorCollection([]))
        return (tmp_path / 'kernel.h').read_text()

    def test_the_kernel_is_handed_the_family_and_the_number(self, tmp_path, operands):
        I, T = operands
        header = self.header(tmp_path, T['mq'] <= family().chosen(number('side(1)'))['mc'] * I['cq'])
        assert 'double const* E{nullptr};' in header
        assert 'tensor::side::Container<int32_t const*> side;' in header
        assert 'E_side' not in header

    def test_a_kernel_for_the_device_needs_an_exporter(self, tmp_path, operands):
        I, T = operands
        with pytest.raises(NotImplementedError, match='each element chooses by side'):
            self.header(tmp_path, T['mq'] <= family().chosen(number('side'))['mc'] * I['cq'], target='gpu')


class TestRefusals:
    @pytest.mark.parametrize('position', [
        Tensor('number', (), datatype=Datatype.F32),
        Tensor('number', ()),
        Tensor('number', (2,), datatype=Datatype.I32),
    ], ids=['float', 'unknown', 'vector'])
    def test_a_member_is_chosen_by_an_integer(self, position):
        with pytest.raises(ValueError, match='integer without axes'):
            family().chosen(position)

    def test_the_number_is_in_memory(self):
        with pytest.raises(ValueError, match='passed by value'):
            family().chosen(Scalar('number', datatype=Datatype.I32))

    def test_a_number_has_no_members(self):
        with pytest.raises(ValueError, match='no axis'):
            Tensor('alone', ()).chosen(number())

    @pytest.mark.parametrize('temporaries', [(True, False), (False, True)], ids=['family', 'number'])
    def test_neither_is_a_temporary(self, temporaries):
        with pytest.raises(ValueError, match='temporary'):
            Tensor('E', (ROWS, MEMBERS), temporary=temporaries[0]).chosen(number(temporary=temporaries[1]))

    def test_the_kernel_writes_neither(self):
        E = Tensor('E', (ROWS, MEMBERS))
        out = Tensor('out', (ROWS,))
        with pytest.raises(ValueError, match='The kernel writes E'):
            export([[E['ms'] <= 2.0 * E['ms'], out['m'] <= E.chosen(number())['m']]])

    @pytest.mark.parametrize('stored', [{}, {'memoryLayoutClass': CSCMemoryLayout}], ids=['dense', 'sparse'])
    def test_every_member_has_a_place(self, stored):
        """Neither is there one for a member without entries, nor in a layout that leaves entries out."""
        E = Tensor('E', (ROWS, MEMBERS), spp={(0, 0): True, (1, 1): True}, **stored)
        with pytest.raises(NotImplementedError, match='every member in a place'):
            E.chosen(number()).memoryLayout()
