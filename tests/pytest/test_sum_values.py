"""Sums whose parts reach different rows, by the kernel that is generated for them.

A sum becomes a chain of stores into one place, and the passes over the control
flow move that place: into the storage of a summand, or into the result. What
these tests pin down is that every part arrives wherever the sum is kept.
"""
from __future__ import annotations

import pathlib
import shutil
import subprocess

import numpy as np
import pytest

from yateto import Generator, Scalar, Tensor, useArchitectureIdentifiedBy
from yateto.gemm_configuration import GeneratorCollection

INCLUDE = pathlib.Path(__file__).resolve().parents[2] / 'include'
ROWS, COLUMNS = 4, 3


def rows(*reached):
    """A column with entries in the rows given."""
    values = np.zeros((ROWS, 1))
    values[list(reached), 0] = [1.0 + row for row in reached]
    return values


def generated(directory, name, build, align):
    """Generate `result <= build(...)`; hand out what goes in and what should come out."""
    generator = Generator(useArchitectureIdentifiedBy('dskx'))
    inputs = {}

    def tensor(what, values):
        inputs[what] = values
        pattern = {tuple(int(i) for i in entry): True for entry in zip(*np.nonzero(values))}
        return Tensor(what, values.shape, spp=pattern, alignStride=align)

    c = Tensor('c', (ROWS, COLUMNS), alignStride=align)
    expression, expected = build(tensor)
    generator.add(name, c['ij'] <= expression)
    generator.generate(outputDir=str(directory), gemm_cfg=GeneratorCollection([]))
    return inputs, expected


def program(name, inputs, scalars, expected):
    lines = ['#include "init.h"', '#include "kernel.h"', '#include "tensor.h"', '#include <cstdio>',
             'using namespace yateto;', 'int main() {', f'kernel::{name} krnl;']
    for what, values in inputs.items():
        lines += [f'alignas(64) double {what}[tensor::{what}::size()]{{}};',
                  f'{{ auto view = init::{what}::view::create({what});']
        lines += [f'view({i}, {j}) = {float(values[i, j])};' for i, j in zip(*np.nonzero(values))]
        lines += ['}', f'krnl.{what} = {what};']
    lines += [f'krnl.{scalar} = {value};' for scalar, value in scalars.items()]
    # what the result held before is not part of it
    lines += ['alignas(64) double c[tensor::c::size()];', 'for (double& entry : c) entry = 1e6;',
              'krnl.c = c;', 'krnl.execute();', 'auto view = init::c::view::create(c);', 'int failures = 0;']
    lines += [f'if (view({i}, {j}) != {float(expected[i, j])}) {{ ++failures; '
              f'std::printf("c({i}, {j}) = %g, expected {float(expected[i, j])}\\n", view({i}, {j})); }}'
              for i in range(ROWS) for j in range(COLUMNS)]
    return '\n'.join(lines + ['return failures == 0 ? 0 : 1;', '}'])


A, B, X = rows(0), rows(0, 1, 2, 3), np.array([[1.0, 2.0, 3.0]])
D = np.arange(1.0, 1.0 + ROWS * COLUMNS).reshape(ROWS, COLUMNS) * 100


def scaledSum(tensor):
    a, b, x, d = tensor('a', A), tensor('b', B), tensor('x', X), tensor('d', D)
    return d['ij'] + Scalar('s') * (a['ik'] * x['kj'] + b['ik'] * x['kj']), D + 2 * (A @ X + B @ X)


def scaledSumAlone(tensor):
    a, b, x = tensor('a', A), tensor('b', B), tensor('x', X)
    return Scalar('s') * (a['ik'] * x['kj'] + b['ik'] * x['kj']), 2 * (A @ X + B @ X)


def scaledSumOfTwoWindows(tensor):
    """Neither part contains the other."""
    low, high = rows(0, 1), rows(3)
    a, b, x = tensor('a', low), tensor('b', high), tensor('x', X)
    return Scalar('s') * (a['ik'] * x['kj'] + b['ik'] * x['kj']), 2 * (low @ X + high @ X)


def scaledParts(tensor):
    a, b, x, d = tensor('a', A), tensor('b', B), tensor('x', X), tensor('d', D)
    s = Scalar('s')
    return d['ij'] + s * a['ik'] * x['kj'] + s * b['ik'] * x['kj'], D + 2 * (A @ X + B @ X)


@pytest.mark.skipif(shutil.which('c++') is None, reason='needs a C++ compiler')
@pytest.mark.parametrize('align', [False, True], ids=['packed', 'aligned'])
@pytest.mark.parametrize('build', [scaledSum, scaledSumAlone, scaledSumOfTwoWindows, scaledParts])
def test_every_part_of_a_sum_arrives(tmp_path, build, align):
    # the tensors take their alignment from the architecture that is set
    useArchitectureIdentifiedBy('dskx')
    out = tmp_path / 'gen'
    out.mkdir()
    inputs, expected = generated(out, 'sum', build, align)
    (tmp_path / 'main.cpp').write_text(program('sum', inputs, {'s': 2.0}, expected))
    sources = [str(tmp_path / 'main.cpp')] + [str(out / f'{name}.cpp')
                                             for name in ('init', 'kernel', 'subroutine', 'tensor')
                                             if (out / f'{name}.cpp').exists()]
    built = subprocess.run(['c++', '-std=c++17', '-fopenmp-simd', f'-isystem{INCLUDE}', f'-I{out}', *sources,
                            '-o', str(tmp_path / 'sum')], capture_output=True, text=True)
    assert built.returncode == 0, built.stderr
    ran = subprocess.run([str(tmp_path / 'sum')], capture_output=True, text=True)
    assert ran.returncode == 0, ran.stdout
