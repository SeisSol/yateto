"""Products at points whose operands are stored sparse, with patterns that differ
from point to point: a GEMM for each point, which has the entries of this point
only. Compiled, they give what the plain loops of the generated unit tests give.
"""
from __future__ import annotations

import pathlib
import re
import shutil
import subprocess

import numpy as np
import pytest

from yateto import Generator, Tensor, useArchitectureIdentifiedBy
from yateto.gemm_configuration import GeneratorCollection
from yateto.memory import PatternMemoryLayout


INCLUDE = pathlib.Path(__file__).resolve().parents[2] / 'include'


def blocks(points, sizes=(6, 3)):
    """The pattern of one rotation of a tensor and a vector at each point."""
    n = sum(sizes)
    spp = np.zeros((n, n), dtype=bool)
    start = 0
    for size in sizes:
        spp[start:start + size, start:start + size] = True
        start += size
    return np.broadcast_to(spp, (points, n, n)).copy()


def rotation(points, name='T', spp=None):
    spp = blocks(points) if spp is None else spp
    tensor = Tensor(name, spp.shape, spp=spp)
    tensor.setMemoryLayout(PatternMemoryLayout, alignStride=False)
    return tensor


def generate(path, kernels, arch='dhsw', target='cpu'):
    generator = Generator(useArchitectureIdentifiedBy(arch))
    for name, kernel in kernels.items():
        generator.add(name, kernel, target=target)
    generator.generate(str(path), gemm_cfg=GeneratorCollection([]))
    return (path / 'kernel.cpp').read_text()


STUB = """
#pragma once
#include <cstdio>
namespace CxxTest { struct TestSuite { static inline int failures = 0; }; }
#define TS_ASSERT_LESS_THAN(a, b) \\
  if (!((a) < (b))) { std::printf("%s: %g\\n", __func__, static_cast<double>(a)); ++CxxTest::TestSuite::failures; }
"""


def differing():
    """Patterns that differ from point to point: a GEMM for each of them, which
    has to leave alone what the others wrote, and nothing uninitialized."""
    kernels = {}
    S, O = Tensor('S', (16,)), Tensor('O', (16, 9))
    # points where nothing is left to multiply, in the pattern of one operand
    # or because those of the two do not meet
    one, other = np.ones((16, 5), dtype=bool), np.ones((16, 5), dtype=bool)
    one[3], one[7, 2:], other[7, :2] = False, False, False
    A, B = rotation(16, 'A', one), rotation(16, 'B', other)
    kernels['points'] = S['k'] <= A['kr'] * B['kr']
    kernels['pointsAdd'] = S['k'] <= S['k'] + A['kr'] * B['kr']
    # another block at every second point, so that the entries of the result differ
    spp = blocks(16)
    spp[::2, 6:, :] = spp[1::2, :6, :] = False
    X, T = Tensor('X', (16, 9)), rotation(16, spp=spp)
    kernels['blocks'] = O['kp'] <= X['kq'] * T['kqp']
    kernels['blocksAdd'] = O['kp'] <= O['kp'] + X['kq'] * T['kqp']
    # the first of the products that are summed has fewer entries than the next
    spp = np.ones((16, 3, 2, 4), dtype=bool)
    spp[:, 0, :, 1:] = spp[4, :, :, 2:] = spp[9, 0] = False
    C, D = rotation(16, 'C', np.ones((16, 2, 3), dtype=bool)), rotation(16, 'D', spp)
    kernels['sums'] = Tensor('W', (16, 4))['kc'] <= C['kba'] * D['kabc']
    # no point where anything is left
    E, F = rotation(16, 'E', one & (np.arange(5) < 2)), rotation(16, 'F', other & (np.arange(5) > 2))
    kernels['nothing'] = S['k'] <= E['kr'] * F['kr']
    return kernels


@pytest.mark.skipif(shutil.which('c++') is None, reason='needs a C++ compiler')
@pytest.mark.parametrize('arch', ['dhsw', 'sskx'])
def test_the_kernels_give_what_the_plain_loops_give(tmp_path, arch):
    useArchitectureIdentifiedBy(arch)
    kernels = differing()
    out = tmp_path / 'gen'
    (out / 'cxxtest').mkdir(parents=True)
    generate(out, kernels, arch)
    (out / 'cxxtest' / 'TestSuite.h').write_text(STUB)
    tests = re.findall(r'void (test\w+)\(\)', (out / 'KernelTest.t.h').read_text())
    assert len(tests) == len(kernels)
    calls = '\n'.join(f'  suite.{test}();' for test in tests)
    (tmp_path / 'main.cpp').write_text(f"""
#include "KernelTest.t.h"
int main() {{
  yateto::unit_test::KernelTestSuite suite;
{calls}
  return CxxTest::TestSuite::failures;
}}
""")
    sources = [str(tmp_path / 'main.cpp')] + [str(out / name) for name in ('init.cpp', 'tensor.cpp', 'kernel.cpp', 'pool.cpp', 'subroutine.cpp')]
    built = subprocess.run(['c++', '-std=c++17', '-O2', '-fopenmp-simd', f'-I{INCLUDE}', f'-I{out}', *sources,
                            '-o', str(tmp_path / 'run')], capture_output=True, text=True)
    assert built.returncode == 0, built.stderr[-3000:]
    ran = subprocess.run([str(tmp_path / 'run')], capture_output=True, text=True)
    assert ran.returncode == 0, ran.stdout
