"""
Pytest configuration and fixtures for the Yateto Python unit-test suite.

These tests exercise Yateto's compiler-style pipeline purely in Python
(frontend DSL -> AST passes -> control-flow graph).  They intentionally
stop before C++ code generation / compilation, so they are fast, do not
depend on libxsmm / PSpaMM / CxxTest / a C++ toolchain, and can run
everywhere the `yateto` package imports.

The matching C++/code-gen integration tests live under ``tests/code-gen``
and are driven by the GitHub Actions workflow ``yateto-cpu.yml`` - we
do not duplicate them here.
"""
from __future__ import annotations

import os
import sys

import pytest


# Make the yateto source tree importable even when the package has not been
# installed via ``pip install -e .`` (e.g. when running the tests locally
# straight from a clone).
_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

# ---------------------------------------------------------------------------
# Common fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def noArchitectureIsLeft():
    """What a test sets for the layouts to align against ends with the test."""
    from yateto.memory import MemoryLayout

    yield
    MemoryLayout.DEFAULT_ALIGNMENT_ARCH = None


@pytest.fixture
def arch():
    """A host architecture used when passes need alignment info.

    ``dhsw`` = double precision on Haswell.  Same default as the example
    scripts.  We re-set the layout's global alignment reference on every
    test so no state leaks between tests.
    """
    from yateto import useArchitectureIdentifiedBy

    yield useArchitectureIdentifiedBy("dhsw")


@pytest.fixture
def square_tensors():
    """A handful of 8x8 tensors, useful for most elementwise/matmul tests."""
    from yateto import Tensor

    N = 8
    return {
        "N": N,
        "A": Tensor("A", (N, N)),
        "B": Tensor("B", (N, N)),
        "C": Tensor("C", (N, N)),
    }


@pytest.fixture
def deduced():
    """Helper that runs ``DeduceIndices`` on an AST and returns the result.

    ``DeduceIndices`` is the first mandatory pass after the DSL builds the
    tree - without it most other visitors/transformers are not meaningful,
    so almost every test needs it.
    """
    from yateto.ast.transformer import DeduceIndices

    def _deduce(ast, target=None):
        return DeduceIndices(target).visit(ast)

    return _deduce


@pytest.fixture
def run_ast_pipeline(arch):
    """Push an AST through the middle-end up to the point where flops are
    countable.  Returns the (transformed) AST so tests can inspect it.
    """
    from yateto.ast.transformer import (
        DeduceIndices,
        EquivalentSparsityPattern,
        SetSparsityPattern,
        StrengthReduction,
    )
    from yateto.ast.cost import BoundingBoxCostEstimator

    def _run(ast):
        ast = DeduceIndices().visit(ast)
        ast = EquivalentSparsityPattern().visit(ast)
        ast = StrengthReduction(BoundingBoxCostEstimator).visit(ast)
        ast = SetSparsityPattern().visit(ast)
        return ast

    return _run


@pytest.fixture
def run_unit_tests(tmp_path):
    """Generate kernels, compile them, and run the unit tests yateto generates
    for them, which compare what each of them computes with plain loops over
    its formula.  Returns the code of the kernels.  There are no GEMM tools but
    those given as ``tools``, whose routines may need ``flags`` to compile.
    The options are those of ``Generator.generate``.
    """
    import pathlib
    import re
    import shutil
    import subprocess

    from yateto import Generator, useArchitectureIdentifiedBy
    from yateto.gemm_configuration import GeneratorCollection

    if shutil.which('c++') is None:
        pytest.skip('needs a C++ compiler')

    def _run(kernels, arch='dhsw', tools=(), flags=(), **options):
        out = tmp_path / 'gen'
        (out / 'cxxtest').mkdir(parents=True)
        host = useArchitectureIdentifiedBy(arch)
        generator = Generator(host)
        for name, kernel in kernels.items():
            generator.add(name, kernel)
        generator.generate(str(out), gemm_cfg=GeneratorCollection([tool(host) for tool in tools]), **options)
        (out / 'cxxtest' / 'TestSuite.h').write_text("""
#pragma once
#include <cstdio>
namespace CxxTest { struct TestSuite { static inline int failures = 0; }; }
#define TS_ASSERT_LESS_THAN(a, b) \\
  if (!((a) < (b))) { std::printf("%s: %g\\n", __func__, static_cast<double>(a)); ++CxxTest::TestSuite::failures; }
""")
        tests = re.findall(r'void (test\w+)\(\)', (out / 'KernelTest.t.h').read_text())
        assert len(tests) == len(kernels)
        calls = '\n'.join(f'  suite.{test}();' for test in tests)
        (tmp_path / 'main.cpp').write_text(f"""
#include "KernelTest.t.h"
int main() {{
  yateto::unit_test::KernelTestSuite suite;
{calls}
  return CxxTest::TestSuite::failures > 0;
}}
""")
        include = pathlib.Path(__file__).resolve().parents[2] / 'include'
        sources = [str(out / name) for name in ('init.cpp', 'tensor.cpp', 'kernel.cpp', 'pool.cpp', 'subroutine.cpp')]
        built = subprocess.run(['c++', '-std=c++17', '-O1', '-fopenmp-simd', *flags, f'-I{include}', f'-I{out}',
                                str(tmp_path / 'main.cpp'), *sources, '-o', str(tmp_path / 'run')],
                               capture_output=True, text=True)
        assert built.returncode == 0, built.stderr[-3000:]
        ran = subprocess.run([str(tmp_path / 'run')], capture_output=True, text=True)
        assert ran.returncode == 0, ran.stdout
        return (out / 'kernel.cpp').read_text()

    return _run
