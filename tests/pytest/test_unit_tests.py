"""The unit tests a generator writes for its kernels.

Every kernel is tested against a reference the test computes itself. For
doctest, the test of a kernel is a function of its own, in the namespace
`unit_test` in that of the kernels, and the one test case of the generator
runs each of them in a subcase: written into the subcases themselves, the
tests of all kernels would be one function, which a compiler takes several
times as long for as for the functions it is made of. `generate` writes the
tests for the frameworks `unit_tests` names, both by default.
"""
from __future__ import annotations

import re

import pytest

from yateto import Generator, Scalar, Tensor, simpleParameterSpace, useArchitectureIdentifiedBy
from yateto import functions as yf
from yateto.gemm_configuration import GeneratorCollection
from yateto.type import Datatype

DOCTEST = 'test-kernel.cpp'
CXXTEST = 'KernelTest.t.h'


def generate(out, **kwargs):
    """A kernel and a family of two, generated into `out`."""
    g = Generator(useArchitectureIdentifiedBy('dhsw'))
    A = Tensor('A', (4, 4))
    B = Tensor('B', (4, 4))
    C = Tensor('C', (4, 4))
    g.add('product', C['ij'] <= A['ik'] * B['kj'])
    g.addFamily('scaled', simpleParameterSpace(2), lambda i: C['ij'] <= (i + 1.0) * A['ij'])
    out.mkdir(exist_ok=True)
    g.generate(str(out), gemm_cfg=GeneratorCollection([]), **kwargs)
    return out


class TestDoctest:
    @pytest.fixture
    def source(self, tmp_path):
        return (generate(tmp_path) / DOCTEST).read_text()

    def test_every_kernel_is_tested_in_a_function_of_its_own(self, source):
        namespace = re.search(r'namespace yateto \{\s*namespace unit_test \{(.*)\} // namespace unit_test',
                              source, re.DOTALL)
        assert namespace is not None
        assert re.findall(r'^ *void (\w+)\(\) \{', namespace.group(1), re.MULTILINE) == \
            ['product', '_scaled_0', '_scaled_1']

    def test_the_test_case_runs_each_function_in_a_subcase(self, source):
        test_case = source[source.index('TEST_CASE("yateto kernels for \\"yateto\\"")'):]
        assert re.findall(r'SUBCASE\("(\w+)"\) \{ yateto::unit_test::(\w+)\(\); \}', test_case) == \
            [('product', 'product'), ('_scaled_0', '_scaled_0'), ('_scaled_1', '_scaled_1')]


class TestScalars:
    def test_an_expression_reads_the_members_of_a_family(self, tmp_path):
        """A kernel holds the members of a family of scalars in one member, which it indexes; its
        test holds each of them in a variable."""
        g = Generator(useArchitectureIdentifiedBy('dhsw'))
        A = Tensor('A', (4, 4))
        B = Tensor('B', (4, 4))
        weight = [Scalar(f'weight({i})') for i in range(3)]
        g.add('scaled', B['ij'] <= (weight[1] * weight[2]) * A['ij'])
        g.generate(str(tmp_path), gemm_cfg=GeneratorCollection([]))

        def expression(file):
            found = re.search(r'double const _s\d+ = (.*);', (tmp_path / file).read_text())
            assert found is not None
            return found.group(1)

        kernel = expression('kernel.cpp')
        assert 'weight(1)' in kernel and 'weight(2)' in kernel
        assert expression(DOCTEST) == re.sub(r'weight\((\d)\)', r'weight_\1', kernel)


class TestConditions:
    @staticmethod
    def source(tmp_path, count):
        """The test of a kernel with `count` statements, each under a condition of a family."""
        g = Generator(useArchitectureIdentifiedBy('dhsw'))
        A = Tensor('A', (4, 4))
        statements = []
        for i in range(count):
            applies = Tensor(f'applies({i})', (), datatype=Datatype.BOOL)
            statements.append(yf.assignIf(applies[''], Tensor(f'B({i})', (4, 4))['ij'], A['ij']))
        g.add('copies', statements)
        g.generate(str(tmp_path), gemm_cfg=GeneratorCollection([]))
        return (tmp_path / DOCTEST).read_text()

    def test_the_reference_reads_the_members_of_a_family(self, tmp_path):
        """A kernel indexes the family, and its test has a variable for each member, whose value
        depends on the case and which the test hands to the kernel."""
        source = self.source(tmp_path, 3)
        assert re.findall(r'if \(+(\w+)\[0\]\)+ \{', source) == [f'applies_{i}' for i in range(3)]
        for i in range(3):
            assert re.search(rf'\bbool applies_{i}\[1\]', source)
            assert f'krnl.applies({i}) = applies_{i};' in source

    @pytest.mark.parametrize('count, cases', [(1, 2), (3, 8), (4, 16), (7, 16)])
    def test_every_condition_holds_in_some_cases_and_not_in_others(self, tmp_path, count, cases):
        source = self.source(tmp_path, count)
        assert f'_case < {cases}; ++_case' in source
        bits = [int(bit) for bit in re.findall(r'\(_case >> (\d+)\) & 1', source)]
        assert len(bits) == count
        assert all(2 ** (bit + 1) <= cases for bit in bits)

    def test_the_bits_of_a_number_are_set_one_by_one(self, tmp_path):
        g = Generator(useArchitectureIdentifiedBy('dhsw'))
        A, number = Tensor('A', (4, 4)), Tensor('number', (), datatype=Datatype.I64)
        g.add('copies', [yf.assignIf(yf.bit(number[''], position), Tensor(f'B({i})', (4, 4))['ij'], A['ij'])
                         for i, position in enumerate((0, 7, 40))])
        g.generate(str(tmp_path), gemm_cfg=GeneratorCollection([]))
        source = (tmp_path / DOCTEST).read_text()
        assert '_case < 8; ++_case' in source
        set_ = re.findall(r'static_cast<(\w+)>\(\(_case >> (\d+)\) & 1\) << (\d+)', source)
        assert [(datatype, int(position)) for datatype, _, position in set_] == [
            ('int64_t', 0), ('int64_t', 7), ('int64_t', 40)]
        assert sorted(int(bit) for _, bit, _ in set_) == [0, 1, 2]


class TestFrameworks:
    def test_both_by_default(self, tmp_path):
        generate(tmp_path)
        assert (tmp_path / DOCTEST).is_file()
        assert (tmp_path / CXXTEST).is_file()

    @pytest.mark.parametrize('unit_tests, written', [
        ('doctest', [DOCTEST]),
        (['doctest'], [DOCTEST]),
        ('cxxtest', [CXXTEST]),
        (('cxxtest', 'doctest'), [CXXTEST, DOCTEST]),
        ((), []),
    ])
    def test_only_for_those_asked_for(self, tmp_path, unit_tests, written):
        generate(tmp_path, unit_tests=unit_tests)
        assert sorted(name for name in (DOCTEST, CXXTEST) if (tmp_path / name).is_file()) == written

    def test_the_kernels_do_not_depend_on_them(self, tmp_path):
        both = generate(tmp_path / 'both')
        none = generate(tmp_path / 'none', unit_tests=())
        assert sorted(p.name for p in none.iterdir()) == \
            sorted(p.name for p in both.iterdir() if p.name not in (DOCTEST, CXXTEST))
        for path in none.iterdir():
            assert path.read_text() == (both / path.name).read_text(), path.name

    def test_an_unknown_framework_is_named(self, tmp_path):
        with pytest.raises(ValueError, match='gtest'):
            generate(tmp_path, unit_tests=['doctest', 'gtest'])
