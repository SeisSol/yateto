"""
Tests for how a kernel stores truth values between two loops.

As wide as the numbers next to them, so that they do not decide how many
iterations a compiler runs at once. Again, most of it is where that is left
alone: a truth value that somebody else reads is stored the way that one reads
it, and one that is calculated with had better be easy to convert.
"""
from __future__ import annotations

import contextlib
import io
import pathlib
import re
import tempfile

import pytest

import yateto.functions as yf
from yateto import Datatype, Generator, Tensor, useArchitectureIdentifiedBy
from yateto.gemm_configuration import GeneratorCollection

N = 6


def emit(statements, arch='dhsw'):
    """The generated kernel body for one kernel made of `statements`."""
    generator = Generator(useArchitectureIdentifiedBy(arch))
    generator.add('k', statements)
    with tempfile.TemporaryDirectory() as out:
        with contextlib.redirect_stdout(io.StringIO()):
            generator.generate(out, gemm_cfg=GeneratorCollection([]))
        code = (pathlib.Path(out) / 'kernel.cpp').read_text()
    body = code[code.index('k::execute'):]
    return body[:body.index('\n  }\n')]


def storage(body, name):
    """As what the kernel stores a temporary."""
    return re.search(rf'(\w+)\* {name};', body).group(1)


class Mask:
    """A truth value per entry, which a loop of its own asks about before the
    kernel goes on to use it."""

    def __init__(self, **kwargs):
        self.A, self.B, self.C, self.D = (Tensor(name, (N,)) for name in 'ABCD')
        self.holds = Tensor('holds', (N,), datatype=Datatype.BOOL, temporary=True)
        self.flag = Tensor('flag', (), datatype=Datatype.BOOL, **kwargs)

    def decide(self):
        return self.holds['i'] <= yf.greater(self.A['i'], self.B['i'])

    def ask(self, operation=yf.any):
        return self.flag[''] <= operation(self.holds['i'], 'i')

    def use(self):
        return self.C['i'] <= yf.where(self.holds['i'], self.A['i'], self.B['i'])


class TestWidens:
    @pytest.mark.parametrize('arch, wide', [('dhsw', 'int64_t'), ('shsw', 'int32_t')])
    def test_a_mask_is_as_wide_as_the_numbers(self, arch, wide):
        mask = Mask()
        body = emit([mask.decide(), mask.ask(), mask.use()], arch)
        assert storage(body, 'holds') == wide
        assert f'sizeof({wide})' in body or 'memset(holds' not in body

    def test_what_masks_are_combined_to_is_wide_as_well(self):
        mask = Mask()
        both = Tensor('both', (N,), datatype=Datatype.BOOL, temporary=True)
        body = emit([mask.decide(), mask.ask(),
                     both['i'] <= yf.logical_not(mask.holds['i']),
                     Tensor('other', (), datatype=Datatype.BOOL)[''] <= yf.any(both['i'], 'i'),
                     mask.C['i'] <= yf.where(both['i'], mask.A['i'], mask.B['i'])])
        assert storage(body, 'both') == 'int64_t'

    @pytest.mark.parametrize('operation, combine, first', [
        (yf.any, '|', 0), (yf.all, '&', 1)])
    def test_whether_any_or_all_hold_takes_several_at_once(self, operation, combine, first):
        mask = Mask()
        body = emit([mask.decide(), mask.ask(operation), mask.use()])
        assert f'int64_t _acc = static_cast<int64_t>({first}LL);' in body
        assert f'#pragma omp simd reduction({combine}:_acc)' in body


    @pytest.mark.parametrize('arch, wide', [('dhsw', 'int64_t'), ('shsw', 'int32_t')])
    def test_what_lies_between_two_folds_is_as_wide_as_the_mask(self, arch, wide):
        """GCC 13 loses it otherwise, on Arm with SVE."""
        A, B, C = (Tensor(name, (N, N)) for name in 'ABC')
        holds = Tensor('holds', (N, N), datatype=Datatype.BOOL, temporary=True)
        flag = Tensor('flag', (), datatype=Datatype.BOOL)
        body = emit([holds['ij'] <= yf.greater(A['ij'], B['ij']),
                     flag[''] <= yf.any(holds['ij'], 'ij'),
                     C['ij'] <= yf.where(holds['ij'], A['ij'], B['ij'])], arch)
        assert storage(body, 'holds') == wide
        between = re.search(r'(\w+)\[[^\]]*\] = _acc;', body).group(1)
        assert storage(body, between) == wide
        assert body.count(f'{wide} _acc = ') == 2

    def test_a_mask_next_to_a_mask_only_is_as_wide(self):
        mask = Mask(temporary=True)
        neither = Tensor('neither', (N,), datatype=Datatype.BOOL, temporary=True)
        # (the guard keeps the loop apart from the one with the numbers)
        body = emit([mask.decide(), mask.ask(), mask.use(),
                     yf.assignIf(mask.flag[''], neither['i'], yf.logical_not(mask.holds['i'])),
                     yf.assignIf(mask.flag[''], Tensor('every', (), datatype=Datatype.BOOL)[''],
                                 yf.all(neither['i'], 'i'))])
        assert storage(body, 'holds') == 'int64_t'
        assert storage(body, 'neither') == 'int64_t'


class TestDeclines:
    def test_an_operand_is_stored_as_its_owner_has_it(self):
        mask = Mask()
        mask.holds = Tensor('holds', (N,), datatype=Datatype.BOOL)
        body = emit([mask.ask(), mask.use()])
        assert 'int64_t' not in body
        # as wide as what it goes over, which is a byte here
        assert 'int8_t _acc' in body and 'simd reduction(|:_acc)' in body

    def test_what_is_calculated_with_stays_a_byte(self):
        """Several wide integers at once are no numbers to most processors."""
        mask = Mask()
        body = emit([mask.decide(), mask.ask(),
                     mask.D['i'] <= yf.cast(mask.holds['i'], Datatype.F64) * mask.A['i']])
        assert storage(body, 'holds') == 'bool'

    def test_a_guard_reads_a_truth_value(self):
        mask = Mask(temporary=True)
        body = emit([mask.decide(), mask.ask(),
                     yf.assignIf(mask.flag[''], mask.C['i'],
                                 yf.where(mask.holds['i'], mask.A['i'], mask.B['i']))])
        assert storage(body, 'flag') == 'bool'
        assert storage(body, 'holds') == 'int64_t'

    def test_a_loop_that_is_vectorized_folds_as_it_did(self):
        """There is one answer per entry of the loop around it, and that loop
        takes several of them at once."""
        A, B = (Tensor(name, (N, N)) for name in 'AB')
        holds = Tensor('holds', (N, N), datatype=Datatype.BOOL, temporary=True)
        flags = Tensor('flags', (N,), datatype=Datatype.BOOL)
        body = emit([holds['ij'] <= yf.greater(A['ij'], B['ij']),
                     flags['i'] <= yf.any(holds['ij'], 'j')])
        assert 'int64_t _acc' in body
        assert 'reduction(' not in body
