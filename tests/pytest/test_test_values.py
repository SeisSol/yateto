"""What the generated unit tests fill their tensors with."""

import re

import numpy as np
import pytest

from yateto.arch import useArchitectureIdentifiedBy
from yateto.codegen.factory import UnitTestFactory
from yateto.type import Datatype

MAX_VALUE = 512
SCALE = 1 / 512


@pytest.fixture
def factory():
    return UnitTestFactory(None, useArchitectureIdentifiedBy('dhsw'), None, None)


def fill(factory, datatype, count):
    span = factory._valueSpan(datatype, MAX_VALUE)
    return [factory._value(datatype, offset, span, SCALE) for offset in range(count)]


@pytest.mark.parametrize('datatype', [Datatype.I8, Datatype.I16, Datatype.F32, Datatype.F64])
def test_the_pattern_takes_every_value_before_it_repeats_one(factory, datatype):
    span = factory._valueSpan(datatype, MAX_VALUE)
    scale = SCALE if datatype.isFloat() else 1
    values = fill(factory, datatype, 2 * span)
    assert sorted(values[:span]) == [scale * (i + 1) for i in range(span)]
    assert values[span:] == values[:span]


@pytest.mark.parametrize('datatype', [Datatype.BOOL, Datatype.I8, Datatype.F32])
def test_the_generated_loop_fills_the_same_values(factory, datatype):
    span = factory._valueSpan(datatype, MAX_VALUE)
    for factory._rand in (0, 5, 700):
        expression = factory._valueExpression(datatype, 'i', span, SCALE)
        expression = re.sub(r'static_cast<\w+>', '', expression)
        generated = [eval(expression, {'i': i}) for i in range(600)]
        assert generated == fill(factory, datatype, 600)


def test_no_smooth_operator_maps_the_pattern_to_zero(factory):
    """A ramp has zero second differences, and a matrix filled with one has
    rank two: what a derivative makes of them is only its rounding."""
    values = np.array(fill(factory, Datatype.F64, 32 * 32)).reshape((32, 32))
    for axis in range(2):
        for order in range(1, 8):
            assert np.max(np.abs(np.diff(values, order, axis=axis))) > 0.1
    assert np.linalg.matrix_rank(values) > 4
