"""The external generator interface: what an exporter such as TensorForge sees.

An exporter is registered under a target name and replaces the built-in factory
for that target.
"""

import json
import os
import pathlib
import re
import shutil
import subprocess
import tempfile

import numpy as np
import pytest

from yateto import Generator, GeneratorCollection, Scalar, Tensor, simpleParameterSpace
from yateto.arch import useArchitectureIdentifiedBy
from yateto import ir
from yateto.codegen.factory import ExportedStatement, ExportFactory, ExportGenerator
from yateto.codegen.lowering import lower
from yateto.guard import Guard
from yateto.type import Datatype

import yateto.functions as yf

N = 4


class Collector(ExportGenerator):
    """Records the description instead of emitting anything."""

    def __init__(self, arch, attrs=None):
        super().__init__(arch, attrs)
        self.kernel = None
        self.operations = []
        self.tensors = []

    def add_kernel(self, description):
        self.kernel = description
        self.operations = description["operations"]
        self.tensors = description["tensors"]

    def generate(self, cpp, cache):
        pass


def export(statements, target='gpu', exporter=Collector):
    """Generate with an exporter installed for `target` and return it."""
    arch = useArchitectureIdentifiedBy('dhsw', 'dsm_86', 'cuda')
    collector = {}

    def make(a, attrs=None):
        collector['it'] = exporter(a, attrs)
        return collector['it']

    generator = Generator(arch)
    for i, statement in enumerate(statements):
        generator.add(f'k{i}', statement, target=target)
    with tempfile.TemporaryDirectory() as out:
        generator.generate(out, gemm_cfg=GeneratorCollection([]),
                           routine_exporters={target: make})
    return collector['it']


def emitted(statements, target='gpu'):
    """The generated kernel source for statements handed to an exporter."""
    arch = useArchitectureIdentifiedBy('dhsw', 'dsm_86', 'cuda')

    def make(a, attrs=None):
        return Collector(a, attrs)

    generator = Generator(arch)
    for i, statement in enumerate(statements):
        generator.add(f'k{i}', statement, target=target)
    with tempfile.TemporaryDirectory() as out:
        generator.generate(out, gemm_cfg=GeneratorCollection([]),
                           routine_exporters={target: make})
        return (pathlib.Path(out) / 'kernel.cpp').read_text()


@pytest.fixture
def tensors():
    return {
        'A': Tensor('A', (N, N)),
        'B': Tensor('B', (N, N)),
        'out': Tensor('out', (N, N)),
        'scalar': Tensor('scalar', ()),
        'flag': Tensor('flag', (), datatype=Datatype.BOOL),
        'other': Tensor('other', (), datatype=Datatype.BOOL),
    }


class TestExporterRegistration:
    def test_an_exporter_replaces_the_target_factory(self, tensors):
        t = tensors
        collector = export([t['out']['ij'] <= yf.sqrt(t['A']['ij'])])
        assert collector.operations, 'the exporter received nothing'

    def test_elementwise_is_exported_with_its_operation(self, tensors):
        t = tensors
        collector = export([t['out']['ij'] <= yf.sqrt(t['A']['ij'])])
        kinds = {op['type'] for op in collector.operations}
        assert 'elementwise' in kinds
        assert 'Sqrt' in {op.get('optype') for op in collector.operations}

    def test_a_gemm_is_exported_as_multilinear(self, tensors):
        t = tensors
        collector = export([t['out']['ij'] <= t['A']['ik'] * t['B']['kj']])
        assert 'multilinear' in {op['type'] for op in collector.operations}

    def test_a_reduction_is_exported_with_its_operation(self, tensors):
        t = tensors
        collector = export([t['scalar'][''] <= yf.sum(t['A']['ij'], 'ij')])
        reductions = [op for op in collector.operations if op['type'] == 'reduction']
        assert reductions
        assert all(op['optype'] == 'Add' for op in reductions)

    def test_a_reduction_states_how_far_its_operand_goes(self, tensors):
        # only the first two rows of C hold anything: a fold that looks at the
        # storage alone does not learn that the others are zero
        spp = np.zeros((N, N + 1), dtype=bool)
        spp[:2, :] = True
        C = Tensor('C', (N, N + 1), spp=spp)
        collector = export([tensors['scalar'][''] <= yf.max(C['ij'], 'ij')])
        reductions = [op for op in collector.operations if op['type'] == 'reduction']
        assert reductions
        sizes = {'i': N, 'j': N + 1}
        for op in reductions:
            assert op['extents'] == [sizes[index] for index in op['args'][0]['indices']]
        first = [op for op in reductions if len(op['args'][0]['indices']) == 2]
        assert first, 'one of the folds reads C itself'


class TestRankZeroTensors:
    """Condition variables and scalar reduction results are rank-0."""

    def test_a_rank_zero_result_is_exported(self, tensors):
        t = tensors
        collector = export([t['scalar'][''] <= yf.sum(t['A']['ij'], 'ij')])
        shapes = {d['name']: d['storage']['shape'] for d in collector.tensors}
        assert shapes['scalar'] == []

    def test_a_rank_zero_condition_is_exported(self, tensors):
        t = tensors
        collector = export([yf.assignIf(t['flag'][''], t['out']['ij'],
                                        yf.sqrt(t['A']['ij']))])
        assert 'flag' in {d['name'] for d in collector.tensors}

    def test_addressing_and_datatype_reach_the_exporter(self, tensors):
        t = tensors
        collector = export([yf.assignIf(t['flag'][''], t['out']['ij'],
                                        yf.sqrt(t['A']['ij']))])
        flag = next(d for d in collector.tensors if d['name'] == 'flag')
        assert flag['datatype'] == 'bool'
        assert flag['addressing']


class TestExportedGuards:
    def test_an_unguarded_operation_has_an_empty_guard(self, tensors):
        t = tensors
        collector = export([t['out']['ij'] <= yf.sqrt(t['A']['ij'])])
        assert all(op['condition'] == [] for op in collector.operations)

    def test_a_guard_exports_as_a_flat_literal_list(self, tensors):
        t = tensors
        collector = export([yf.assignIf(t['flag'][''], t['out']['ij'],
                                        yf.sqrt(t['A']['ij']))])
        guarded = [op for op in collector.operations if op['condition']]
        assert guarded
        for op in guarded:
            for literal in op['condition']:
                assert set(literal) == {'tensor', 'version', 'negated'}
                assert literal['negated'] is False

    def test_the_guard_names_the_condition_tensor(self, tensors):
        t = tensors
        collector = export([yf.assignIf(t['flag'][''], t['out']['ij'],
                                        yf.sqrt(t['A']['ij']))])
        named = {literal['tensor']['name']
                 for op in collector.operations for literal in op['condition']}
        assert named == {'flag'}

    def test_nested_conditions_export_as_a_conjunction(self, tensors):
        t = tensors
        collector = export([[
            yf.assignIf(t['flag'][''], t['other'][''],
                        yf.any(yf.greater(t['A']['ij'], t['B']['ij']), 'ij')),
            yf.assignIf(t['other'][''], t['out']['ij'], yf.sqrt(t['A']['ij'])),
        ]])
        widest = max((op['condition'] for op in collector.operations), key=len)
        assert {literal['tensor']['name'] for literal in widest} == {'flag', 'other'}

    def test_an_operation_that_can_never_run_is_not_exported(self, tensors):
        """A guard that is a contradiction produces no operation at all.

        `None` and `[]` are both falsy, so an exporter cannot tell "never" from
        "always" by reading the field; the C++ factory emits nothing for such
        an action either.
        """
        from yateto.codegen.factory import ExportFactory
        from yateto.controlflow.graph import Guard

        collector = export([tensors['out']['ij'] <= tensors['A']['ij']])
        assert collector.operations
        for op in collector.operations:
            assert op['condition'] is not None

        factory = ExportFactory.__new__(ExportFactory)
        factory.operations = []
        assert factory._handleCondition(Guard.never()) is None
        factory._emit({'condition': factory._handleCondition(Guard.never())},
                      Guard.never(), None)
        assert factory.operations == []
        factory._emit({'condition': factory._handleCondition(Guard.always())},
                      Guard.always(), None)
        assert len(factory.operations) == 1

    def test_a_rewritten_condition_gets_a_new_version(self, tensors):
        t = tensors
        collector = export([[
            t['flag'][''] <= yf.any(yf.greater(t['A']['ij'], t['B']['ij']), 'ij'),
            yf.assignIf(t['flag'][''], t['out']['ij'], yf.sqrt(t['A']['ij'])),
            t['flag'][''] <= yf.any(yf.greater(t['B']['ij'], t['A']['ij']), 'ij'),
            yf.assignIf(t['flag'][''], t['out']['ij'], yf.sqrt(t['B']['ij'])),
        ]])
        versions = {literal['version']
                    for op in collector.operations for literal in op['condition']}
        assert len(versions) == 2, 'the two values of `flag` must be distinguishable'


class TestBitsOfANumber:
    """One number can hold the conditions of many statements, each by a bit of it."""

    class Newer(Collector):
        INTERFACE_VERSION = ExportGenerator.BITS_VERSION

    @pytest.fixture
    def number(self):
        return Tensor('number', (), datatype=Datatype.I32)

    @staticmethod
    def statements(tensors, number):
        A, out = tensors['A'], tensors['out']
        return [[yf.assignIf(yf.bit(number[''], 5), out['ij'], yf.sqrt(A['ij'])),
                 yf.assignIf(yf.bit(number[''], 0), tensors['scalar'][''], yf.sum(A['ij'], 'ij'))]]

    def test_a_literal_states_its_bit(self, tensors, number):
        collector = export(self.statements(tensors, number), exporter=self.Newer)
        literals = [literal for op in collector.operations for literal in op['condition']]
        assert {literal['bit'] for literal in literals} == {0, 5}
        for literal in literals:
            assert set(literal) == {'tensor', 'version', 'negated', 'bit'}
            assert literal['tensor']['name'] == 'number'
        # one operand for all of them
        [described] = [tensor for tensor in collector.tensors if tensor['name'] == 'number']
        assert described['datatype'] == 'i32'
        assert described['storage']['shape'] == []

    def test_a_number_as_a_whole_has_no_bit(self, tensors, number):
        collector = export([yf.assignIf(number[''], tensors['out']['ij'], yf.sqrt(tensors['A']['ij']))],
                           exporter=self.Newer)
        literals = [literal for op in collector.operations for literal in op['condition']]
        assert literals
        assert all('bit' not in literal for literal in literals)
        assert collector.kernel['version'] == ExportGenerator.INTERFACE_VERSION

    def test_a_bit_next_to_a_condition_that_is_none(self, tensors, number):
        t = tensors
        collector = export([[
            yf.assignIf(yf.bit(number[''], 3), t['other'][''],
                        yf.any(yf.greater(t['A']['ij'], t['B']['ij']), 'ij')),
            yf.assignIf(t['other'][''], t['out']['ij'], yf.sqrt(t['A']['ij'])),
        ]], exporter=self.Newer)
        widest = max((op['condition'] for op in collector.operations), key=len)
        assert {literal['tensor']['name']: literal.get('bit') for literal in widest} == {'number': 3, 'other': None}

    def test_only_such_a_kernel_states_the_version_for_it(self, tensors, number):
        """An exporter that speaks no newer version than the others need still gets the others."""
        def versions(exporter):
            sent = []

            class Recorder(exporter):
                def add_kernel(self, description):
                    sent.append(description['version'])

            arch = useArchitectureIdentifiedBy('dhsw', 'dsm_86', 'cuda')
            generator = Generator(arch)
            generator.add('plain', tensors['out']['ij'] <= yf.sqrt(tensors['A']['ij']), target='gpu')
            generator.add('bits', self.statements(tensors, number)[0], target='gpu')
            with tempfile.TemporaryDirectory() as out:
                generator.generate(out, gemm_cfg=GeneratorCollection([]), routine_exporters={'gpu': Recorder})
            return sent

        assert versions(self.Newer) == [ExportGenerator.INTERFACE_VERSION, ExportGenerator.BITS_VERSION]
        with pytest.raises(RuntimeError, match=r"bit of number .*That takes version 11"):
            versions(Collector)


class TestExportedScalars:
    """A derived scalar reaches the external generator as a named operand; the
    prologue that computes it runs before the routine call."""

    def test_a_named_scalar_is_exported_by_name(self, tensors):
        t = tensors
        from yateto.type import Scalar
        collector = export([t['out']['ij'] <= Scalar('alpha') * t['A']['ij']])
        factors = {op['linear']['alpha']['name'] for op in collector.operations}
        assert 'alpha' in factors

    def test_a_derived_scalar_is_exported_by_name(self, tensors):
        t = tensors
        from yateto.type import Scalar
        alpha, beta = Scalar('alpha'), Scalar('beta')
        collector = export([t['out']['ij'] <= (alpha * beta) * t['A']['ij']])
        factors = {op['linear']['alpha']['name'] for op in collector.operations}
        assert any(name.startswith('_s') for name in factors), factors
        # the expression itself stays on the host; the generator sees one value
        assert 'alpha' not in factors and 'beta' not in factors

    def test_a_numeric_factor_is_exported_with_its_value(self, tensors):
        t = tensors
        collector = export([t['out']['ij'] <= 2.0 * t['A']['ij']])
        # the factor is referenced by name; the value sits in its descriptor
        factors = {op['linear']['alpha']['name'] for op in collector.operations}
        assert any(name.startswith('_scalar') for name in factors), factors
        values = {d['name']: d.get('values') for d in collector.tensors}
        assert any(v == {'kind': 'entries', 'data': [[[], 2.0]]}
                   for v in values.values()), values

    def test_a_factor_is_stated_once(self, tensors):
        """Never as an operand as well as alpha.

        Compared by value, not by name: listing it twice used to mint a second
        scalar tensor with the same value, which an exporter reading both the
        operands and alpha applies twice all the same.
        """
        t = tensors
        for statement in (t['out']['ij'] <= 2.0 * t['A']['ij'],
                          t['out']['ij'] <= 2.0 * t['A']['ik'] * t['B']['kj']):
            collector = export([statement])
            descriptors = {d['name']: d for d in collector.tensors}
            for op in collector.operations:
                factor = descriptors[op['linear']['alpha']['name']]
                for arg in op['args']:
                    operand = descriptors[arg['name']]
                    assert operand['values'] is None \
                        or operand['values'] != factor['values'], op


class TestExportedTensors:
    def test_every_operand_is_registered_as_a_tensor(self, tensors):
        t = tensors
        collector = export([t['out']['ij'] <= yf.sqrt(t['A']['ij'])])
        registered = {d['name'] for d in collector.tensors}
        for op in collector.operations:
            for arg in op['args']:
                assert arg['name'] in registered
            assert op['result']['name'] in registered

    def test_operands_carry_indices(self, tensors):
        t = tensors
        collector = export([t['out']['ij'] <= yf.sqrt(t['A']['ij'])])
        elementwise = next(op for op in collector.operations
                           if op['type'] == 'elementwise')
        assert all('indices' in arg for arg in elementwise['args'])

    def test_a_temporary_is_flagged(self, tensors):
        t = tensors
        collector = export([t['scalar'][''] <= yf.sum(t['A']['ij'], 'ij')])
        flags = {d['name']: d['flags']['temporary'] for d in collector.tensors}
        assert any(flags.values()), 'the intermediate reduction result is temporary'
        assert flags['A'] is False


class TestTheDescriptionIsData:
    """A kernel arrives as one object, and that object is data.

    It is written out and read back by the host-side tooling, so anything in
    it that only Python understands -- an `Indices`, a tuple used as a dict
    key -- is a field that tooling cannot carry.
    """

    def test_a_kernel_arrives_as_one_description(self, tensors):
        A, B, out = tensors['A'], tensors['B'], tensors['out']
        collector = export([out['ij'] <= A['ik'] * B['kj']])
        assert collector.kernel is not None
        assert set(collector.kernel) == {'version', 'tensors', 'operations'}
        assert collector.kernel['version'] == ExportGenerator.INTERFACE_VERSION

    def test_the_description_survives_a_round_trip_through_json(self, tensors):
        A, B, out = tensors['A'], tensors['B'], tensors['out']
        collector = export([
            out['ij'] <= A['ik'] * B['kj'],
            out['ij'] <= 2.0 * A['ij'] + B['ij'],
        ])
        assert json.loads(json.dumps(collector.kernel)) == collector.kernel

    def test_an_index_is_a_name(self, tensors):
        A, B, out = tensors['A'], tensors['B'], tensors['out']
        collector = export([out['ij'] <= A['ik'] * B['kj']])
        for operation in collector.operations:
            for ref in [operation['result']] + operation['args']:
                assert all(isinstance(index, str) for index in ref['indices'])

    def test_every_tensor_an_operation_names_is_in_the_description(self, tensors):
        A, B, out = tensors['A'], tensors['B'], tensors['out']
        collector = export([out['ij'] <= A['ik'] * B['kj']])
        known = {tensor['name'] for tensor in collector.tensors}
        for operation in collector.operations:
            for ref in [operation['result']] + operation['args']:
                assert ref['name'] in known


class TestConstantValues:
    """A tensor whose data is known states it in the description."""

    @staticmethod
    def _constant():
        data = np.zeros((N, N))
        data[0, 0] = 0.5
        data[1, 2] = -1.0
        return Tensor('C', (N, N), spp=data)

    def _exported(self, tensors):
        C = self._constant()
        collector = export([tensors['out']['ij'] <= C['ik'] * tensors['B']['kj']])
        return next(d for d in collector.tensors if d['name'] == 'C')

    def test_the_values_reach_the_exporter(self, tensors):
        assert self._exported(tensors)['values'] is not None

    def test_a_value_comes_with_the_entry_it_belongs_to(self, tensors):
        values = self._exported(tensors)['values']
        assert values['kind'] == 'entries'
        assert values['data'] == [[[0, 0], 0.5], [[1, 2], -1.0]]

    def test_a_tensor_without_values_states_none(self, tensors):
        C = self._constant()
        collector = export([tensors['out']['ij'] <= C['ik'] * tensors['B']['kj']])
        B = next(d for d in collector.tensors if d['name'] == 'B')
        assert B['values'] is None

    def test_the_values_survive_a_json_round_trip(self, tensors):
        C = self._constant()
        collector = export([tensors['out']['ij'] <= C['ik'] * tensors['B']['kj']])
        assert json.loads(json.dumps(collector.kernel)) == collector.kernel


class TestExportedAttributes:
    """What the caller states about a tensor's data reaches the exporter.

    Outside the interface version: every attribute only permits, so an
    exporter that does not read `attrs` builds the kernel it always built.
    And present only where a tensor states something, so a kernel whose
    tensors state nothing is described exactly as before.
    """

    @staticmethod
    def _product(star_attrs=None):
        star = Tensor('star', (N, N), attrs=star_attrs)
        Q = Tensor('Q', (N, N))
        out = Tensor('out', (N, N))
        collector = export([out['ij'] <= Q['ik'] * star['kj']])
        return collector.kernel, {d['name']: d for d in collector.tensors}

    def test_a_tensor_that_states_nothing_has_no_field(self):
        _, described = self._product()
        assert all('attrs' not in d for d in described.values())

    def test_a_claim_reaches_the_tensor_it_is_about(self):
        _, described = self._product({'temporal': 'invariant'})
        assert described['star']['attrs'] == {'temporal': 'invariant'}
        assert 'attrs' not in described['Q']
        assert 'attrs' not in described['out']

    def test_the_rest_of_the_last_block_reaches_it_as_a_number(self):
        _, described = self._product({'padded': 32})
        assert described['star']['attrs'] == {'padded': 32}
        assert 'attrs' not in described['Q']

    @pytest.mark.parametrize('attrs', [{'temporal': 'invariant'}, {'padded': 32}])
    def test_the_claim_is_the_only_difference(self, attrs):
        # Including the version: ignoring it gets nothing wrong.
        plain, _ = self._product()
        claimed, _ = self._product(attrs)
        for tensor in claimed['tensors']:
            tensor.pop('attrs', None)
        assert claimed == plain
        assert claimed['version'] == ExportGenerator.INTERFACE_VERSION

    def test_an_intermediate_result_states_nothing(self):
        star = Tensor('star', (N, N), attrs={'temporal': 'invariant'})
        A = Tensor('A', (N, N), attrs={'temporal': 'invariant'})
        out = Tensor('out', (N, N))
        collector = export([out['ij'] <= yf.sqrt(A['ik'] * star['kj'])])
        temporaries = [d for d in collector.tensors if d['flags']['temporary']]
        assert temporaries, 'the product is computed into a temporary'
        assert all('attrs' not in d for d in temporaries)

    def test_a_tensor_written_and_read_is_described_alike(self):
        # The occurrence that writes it is described from the operation's
        # result, the one that reads it from a variable: both have to say the
        # same, or the exporter refuses the name.
        A = Tensor('A', (N, N), attrs={'temporal': 'invariant'})
        B = Tensor('B', (N, N))
        out = Tensor('out', (N, N))
        collector = export([[A['ij'] <= B['ik'] * B['kj'],
                             out['ij'] <= A['ik'] * B['kj']]])
        described = [d for d in collector.tensors if d['name'] == 'A']
        assert [d['attrs'] for d in described] == [{'temporal': 'invariant'}]

    def test_a_named_factor_states_its_own(self):
        scale = Scalar('scale', attrs={'temporal': 'invariant'})
        A, out = Tensor('A', (N, N)), Tensor('out', (N, N))
        collector = export([out['ij'] <= scale * A['ij']])
        described = {d['name']: d for d in collector.tensors}
        assert described['scale']['attrs'] == {'temporal': 'invariant'}

    def test_the_claim_survives_a_json_round_trip(self):
        kernel, _ = self._product({'temporal': 'invariant'})
        assert json.loads(json.dumps(kernel)) == kernel

    def test_one_name_with_two_claims_is_refused(self):
        # One name is one declaration on the far side, and it states the
        # claim once.
        claimed = Tensor('star', (N, N), attrs={'temporal': 'invariant'})
        plain = Tensor('star', (N, N))
        out = Tensor('out', (N, N))
        with pytest.raises(ValueError, match=r'"star" is used with two different attributes'):
            export([out['ij'] <= claimed['ik'] * plain['kj']])


class TestConflictingOccurrences:
    """Two occurrences of one name that describe two different tensors.

    A real ambiguity, and the exporter cannot resolve it: it declares a name
    once. The message has to say which name and which field, because finding
    that out is otherwise most of the work.
    """

    @pytest.fixture
    def factory(self):
        from yateto.codegen.factory import ExportFactory
        factory = ExportFactory.__new__(ExportFactory)
        factory.tensors = {}
        return factory

    @staticmethod
    def description(datatype='f64', sizes=(4, 4)):
        return {'name': 'damageGrowing', 'datatype': datatype, 'flags': {'constant': False},
                'storage': {'shape': [4, 4], 'type': 'bbox', 'sizes': list(sizes)}}

    def test_the_same_description_twice_is_fine(self, factory):
        factory._handleTensor(self.description(), ['i', 'j'])
        factory._handleTensor(self.description(), ['i', 'j'])

    def test_the_message_names_the_tensor_and_the_field(self, factory):
        factory._handleTensor(self.description(datatype='f64'), ['i', 'j'])
        with pytest.raises(ValueError) as raised:
            factory._handleTensor(self.description(datatype='bool'), ['i', 'j'])
        message = str(raised.value)
        assert "'damageGrowing'" in message
        assert "datatype: 'bool' here, 'f64' before" in message
        assert 'storage' not in message

    def test_a_nested_field_is_named_by_its_path(self, factory):
        factory._handleTensor(self.description(sizes=(4, 4)), ['i', 'j'])
        with pytest.raises(ValueError, match=r'storage\.sizes: \[4, 2\] here, \[4, 4\] before'):
            factory._handleTensor(self.description(sizes=(4, 2)), ['i', 'j'])


class TestAlignmentIsTheStorages:
    """`alignment` is stated for the tensor, so it is the storage's promise.

    Asked of the occurrence, a slice along the leading axis of a width that is
    not a multiple of the vector length promised nothing while the whole
    tensor promised its alignment -- two descriptions of one name, and the
    exporter refused the kernel. The shift of a slice arrives with its
    reference; what it means for the alignment is the far side's to derive.
    """

    @pytest.fixture
    def aligned(self):
        from yateto.memory import MemoryLayout
        arch = useArchitectureIdentifiedBy('dhsw', 'dsm_86', 'cuda')
        previous = MemoryLayout.DEFAULT_ALIGNMENT_ARCH
        MemoryLayout.setAlignmentArch(arch)
        yield arch
        MemoryLayout.DEFAULT_ALIGNMENT_ARCH = previous

    def test_a_slice_and_the_whole_describe_one_tensor(self, aligned):
        X = Tensor('X', (N, N), alignStride=True)
        out = Tensor('out', (N, N))
        part = Tensor('part', (N - 1, N))
        collector = export([[out['ij'] <= X['ij'],
                             part['ij'] <= X['ij'].subslice('i', 1, N)]])
        described = [t for t in collector.tensors if t['name'] == 'X']
        assert len(described) == 1
        assert described[0]['alignment'] == aligned.alignment


class TestExportedAlignment:
    """What a tensor promises about the address of a column, in bytes.

    Read from the layout, so that a tensor laid out for one target keeps its
    promise while a kernel is generated for another.
    """

    def _tensorsOf(self, tensor):
        exporter = export([tensor['out']['ij'] <= tensor['A']['ik'] * tensor['B']['kj']])
        return {t['name']: t for t in exporter.tensors}

    def test_an_aligned_tensor_reports_its_own_architecture(self):
        from yateto.arch import getArchitectureIdentifiedBy
        from yateto.memory import DenseMemoryLayout

        wide = getArchitectureIdentifiedBy('dskx')
        out = Tensor('out', (N, N))
        out.setMemoryLayout(DenseMemoryLayout, alignStride=True, alignmentArch=wide)

        described = self._tensorsOf({
            'A': Tensor('A', (N, N)), 'B': Tensor('B', (N, N)), 'out': out})

        assert described['out']['alignment'] == wide.alignment

    def test_an_unaligned_tensor_promises_nothing(self):
        described = self._tensorsOf({
            'A': Tensor('A', (N, N)), 'B': Tensor('B', (N, N)),
            'out': Tensor('out', (N, N))})

        assert described['out']['alignment'] == 0

    def test_the_promise_does_not_follow_the_run(self):
        """Two tensors, two architectures, one generator run."""
        from yateto.arch import getArchitectureIdentifiedBy
        from yateto.memory import DenseMemoryLayout

        narrow = getArchitectureIdentifiedBy('dhsw')
        wide = getArchitectureIdentifiedBy('dskx')
        a = Tensor('A', (N, N))
        a.setMemoryLayout(DenseMemoryLayout, alignStride=True, alignmentArch=narrow)
        out = Tensor('out', (N, N))
        out.setMemoryLayout(DenseMemoryLayout, alignStride=True, alignmentArch=wide)

        described = self._tensorsOf({'A': a, 'B': Tensor('B', (N, N)), 'out': out})

        assert described['A']['alignment'] == narrow.alignment
        assert described['out']['alignment'] == wide.alignment
        assert narrow.alignment != wide.alignment


class Offerer(Collector):
    """An exporter that asks for its constants in an order of its own."""

    offerings = {}

    def layout_offerings(self):
        return dict(self.offerings)


def exportOffering(statements, offerings, target='gpu'):
    arch = useArchitectureIdentifiedBy('dhsw', 'dsm_86', 'cuda')
    collector = {}

    def make(a, attrs=None):
        it = Offerer(a, attrs)
        it.offerings = offerings
        collector['it'] = it
        return it

    generator = Generator(arch)
    for i, statement in enumerate(statements):
        generator.add(f'k{i}', statement, target=target)
    out = tempfile.mkdtemp()
    generator.generate(out, gemm_cfg=GeneratorCollection([]),
                       routine_exporters={target: make})
    return out


class TestLayoutOfferings:
    """An exporter may ask for a constant in an arrangement of its own."""

    @staticmethod
    def _tensors():
        import numpy as np

        values = np.zeros((N, N))
        for i in range(N):
            values[i, (i + 1) % N] = float(i + 1)
        return {'A': Tensor('A', (N, N), values), 'B': Tensor('B', (N, N)),
                'out': Tensor('out', (N, N))}

    def _generate(self, offerings):
        t = self._tensors()
        out = exportOffering([t['out']['ij'] <= t['A']['ik'] * t['B']['kj']], offerings)
        return (open(os.path.join(out, 'pool.h')).read(),
                open(os.path.join(out, 'pool.cpp')).read(),
                open(os.path.join(out, 'kernel.h')).read())

    def test_without_an_offering_nothing_changes(self):
        pool_h, pool_cpp, kernel_h = self._generate({})

        assert pool_cpp.count('= {') >= 1
        assert 'A = pool.A_' in kernel_h

    def test_an_offered_order_reaches_the_image(self):
        _, plain, _ = self._generate({})
        _, offered, _ = self._generate({'A': {'order': [1, 0]}})

        assert plain != offered

    def test_the_kernel_binds_the_arrangement_it_asked_for(self):
        _, _, plain = self._generate({})
        _, _, offered = self._generate({'A': {'order': [1, 0]}})

        assert 'A = pool.A_' in offered
        assert plain != offered

    def test_an_offering_names_the_member_it_is_about(self):
        """One member rearranged; the others stay as they were."""
        import numpy as np

        values = [np.zeros((N, N)) for _ in range(2)]
        for k, v in enumerate(values):
            for i in range(N):
                v[i, (i + k + 1) % N] = float(i + 1)
        F = {k: Tensor('F({})'.format(k), (N, N), v) for k, v in enumerate(values)}
        B = Tensor('B', (N, N))
        out = Tensor('out', (N, N))
        plain = exportOffering([out['ij'] <= F[0]['ik'] * B['kj'],
                                out['ij'] <= F[1]['ik'] * B['kj']], {})
        offered = exportOffering([out['ij'] <= F[0]['ik'] * B['kj'],
                                  out['ij'] <= F[1]['ik'] * B['kj']],
                                 {'F(0)': {'order': [1, 0]}})

        plain_h = open(os.path.join(plain, 'pool.h')).read()
        offered_h = open(os.path.join(offered, 'pool.h')).read()
        # One member for the family in both, and a different one once asked
        assert len(re.findall(r'Container<double const\*> F_\w+', plain_h)) == 1
        assert len(re.findall(r'Container<double const\*> F_\w+', offered_h)) == 1
        assert plain_h != offered_h

    def test_an_offering_for_a_member_of_it_that_is_not_read_is_refused(self):
        import numpy as np

        values = np.zeros((N, N))
        for i in range(N):
            values[i, (i + 1) % N] = float(i + 1)
        F = Tensor('F(0)', (N, N), values)
        B = Tensor('B', (N, N))
        out = Tensor('out', (N, N))
        with pytest.raises(ValueError, match=r'F\(3\)'):
            exportOffering([out['ij'] <= F['ik'] * B['kj']],
                           {'F(3)': {'order': [1, 0]}})

    def test_an_unknown_field_is_refused_by_name(self):
        with pytest.raises(ValueError, match='storage_parts'):
            self._generate({'A': {'storage_parts': 2}})

    def test_an_offering_for_something_unread_is_refused(self):
        with pytest.raises(ValueError, match='nosuch'):
            self._generate({'nosuch': {'order': [1, 0]}})

    def test_an_offering_for_a_writable_operand_is_refused(self):
        with pytest.raises(ValueError, match='out'):
            self._generate({'out': {'order': [1, 0]}})

    def test_a_format_for_a_buffer_the_caller_fills_is_refused(self):
        # Until a caller can say it takes one -- a kind of its own, granted
        # only then -- a buffer the caller fills keeps its own format, whatever
        # the exporter asks.
        with pytest.raises(ValueError, match=r'\bB\b.*not a constant'):
            self._generate({'B': {'blocks': 4}})

    def test_a_kind_this_yateto_does_not_know_is_refused_rather_than_skipped(self):
        # An attribute only permits and may be skipped; an offering asks, and
        # granting part of it grants something nobody asked for.
        with pytest.raises(ValueError, match='scale'):
            self._generate({'A': {'order': [1, 0], 'scale': [1, 2, 4, 8]}})


class TestPreparedConstants:
    """An exporter may hand back numbers of its own, not just an order.

    Where one element is split across several scalars -- an emulated
    precision, a matrix instruction's fragments -- the split is the
    generator's arithmetic. It computes the numbers; the pool stores them.
    """

    @staticmethod
    def _tensors():
        import numpy as np

        values = np.zeros((N, N))
        for i in range(N):
            values[i, (i + 1) % N] = float(i + 1)
        return {'A': Tensor('A', (N, N), values), 'B': Tensor('B', (N, N)),
                'out': Tensor('out', (N, N))}

    def _generate(self, offerings):
        t = self._tensors()
        out = exportOffering([t['out']['ij'] <= t['A']['ik'] * t['B']['kj']], offerings)
        return (open(os.path.join(out, 'pool.h')).read(),
                open(os.path.join(out, 'pool.cpp')).read())

    def test_the_numbers_are_stored_as_they_came(self):
        prepared = [float(i) for i in range(2 * N * N)]

        _, pool_cpp = self._generate({'A': {'data': prepared, 'parts': 2,
                                            'planar': True}})

        assert '31' in pool_cpp
        assert pool_cpp.count('{') >= 1

    def test_the_entry_is_as_long_as_the_image(self):
        prepared = [float(i) for i in range(2 * N * N)]

        pool_h, _ = self._generate({'A': {'data': prepared, 'parts': 2}})

        assert '[{}]'.format(2 * N * N) in pool_h

    def test_the_element_type_is_still_the_tensor_s(self):
        prepared = [float(i) for i in range(2 * N * N)]

        pool_h, _ = self._generate({'A': {'data': prepared, 'parts': 2}})

        assert 'double const A_' in pool_h

    def test_a_shape_without_numbers_is_refused(self):
        with pytest.raises(ValueError, match='without the'):
            self._generate({'A': {'parts': 2}})

    def test_numbers_and_an_order_together_are_refused(self):
        with pytest.raises(ValueError, match='both'):
            self._generate({'A': {'data': [1.0, 2.0], 'order': [1, 0]}})

    def test_members_prepared_to_different_lengths_are_refused(self):
        with pytest.raises(ValueError, match='one length'):
            self._generate({'A': {'data': {0: [1.0, 2.0], 1: [1.0]}}})

    def test_numbers_that_do_not_divide_into_parts_are_refused(self):
        with pytest.raises(ValueError, match='do not divide'):
            self._generate({'A': {'data': [1.0, 2.0, 3.0], 'parts': 2}})


class Counter(Collector):
    """An exporter that says what kind of arithmetic it issued."""

    report = {}

    def flop_report(self):
        return dict(self.report)


def exportCounting(statements, report, target='gpu'):
    arch = useArchitectureIdentifiedBy('dhsw', 'dsm_86', 'cuda')

    def make(a, attrs=None):
        it = Counter(a, attrs)
        it.report = report
        return it

    generator = Generator(arch)
    for i, statement in enumerate(statements):
        generator.add(f'k{i}', statement, target=target)
    out = tempfile.mkdtemp()
    generator.generate(out, gemm_cfg=GeneratorCollection([]),
                       routine_exporters={target: make})
    return open(os.path.join(out, 'kernel.h')).read()


class TestReportedFlops:
    """What a generator issued, in the currency it issued it in."""

    @staticmethod
    def _tensors():
        return {'A': Tensor('A', (N, N)), 'B': Tensor('B', (N, N)),
                'out': Tensor('out', (N, N))}

    def _kernelH(self, report):
        t = self._tensors()
        return exportCounting([t['out']['ij'] <= t['A']['ik'] * t['B']['kj']], report)

    def test_without_a_report_the_count_stays_zero(self):
        kernel_h = self._kernelH({})

        assert 'HardwareFlops' in kernel_h
        assert 'HardwareFlops:' not in kernel_h

    def test_a_reported_count_reaches_the_total(self):
        kernel_h = self._kernelH({'mma:tf32': 300})

        assert 'HardwareFlops' in kernel_h
        assert '300' in kernel_h

    def test_the_kinds_are_stated_beside_the_total(self):
        kernel_h = self._kernelH({'mma:tf32': 300, 'fma:f32': 12})

        assert '300 mma:tf32' in kernel_h
        assert '12 fma:f32' in kernel_h

    def test_a_total_of_one_kind_needs_no_explaining(self):
        kernel_h = self._kernelH({'plain': 44})

        assert '44' in kernel_h
        assert 'HardwareFlops:' not in kernel_h


class TestFlopCount:
    """The count itself: it adds like a number and keeps its kinds."""

    def test_it_adds_to_a_plain_number(self):
        from yateto.codegen.flops import FlopCount

        assert int(0 + FlopCount(12) + 30) == 42

    def test_kinds_stay_apart_while_the_total_adds_up(self):
        from yateto.codegen.flops import FlopCount

        counted = FlopCount({'a': 2}) + FlopCount({'b': 3}) + FlopCount({'a': 1})

        assert counted.kinds() == {'a': 3, 'b': 3}
        assert int(counted) == 6

    def test_it_spells_itself_as_its_total(self):
        from yateto.codegen.flops import FlopCount

        assert '{}'.format(FlopCount({'a': 2, 'b': 3})) == '5'

    def test_nothing_counted_is_falsy(self):
        from yateto.codegen.flops import FlopCount

        assert not FlopCount()
        assert FlopCount() == 0


class ReadOfferer(Collector):
    """Asks for an order for every constant it was described that `wants`.

    Like a real exporter, it speaks only about what the kernel in hand reads,
    so the variants of one family each speak for their own members.
    """

    wants = staticmethod(lambda name, described: False)

    def layout_offerings(self):
        described = [t['name'] for t in self.tensors]
        return {t['name']: {'order': [1, 0]} for t in self.tensors
                if t['flags']['constant'] and self.wants(t['name'], described)}


class ProbingOfferer(ReadOfferer):
    """A ReadOfferer whose kernels report the address of each constant they read.

    The kernel it writes is one call per constant, to a function the program
    that runs it defines: which member a variant reads is then something that
    program can check, rather than something read off the generated text.
    """

    PROBE = 'yatetoProbe'
    #: Declared for the program that runs the kernel; any object pointer
    #: converts to it, whatever the member's type.
    DECLARATION = 'void yatetoProbe(char const* name, void const* address);\n'

    def generate(self, cpp, cache):
        # A name with a leading underscore is the generator's own -- a scalar
        # it introduced -- and no member of the kernel.
        for t in self.tensors:
            if not t['name'].startswith('_') and t['name'] != 'out':
                cpp('{}("{}", {});'.format(self.PROBE, t['name'], t['name']))


def exportFamily(build, wants, exporter=ReadOfferer, out=None):
    arch = useArchitectureIdentifiedBy('dhsw', 'dsm_86', 'cuda')

    def make(a, attrs=None):
        it = exporter(a, attrs)
        it.wants = wants
        return it

    generator = Generator(arch)
    build(generator)
    out = tempfile.mkdtemp() if out is None else str(out)
    generator.generate(out, gemm_cfg=GeneratorCollection([]),
                       routine_exporters={'gpu': make})
    return out


def runProbed(tmp_path, out, body):
    """Compiles the generated kernels with `body` as main and runs them.

    Every kernel written by a ProbingOfferer reports the address it reads each
    operand at into `seen`, by the name the operand was described under.
    """
    include = pathlib.Path(__file__).resolve().parents[2] / 'include'
    (tmp_path / 'probe.h').write_text(ProbingOfferer.DECLARATION)
    (tmp_path / 'main.cpp').write_text(
        '#include "kernel.h"\n'
        '#include "init.h"\n'
        '#include <algorithm>\n'
        '#include <map>\n'
        '#include <numeric>\n'
        '#include <string>\n'
        'static std::map<std::string, void const*> seen;\n'
        'void ' + ProbingOfferer.PROBE + '(char const* name, void const* address) {\n'
        '  seen[name] = address;\n'
        '}\n'
        'int main() {\n' + body + '  return 0;\n}\n')
    sources = [str(tmp_path / 'main.cpp')] + [str(pathlib.Path(out) / name) for name in
                                              ('kernel.cpp', 'pool.cpp', 'init.cpp', 'tensor.cpp')]
    # Warnings as errors, and with asserts both ways: the aliases a variant
    # reads its own arrangement through are meant to shadow the member and may
    # be named in nothing but the asserts.
    for flags in (['-DNDEBUG'], []):
        built = subprocess.run(['c++', '-std=c++17', *flags, '-Wall', '-Wextra', '-Wshadow',
                                '-Werror', '-Wno-unused-parameter', f'-isystem{include}',
                                f'-I{out}', '-include', str(tmp_path / 'probe.h'), *sources,
                                '-o', str(tmp_path / 'probed')],
                               capture_output=True, text=True)
        assert built.returncode == 0, built.stderr
        ran = subprocess.run([str(tmp_path / 'probed')], capture_output=True, text=True)
        assert ran.returncode == 0, (ran.returncode, ran.stderr)


class TestOfferingsAcrossVariants:
    """The variants of one family share its members. Those that agree share
    one arrangement of a constant, each speaking for the members it reads; a
    variant that disagrees gets an arrangement and a member of its own."""

    @staticmethod
    def constants(name, count):
        import numpy as np

        tensors = []
        for k in range(count):
            values = np.zeros((N, N))
            for i in range(N):
                values[i, (i + k + 1) % N] = float(i + 1)
            tensors.append(Tensor('{}({})'.format(name, k), (N, N), values))
        return tensors

    def test_variants_rearranging_different_members_share_one_arrangement(self):
        F = self.constants('F', 2)
        B = Tensor('B', (N, N))
        out = Tensor('out', (N, N))
        build = lambda g: g.addFamily('fam', simpleParameterSpace(2),
                                      lambda i: out['ij'] <= F[i]['ik'] * B['kj'], target='gpu')
        plain = exportFamily(build, lambda name, described: False)
        offered = exportFamily(build, lambda name, described: name.startswith('F('))

        plain_h = open(os.path.join(plain, 'pool.h')).read()
        offered_h = open(os.path.join(offered, 'pool.h')).read()
        # one member for the family, bound by the family, and a different
        # arrangement than without the offerings -- not one per variant
        assert len(re.findall(r'Container<double const\*> F_\w+', offered_h)) == 1
        assert offered_h != plain_h
        member = re.search(r'Container<double const\*> (F_\w+)', offered_h).group(1)
        assert 'F = pool.{};'.format(member) in open(os.path.join(offered, 'kernel.h')).read()

    def disagreeing(self):
        """A family whose variants read F(0) laid out differently.

        Only the variant that reads G(0) asks for F(0) rearranged; the other
        reads it as it lays itself out.
        """
        F = self.constants('F', 1)
        G = self.constants('G', 2)
        out = Tensor('out', (N, N))
        build = lambda g: g.addFamily('fam', simpleParameterSpace(2),
                                      lambda i: out['ij'] <= F[0]['ik'] * G[i]['kj'], target='gpu')
        wants = lambda name, described: name == 'F(0)' and 'G(0)' in described
        return build, wants

    def test_variants_reading_one_member_differently_get_a_member_each(self):
        build, wants = self.disagreeing()
        out = exportFamily(build, wants)
        pool_h = open(os.path.join(out, 'pool.h')).read()
        init_h = open(os.path.join(out, 'init.h')).read()
        kernel_h = open(os.path.join(out, 'kernel.h')).read()
        kernel_cpp = open(os.path.join(out, 'kernel.cpp')).read()

        # the pool holds F twice, once per arrangement read
        pooled = re.findall(r'Container<double const\*> (F_[0-9a-f]{8})\{\};', pool_h)
        assert len(pooled) == 2
        # F keeps the family's own arrangement, which variant 1 reads and which
        # init::F::PoolMember names; the one variant 0 asked for is bound to a
        # member of its own, named after its entry in the pool
        bound = dict(re.findall(r'\b(F\w*) = pool\.(F_[0-9a-f]{8});', kernel_h))
        assert set(bound.values()) == set(pooled)
        own = re.search(r'struct F : tensor::F \{.*?PoolMember = &Pool::(F_[0-9a-f]{8});', init_h, re.S).group(1)
        assert bound['F'] == own
        other = next(member for member in bound if member != 'F')
        assert other == bound[other]
        assert re.search(r'Container<double const\*> {};'.format(other), kernel_h)
        # both say who reads them
        assert '//! F as variant 1 reads it; the others read the members further down.' in kernel_h
        assert '//! F as variant 0 reads it; bound by bindGlobals only.' in kernel_h
        # and variant 0 reads its member under the name its code uses
        execute0 = kernel_cpp.split('fam::execute0()')[1].split('fam::execute1()')[0]
        execute1 = kernel_cpp.split('fam::execute1()')[1]
        assert '[[maybe_unused]] auto const& F = this->{};'.format(other) in execute0
        assert 'this->' not in execute1

    def test_variants_that_agree_still_share_one_member(self):
        build, _ = self.disagreeing()
        out = exportFamily(build, lambda name, described: name == 'F(0)')
        kernel_h = open(os.path.join(out, 'kernel.h')).read()
        assert re.findall(r'\b(F\w*) = pool\.F_[0-9a-f]{8};', kernel_h) == ['F']
        assert 'auto const&' not in open(os.path.join(out, 'kernel.cpp')).read()

    @pytest.mark.skipif(shutil.which('c++') is None, reason='needs a C++ compiler')
    def test_each_variant_reads_the_arrangement_it_was_generated_against(self, tmp_path):
        build, wants = self.disagreeing()
        (tmp_path / 'gen').mkdir()
        out = exportFamily(build, wants, exporter=ProbingOfferer, out=tmp_path / 'gen')
        runProbed(tmp_path, out,
                  '  auto pool = yateto::Pool::host();\n'
                  '  double* out[1] = {nullptr};\n'
                  '  yateto::kernel::fam krnl;\n'
                  '  krnl.bindGlobals(pool);\n'
                  '  krnl.out = out;\n'
                  '  krnl.numElements = 1;\n'
                  '  double const* read[2] = {nullptr, nullptr};\n'
                  '  for (unsigned i = 0; i < 2; ++i) {\n'
                  '    krnl.streamPtr = &krnl;\n'
                  '    krnl.execute(i);\n'
                  '    read[i] = static_cast<double const*>(seen.at("F(0)"));\n'
                  '  }\n'
                  '  auto const* own = (pool.*yateto::init::F::PoolMember)(0);\n'
                  '  auto const size = yateto::tensor::F::size(0);\n'
                  '  // variant 1 reads F(0) as it lays itself out ...\n'
                  '  if (read[1] != own) return 1;\n'
                  '  if (!std::equal(own, own + size, yateto::init::F::Values0)) return 2;\n'
                  '  // ... and variant 0 the same numbers in the order it asked for\n'
                  '  if (read[0] == nullptr || read[0] == own) return 3;\n'
                  '  if (std::equal(read[0], read[0] + size, own)) return 4;\n'
                  '  if (std::accumulate(read[0], read[0] + size, 0.0)\n'
                  '      != std::accumulate(own, own + size, 0.0)) return 5;\n'
                  '  // F, filled by hand, reaches the variant that reads F as it lays\n'
                  '  // itself out, and not the one that reads its own arrangement\n'
                  '  double const byHand[16] = {};\n'
                  '  krnl.F(0) = byHand;\n'
                  '  for (unsigned i = 0; i < 2; ++i) {\n'
                  '    krnl.streamPtr = &krnl;\n'
                  '    krnl.execute(i);\n'
                  '    read[i] = static_cast<double const*>(seen.at("F(0)"));\n'
                  '  }\n'
                  '  if (read[1] != byHand) return 6;\n'
                  '  if (read[0] == byHand || read[0] == own) return 7;\n')

    @pytest.mark.skipif(shutil.which('c++') is None, reason='needs a C++ compiler')
    def test_a_member_without_values_reaches_a_variant_of_its_own_arrangement(self, tmp_path):
        # F(0) has no values, so the pool holds nothing for it: the caller
        # fills it in, in F, and the variant that reads F(1) in an
        # arrangement of its own still has to see what the caller put there.
        F = [Tensor('F(0)', (N, N))] + self.constants('F', 2)[1:]
        G = self.constants('G', 2)
        B = Tensor('B', (N, N))
        out = Tensor('out', (N, N))
        build = lambda g: g.addFamily(
            'fam', simpleParameterSpace(2),
            lambda i: out['ij'] <= F[1]['ik'] * G[i]['kj'] + F[0]['ik'] * B['kj'], target='gpu')
        wants = lambda name, described: name == 'F(1)' and 'G(0)' in described
        (tmp_path / 'gen').mkdir()
        out = exportFamily(build, wants, exporter=ProbingOfferer, out=tmp_path / 'gen')
        execute0 = open(os.path.join(out, 'kernel.cpp')).read().split('fam::execute0()')[1]
        assert re.search(r'\[\[maybe_unused\]\] auto F = this->F;\n\s*F\(1\) = this->F_[0-9a-f]{8}\(1\);',
                         execute0)
        runProbed(tmp_path, out,
                  '  auto pool = yateto::Pool::host();\n'
                  '  double* out[1] = {nullptr};\n'
                  '  double const* b[1] = {nullptr};\n'
                  '  double const byHand[16] = {};\n'
                  '  yateto::kernel::fam krnl;\n'
                  '  krnl.bindGlobals(pool);\n'
                  '  krnl.F(0) = byHand;\n'
                  '  krnl.B = b;\n'
                  '  krnl.out = out;\n'
                  '  krnl.numElements = 1;\n'
                  '  auto const* own = (pool.*yateto::init::F::PoolMember)(1);\n'
                  '  for (unsigned i = 0; i < 2; ++i) {\n'
                  '    krnl.streamPtr = &krnl;\n'
                  '    krnl.execute(i);\n'
                  '    if (seen.at("F(0)") != byHand) return 1 + i;\n'
                  '    if ((seen.at("F(1)") == own) != (i == 1)) return 3 + i;\n'
                  '    if (seen.at("F(1)") == nullptr) return 5 + i;\n'
                  '  }\n')

    def test_an_arrangement_a_variant_asked_for_is_not_dropped_for_a_writer(self):
        # Variant 1 writes F(0), so the kernel does not bind F; variant 0
        # asked for F(0) rearranged, which nothing but the pool could hand it.
        F = self.constants('F', 1)
        G = self.constants('G', 1)
        B = Tensor('B', (N, N))
        out = Tensor('out', (N, N))
        build = lambda g: g.addFamily(
            'fam', simpleParameterSpace(2),
            lambda i: out['ij'] <= F[0]['ik'] * G[0]['kj'] if i == 0 else F[0]['ij'] <= B['ij'],
            target='gpu')
        with pytest.raises(ValueError, match=r'Variant 0 of fam reads F in an arrangement'):
            exportFamily(build, lambda name, described: name == 'F(0)' and 'G(0)' in described)

    def test_variants_preparing_different_numbers_get_a_member_each(self):
        F = self.constants('F', 1)
        G = self.constants('G', 2)
        out = Tensor('out', (N, N))
        build = lambda g: g.addFamily('fam', simpleParameterSpace(2),
                                      lambda i: out['ij'] <= F[0]['ik'] * G[i]['kj'], target='gpu')

        class Preparing(ReadOfferer):
            # one preparation of F(0) per variant, alike in shape only
            def layout_offerings(self):
                described = [t['name'] for t in self.tensors]
                first = 1.0 if 'G(0)' in described else 2.0
                return {'F(0)': {'data': [first] * (2 * N * N), 'parts': 2}}

        out = exportFamily(build, lambda name, described: True, exporter=Preparing)
        pool_h = open(os.path.join(out, 'pool.h')).read()
        assert len(re.findall(r'Container<double const\*> F_[0-9a-f]{8}\{\};', pool_h)) == 2

    def test_an_offering_names_a_namespaced_tensor_as_it_was_described(self):
        import numpy as np

        values = np.zeros((N, N))
        for i in range(N):
            values[i, (i + 1) % N] = float(i + 1)
        A = Tensor('A', (N, N), values, namespace='ns')
        B = Tensor('B', (N, N))
        out = Tensor('out', (N, N))
        plain = exportFamily(lambda g: g.add('k', out['ij'] <= A['ik'] * B['kj'], target='gpu'),
                             lambda name, described: False)
        offered = exportFamily(lambda g: g.add('k', out['ij'] <= A['ik'] * B['kj'], target='gpu'),
                               lambda name, described: name == 'A')
        assert open(os.path.join(plain, 'pool.h')).read() \
            != open(os.path.join(offered, 'pool.h')).read()


class TestStorageCoversItsBox:
    """The shape a tensor states covers the box its storage spans.

    An aligned layout widens its box to whole vectors, at its start as well as
    at its end. An intermediate whose entries begin inside a column -- here the
    product of `I` and `A` in the rows the later columns of `F` pick -- starts
    its box below them, and the box can end past the last row of the tensor.
    An exporter checks the box against the shape, so the shape has to reach to
    the end of the box, not just be as long as it. The cost estimator of fused
    GEMMs, which TensorForge asks for, is the one that forms that product
    first.
    """

    ROWS, COLS, PICKED = 20, 9, 10

    @pytest.fixture(autouse=True)
    def aligned(self):
        from yateto.memory import MemoryLayout
        arch = useArchitectureIdentifiedBy('dhsw', 'dsm_86', 'cuda')
        previous = MemoryLayout.DEFAULT_ALIGNMENT_ARCH
        MemoryLayout.setAlignmentArch(arch)
        yield arch
        MemoryLayout.DEFAULT_ALIGNMENT_ARCH = previous

    def _described(self, arch):
        from yateto.ast.cost import FusedGemmsBoundingBoxCostEstimator

        rng = np.random.default_rng(0)
        picks = np.zeros((self.PICKED, self.ROWS))
        picks[:, self.ROWS - self.PICKED:] = rng.uniform(1.0, 2.0, (self.PICKED, self.PICKED))
        lift = rng.uniform(1.0, 2.0, (self.ROWS, self.PICKED))
        I = Tensor('I', (self.ROWS, self.COLS), alignStride=True)
        A = Tensor('A', (self.COLS, self.COLS))
        F = Tensor('F', picks.shape, picks, alignStride=True)
        L = Tensor('L', lift.shape, lift, alignStride=True)
        Q = Tensor('Q', (self.ROWS, self.COLS), alignStride=True)

        collector = {}

        def make(a, attrs=None):
            collector['it'] = Collector(a, attrs)
            return collector['it']

        generator = Generator(arch)
        generator.add('k', Q['kp'] <= Q['kp'] + L['kl'] * F['lm'] * I['mq'] * A['qp'],
                      target='gpu')
        with tempfile.TemporaryDirectory() as out:
            generator.generate(out, gemm_cfg=GeneratorCollection([]),
                               routine_exporters={'gpu': make},
                               cost_estimator=FusedGemmsBoundingBoxCostEstimator)
        return [t for t in collector['it'].tensors if t['storage']['type'] == 'bbox']

    def test_a_box_starting_inside_an_intermediate_is_within_its_shape(self, aligned):
        boxes = self._described(aligned)
        shifted = [t for t in boxes
                   if t['flags']['temporary'] and t['storage']['start'][0] > 0]
        assert shifted, 'no intermediate of the kernel has a box that starts inside it'
        for t in boxes:
            storage = t['storage']
            ends = [start + size for start, size in zip(storage['start'], storage['sizes'])]
            assert all(end <= extent for end, extent in zip(ends, storage['shape'])), t['name']


class TestAssignmentsClearWhatTheyLeave:
    """An assignment to an argument clears the rest of it, as the host does.

    An operation runs over the box of its result's pattern, and an exporter
    writes that box alone. The host clears the rest of the result before it
    computes (`zeroFill`), so the description does the same: an assignment of
    zero per box of the rest, before the operation and under its guard. A
    product whose factor is zero in some rows is the plainest such assignment.
    """

    @staticmethod
    def zeros(collector):
        """The operations that assign zero."""
        values = {t['name']: t['values'] for t in collector.tensors}
        found = []
        for op in collector.operations:
            if op['type'] != 'multilinear' or len(op['args']) != 1 or op['target'] != [[]]:
                continue
            data = values[op['args'][0]['name']]
            if data is not None and data['data'] == [[[], 0.0]]:
                found.append(op)
        return found

    @staticmethod
    def entries(box):
        lower, upper = box
        return {(i, j) for i in range(lower[0], upper[0]) for j in range(lower[1], upper[1])}

    @staticmethod
    def partial(name, rows=None, cols=None, shape=(N, N)):
        """A factor that is zero but for `rows` and `cols`."""
        spp = np.zeros(shape, dtype=bool)
        spp[rows if rows is not None else slice(None), cols if cols is not None else slice(None)] = True
        return Tensor(name, shape, spp=spp)

    def test_a_partial_assignment_clears_the_rest_first(self, tensors):
        t = tensors
        P = self.partial('P', rows=slice(0, 2))
        collector = export([t['out']['ij'] <= P['ik'] * t['B']['kj']])
        zeros = self.zeros(collector)
        assert len(zeros) == 1
        zero = zeros[0]
        assert zero['result']['name'] == 'out'
        assert zero['result']['bbox'] == [[2, 0], [N, N]]
        assert zero['linear']['add'] is False
        # first the zeros, then what the assignment computes
        last = collector.operations[-1]
        assert last is not zero and last['result']['name'] == 'out'
        assert last['result']['bbox'] == [[0, 0], [2, N]]

    def test_the_zeros_and_the_assignment_cover_the_tensor_once(self, tensors):
        t = tensors
        P = self.partial('P', rows=slice(1, 3))
        Q = self.partial('Q', cols=slice(1, 3))
        collector = export([t['out']['ij'] <= P['ik'] * Q['kj']])
        zeros = self.zeros(collector)
        assert len(zeros) == 4
        boxes = [op['result']['bbox'] for op in zeros]
        boxes.append(collector.operations[-1]['result']['bbox'])
        covered = [entry for box in boxes for entry in self.entries(box)]
        assert len(covered) == len(set(covered)), 'two operations write the same entry'
        assert set(covered) == {(i, j) for i in range(N) for j in range(N)}

    def test_a_whole_assignment_clears_nothing(self, tensors):
        t = tensors
        collector = export([t['out']['ij'] <= t['A']['ik'] * t['B']['kj']])
        assert self.zeros(collector) == []

    def test_an_accumulation_clears_nothing(self, tensors):
        t = tensors
        P = self.partial('P', rows=slice(0, 2))
        collector = export([t['out']['ij'] <= t['out']['ij'] + P['ik'] * t['B']['kj']])
        assert self.zeros(collector) == []

    def test_the_zeros_are_under_the_guard_of_the_assignment(self, tensors):
        t = tensors
        P = self.partial('P', rows=slice(0, 2))
        collector = export([yf.assignIf(t['flag'][''], t['out']['ij'], P['ik'] * t['B']['kj'])])
        zeros = self.zeros(collector)
        assert zeros
        guard = collector.operations[-1]['condition']
        assert guard
        assert all(op['condition'] == guard for op in zeros)

    def test_the_storage_past_the_shape_is_left(self, tensors):
        from yateto.memory import MemoryLayout
        arch = useArchitectureIdentifiedBy('dhsw', 'dsm_86', 'cuda')
        previous = MemoryLayout.DEFAULT_ALIGNMENT_ARCH
        MemoryLayout.setAlignmentArch(arch)
        try:
            rows = 3
            out = Tensor('out', (rows, N), alignStride=True)
            P = self.partial('P', rows=slice(0, 1), shape=(rows, N))
            collector = export([out['ij'] <= P['ik'] * tensors['B']['kj']])
        finally:
            MemoryLayout.DEFAULT_ALIGNMENT_ARCH = previous
        storage = next(t['storage'] for t in collector.tensors if t['name'] == 'out')
        assert storage['sizes'][0] > rows, 'the layout pads no rows, so there is nothing to leave'
        assert [op['result']['bbox'] for op in self.zeros(collector)] == [[[1, 0], [rows, N]]]

    def test_only_the_box_of_the_declared_pattern_is_cleared(self, tensors):
        """What an aligned layout adds to the box of the pattern a tensor
        declares is no entry anyone reads: the box of an operand that reads the
        tensor lies within that pattern."""
        from yateto.memory import MemoryLayout
        arch = useArchitectureIdentifiedBy('dhsw', 'dsm_86', 'cuda')
        previous = MemoryLayout.DEFAULT_ALIGNMENT_ARCH
        MemoryLayout.setAlignmentArch(arch)
        try:
            declared = np.zeros((N, N), dtype=bool)
            declared[0:3, :] = True
            out = Tensor('out', (N, N), spp=declared, alignStride=True)
            P = self.partial('P', rows=slice(0, 2))
            collector = export([out['ij'] <= P['ik'] * tensors['B']['kj']])
            fits = export([out['ij'] <= self.partial('R', rows=slice(0, 3))['ik'] * tensors['B']['kj']])
        finally:
            MemoryLayout.DEFAULT_ALIGNMENT_ARCH = previous
        storage = next(t['storage'] for t in collector.tensors if t['name'] == 'out')
        assert storage['start'][0] + storage['sizes'][0] > 3, 'the layout aligns no row past the pattern'
        assert [op['result']['bbox'] for op in self.zeros(collector)] == [[[2, 0], [3, N]]]
        # an assignment that writes the whole pattern leaves nothing a reader reaches
        assert self.zeros(fits) == []

    def test_the_zeros_of_a_view_stay_in_its_window(self, tensors):
        """A value put into the first entry of two columns of a tensor: the
        rest of those columns is cleared, and nothing outside them."""
        first = np.zeros(N)
        first[0] = 1.0
        unit = Tensor('unit', (N,), first)
        value = Tensor('value', (2,))
        collector = export([tensors['out']['ij'].subslice('j', 1, 3) <= unit['i'] * value['j']])
        zeros = self.zeros(collector)
        assert zeros
        cleared = set()
        for op in zeros:
            shift = op['result']['offset'] or [0, 0]
            cleared |= {(i + shift[0], j + shift[1]) for i, j in self.entries(op['result']['bbox'])}
        assert cleared == {(i, j) for i in range(1, N) for j in range(1, 3)}

    def test_a_window_of_a_temporary_is_cleared_where_it_was_written(self, tensors):
        """The first assignment fills the temporary, the second puts a value
        into two rows of two of its columns: whoever reads the temporary as a
        whole finds zeros in the other rows of these."""
        t = Tensor('t', (N, N), temporary=True)
        P = self.partial('P', rows=slice(0, 2), shape=(N, 2))
        collector = export([[
            t['ij'] <= tensors['A']['ik'] * tensors['B']['kj'],
            t['ij'].subslice('j', 1, 3) <= P['ik'] * Tensor('g', (2, 2))['kj'],
            tensors['out']['ij'] <= t['ik'] * tensors['A']['kj'],
        ]])
        zeros = self.zeros(collector)
        assert [op['result']['name'] for op in zeros] == ['t']
        assert zeros[0]['result']['bbox'] == [[2, 0], [N, 2]]
        assert zeros[0]['result']['offset'] == [0, 1]

    @pytest.mark.parametrize('before', [None, (0, 1), (3, 4)])
    def test_a_window_of_a_temporary_nobody_wrote_to_is_not(self, tensors, before):
        """A temporary holds zeros where nothing has written yet, so a window
        beside the ones written before has nothing to clear."""
        t = Tensor('t', (N, N), temporary=True)
        P = self.partial('P', rows=slice(0, 2), shape=(N, 2))
        statements = [
            t['ij'].subslice('j', 1, 3) <= P['ik'] * Tensor('g', (2, 2))['kj'],
            tensors['out']['ij'] <= t['ik'] * tensors['A']['kj'],
        ]
        if before is not None:
            h = Tensor('h', (N, 1))
            statements.insert(0, t['ij'].subslice('j', *before) <= tensors['A']['ik'] * h['kj'])
        assert self.zeros(export([statements])) == []

    def test_a_temporary_as_a_whole_starts_over(self, tensors):
        t = Tensor('t', (N, N), temporary=True)
        P = self.partial('P', rows=slice(0, 2))
        collector = export([[
            t['ij'] <= tensors['A']['ik'] * tensors['B']['kj'],
            tensors['out']['ij'] <= t['ik'] * tensors['A']['kj'],
            t['ij'] <= P['ik'] * tensors['B']['kj'],
            tensors['out']['ij'] <= tensors['out']['ij'] + t['ik'] * tensors['A']['kj'],
        ]])
        assert self.zeros(collector) == []

    def test_the_rest_of_a_box_is_a_set_of_boxes_without_overlap(self):
        from yateto.codegen.factory import ExportFactory
        outer = [(0, 5), (0, 4)]
        for inner in ([(1, 3), (1, 3)], [(0, 5), (2, 4)], [(5, 7), (0, 4)], [(0, 5), (0, 4)]):
            boxes = ExportFactory._boxDifference(outer, inner)
            covered = [(i, j) for (rows, cols) in boxes for i in range(*rows) for j in range(*cols)]
            assert len(covered) == len(set(covered))
            rest = {(i, j) for i in range(5) for j in range(4)
                    if not (inner[0][0] <= i < inner[0][1] and inner[1][0] <= j < inner[1][1])}
            assert set(covered) == rest

    def test_a_sparse_storage_with_entries_outside_the_box_is_refused(self, tensors):
        from yateto.memory import CSCMemoryLayout
        stored = np.zeros((N, N), dtype=bool)
        stored[:, 0:2] = True
        out = Tensor('out', (N, N), spp=stored, memoryLayoutClass=CSCMemoryLayout)
        P = self.partial('P', rows=slice(0, 2), cols=slice(0, 2))
        Q = self.partial('Q', rows=slice(0, 2), cols=slice(0, 2))
        with pytest.raises(NotImplementedError, match='sparse storage'):
            export([out['ij'] <= P['ik'] * Q['kj']])


class TestAssignmentsToWindows:
    """What an assignment to a window defines is the box of its result.

    An assignment defines the whole of what it assigns to, with zeros where the
    value has no entries. For a tensor, an exporter knows how far that is. A
    window it knows by the box of the result alone, so the box has to name the
    window, also where the passes over the control flow have put the value
    there in place of a temporary that reached less.
    """

    @pytest.mark.parametrize('value', [
        lambda P: Scalar('s') * P['ij'],
        lambda P: -P['ij'],
        lambda P: P['ij'] + P['ij'],
    ], ids=['scaled', 'negated', 'sum'])
    def test_the_box_names_the_window(self, tensors, value):
        t = tensors
        P = Tensor('P', (N, 1), spp={(1, 0): True})
        collector = export([t['out']['ij'].subslice('j', 2, 3) <= value(P)])
        first = collector.operations[0]
        assert first['linear']['add'] is False
        assert first['result']['name'] == 'out' and first['result']['sliced']
        assert first['result']['bbox'] == [[0, 0], [N, 1]]
        assert first['args'][0]['bbox'] == [[1, 0], [2, 1]]


class TestExportedRegion:
    """A statement the exporter takes away still stands in the kernel's region.

    That is what lets the kernel be asked what it touches: the exporter writes
    the statement into its own output, but which tensors the statement names,
    and under which guard it runs, are questions about this kernel.
    """

    @staticmethod
    def _factory():
        factory = ExportFactory.__new__(ExportFactory)
        factory.operations = []
        factory._target = 'gpu'
        return factory

    def test_a_statement_stands_in_the_region(self):
        statement = ir.TensorOp(None, [])
        region = self._factory()._emit({'condition': []}, Guard.always(), statement)
        assert list(region) == [statement]

    def test_a_guarded_statement_stands_under_its_guard(self):
        statement = ir.TensorOp(None, [])
        guard = Guard.literal('flag')
        region = self._factory()._emit({'condition': [{}]}, guard, statement)
        guarded, = region
        assert isinstance(guarded, ir.If)
        assert guarded.condition == guard
        assert list(guarded.region) == [statement]

    def test_one_that_can_never_run_stands_nowhere(self):
        statement = ir.TensorOp(None, [])
        region = self._factory()._emit({'condition': None}, Guard.never(), statement)
        assert len(region) == 0

    def test_what_the_exporter_takes_away_leaves_nothing_behind(self):
        region = ir.Region([ir.TensorOp(None, [], generator=ExportedStatement)])
        lower(region, None)
        assert len(region) == 0

    def test_a_guard_around_nothing_is_not_written(self, tensors):
        """The statement is gone by the time the region is emitted, so what is
        left is a test with nothing behind it, and nothing to test for."""
        source = emitted([yf.assignIf(tensors['flag'][''], tensors['out']['ij'],
                                      yf.sqrt(tensors['A']['ij']))])
        assert 'if (' not in source
