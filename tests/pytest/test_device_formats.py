"""Device formats (storage offering, stage S1): the plan pass, the decision, and what reaches the exporter.

A tensor whose caller takes a device format (attribute `format: 'device'`) is offered formats by the exporters of
the device kernels touching it, before any kernel is written; one is decided over all of them, the device kernels'
descriptions state it (interface 9: `addresses` of an `spp` storage), the host's kernels keep the memory layout, and
tensor.h tells the caller where the device copy holds each entry.
"""

import os
import tempfile

import numpy as np
import pytest

from yateto import Generator, GeneratorCollection, Tensor
from yateto.arch import useArchitectureIdentifiedBy
from yateto.codegen.factory import ExportGenerator
from yateto.memory import CSCMemoryLayout

NQ = 4
NB = 6
#: the stars' shared pattern: column p holds rows PATTERN[p]
PATTERN = {0: [0, 2], 1: [1], 2: [0, 1, 3], 3: [2, 3]}


def merged(group):
    """Entry (q, p) of star(group) in the order (p, d, q): the members of a column side by side."""
    entries, addresses = [], []
    run = 0
    for p in range(NQ):
        rows = PATTERN[p]
        for i, q in enumerate(rows):
            entries.append([q, p])
            addresses.append(run + group * len(rows) + i)
        run += 3 * len(rows)
    return entries, addresses, run


class Planner(ExportGenerator):
    """Offers the merged order for the stars of the kernels writing a tensor named in OFFER_IN, states what it read."""

    OFFER_IN = ('Q',)
    plans = []
    described = []

    def __init__(self, arch, attrs=None):
        super().__init__(arch, attrs)
        self.description = None
        self.planned = False

    def add_kernel(self, description):
        self.description = description

    def plan(self):
        self.planned = True
        Planner.plans.append(self.description)

    def generate(self, cpp, cache):
        Planner.described.append(self.description)

    def layout_offerings(self):
        if self.description is None:
            return {}
        kernel_offers = any(op.get('result', {}).get('name') in self.OFFER_IN
                            for op in self.description['operations'])
        out = {}
        for t in self.description['tensors']:
            name = t['name']
            if t.get('attrs', {}).get('format') != 'device' or not name.startswith('star('):
                continue
            if self.planned:
                if kernel_offers:
                    entries, addresses, run = merged(int(name[5]))
                    out[name] = {'members': {'entries': entries, 'addresses': addresses, 'run': run, 'cost': 0.9},
                                 'element': {'cost': 1.0}}
                else:
                    out[name] = {'element': {'cost': 1.0}}
            else:
                out[name] = {'members' if 'addresses' in t['storage'] else 'element': {}}
        return out


def stars(attrs=None):
    spp = np.zeros((NQ, NQ), dtype=bool)
    for p, rows in PATTERN.items():
        spp[rows, p] = True
    out = []
    for d in range(3):
        t = Tensor(f'star({d})', (NQ, NQ), spp=spp, memoryLayoutClass=CSCMemoryLayout,
                   attrs=attrs)
        out.append(t)
    return out


def run(kernels, offer_in=('Q',), outdir=None):
    """kernels: [(name, target, statement)]; returns (plans, descriptions by kernel order, tensor.h text)."""
    arch = useArchitectureIdentifiedBy('dhsw', 'dsm_86', 'cuda')
    Planner.OFFER_IN = offer_in
    Planner.plans, Planner.described = [], []
    generator = Generator(arch)
    for name, target, statement in kernels:
        generator.add(name, statement, target=target)
    with tempfile.TemporaryDirectory() as out:
        generator.generate(out, gemm_cfg=GeneratorCollection([]), routine_exporters={'gpu': Planner})
        header = open(os.path.join(out, 'tensor.h')).read()
        run.unit_tests = open(os.path.join(out, 'test-kernel.cpp')).read() \
            if os.path.exists(os.path.join(out, 'test-kernel.cpp')) else ''
    return Planner.plans, Planner.described, header


def volume(name, st, dest='Q'):
    I = Tensor('I', (NB, NQ))
    Q = Tensor(dest, (NB, NQ))
    return Q['kp'] <= Q['kp'] + I['kq'] * st[0]['qp'] + I['kq'] * st[1]['qp'] + I['kq'] * st[2]['qp']


def storage_of(description, name):
    return next(t['storage'] for t in description['tensors'] if t['name'] == name)


class TestDeviceFormats:
    def test_without_the_attribute_nothing_is_planned(self):
        st = stars()
        plans, described, header = run([('vol', 'gpu', volume('vol', st))])
        assert plans == []
        assert all('addresses' not in storage_of(described[0], f'star({d})') for d in range(3))
        assert described[0]['version'] == ExportGenerator.INTERFACE_VERSION == 9
        assert 'DeviceIndex' not in header

    def test_a_members_offer_is_decided_and_described(self):
        st = stars({'format': 'device'})
        plans, described, header = run([('vol', 'gpu', volume('vol', st))])
        assert len(plans) == 1
        for d in range(3):
            storage = storage_of(described[0], f'star({d})')
            entries, addresses, run_ = merged(d)
            order = sorted(range(len(addresses)), key=lambda i: addresses[i])
            assert storage['entries'] == [entries[i] for i in order]
            assert storage['addresses'] == sorted(addresses)
            assert st[d].deviceRun() == run_ == 3 * sum(len(r) for r in PATTERN.values())
        assert 'DeviceIndex' in header and f'DeviceRun = {merged(0)[2]}' in header

    def test_the_device_index_maps_the_memory_layout_to_the_format(self):
        st = stars({'format': 'device'})
        run([('vol', 'gpu', volume('vol', st))])
        for d in range(3):
            ml, dl = st[d].memoryLayout(), st[d].deviceLayout()
            entries, addresses, _ = merged(d)
            for e, a in zip(entries, addresses):
                assert dl.address(tuple(e)) == a
            # the host keeps CSC
            assert isinstance(ml, CSCMemoryLayout)

    def test_a_kernel_without_the_offer_keeps_the_memory_layout(self):
        st = stars({'format': 'device'})
        plans, described, _ = run([('vol', 'gpu', volume('vol', st)), ('other', 'gpu', volume('other', st, 'Q2'))],
                                  offer_in=('Q',))
        assert len(plans) == 2
        assert all(st[d].deviceLayout() is None for d in range(3))
        assert all('addresses' not in storage_of(desc, 'star(0)') for desc in described)

    def test_the_host_kernels_do_not_vote_and_keep_the_memory_layout(self):
        st = stars({'format': 'device'})
        plans, described, _ = run([('vol', 'gpu', volume('vol', st)), ('host', 'cpu', volume('host', st))])
        assert len(plans) == 1   # the CPU kernel is not planned
        assert st[0].deviceLayout() is not None

    def test_an_offer_dropping_entries_is_refused(self):
        st = stars({'format': 'device'})
        original = merged

        def short(group):
            entries, addresses, run_ = original(group)
            return entries[1:], addresses[1:], run_
        globals()['merged'] = short
        try:
            with pytest.raises(ValueError, match='drops entries'):
                run([('vol', 'gpu', volume('vol', st))])
        finally:
            globals()['merged'] = original

    def test_the_unit_test_copies_the_device_image(self):
        st = stars({'format': 'device'})
        run([('vol', 'gpu', volume('vol', st))])
        text = run.unit_tests
        assert '_fmt_' in text and 'DeviceIndex' in text and 'DeviceSize' in text

    def test_element_decided_still_states_the_identity(self):
        st = stars({'format': 'device'})
        _, _, header = run([('vol', 'gpu', volume('vol', st))], offer_in=())
        assert all(st[d].deviceLayout() is None for d in range(3))
        assert 'DeviceIndex' in header and 'DeviceRun = 0' in header
