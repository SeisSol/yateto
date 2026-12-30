"""
Kernels compiled and held against NumPy, most of them thrown together at random.

The unit tests yateto generates for a kernel (see test_random_kernels) are loops
over its formula as yateto has understood it: where it takes a number for a
truth value, they do so as well. Here, NumPy computes each expression while it
is put together, from the numbers the kernel gets later on, and knows nothing
of what yateto makes of it.
"""
from __future__ import annotations

import functools
import inspect
import pathlib
import random
import re
import shutil
import subprocess

import numpy as np
import pytest

import yateto.functions as yf
from yateto import Datatype, Generator, Scalar, Tensor, useArchitectureIdentifiedBy
from yateto.gemm_configuration import GeneratorCollection
from yateto.memory import CSCMemoryLayout

N = 5
#: the numbers that get written into the expressions
NUMBERS = [0.0, 1.0, -1.0, 0.5, 2.5, -0.5, 0.25, 3.0, 0, 1, 2, -3]


class Unsuitable(Exception):
    """An expression whose value rounding decides, or that grows without bound."""


class Term:
    """An expression as yateto has it, as NumPy computes it, and as one would write it down."""

    def __init__(self, node, values, indices, text, exact=False):
        self.node, self.indices, self.text = node, indices, text
        #: a number stays one, as NumPy lets the arrays next to it say what it is then
        self.values = np.asarray(values) if indices else values
        #: whether no rounding can have changed the values
        self.exact = exact
        if not self.truth and (not np.isfinite(self.values).all() or np.abs(self.values).max() > 100):
            raise Unsuitable

    def along(self, indices):
        """The values with one axis for each of the indices, of length one where they do not depend on it."""
        if not self.indices:
            return self.values
        axes = [self.indices.index(index) for index in indices if index in self.indices]
        shape = [self.values.shape[self.indices.index(index)] if index in self.indices else 1 for index in indices]
        return self.values.transpose(axes).reshape(shape)

    @property
    def kind(self):
        """Of the values: b for truth values, i for integers, f for others."""
        return np.asarray(self.values).dtype.kind

    @property
    def truth(self):
        return self.kind == 'b'


def number(value):
    return Term(value, value, '', repr(value), exact=True)


def together(*terms):
    """All indices of the terms."""
    return ''.join(sorted(set(''.join(term.indices for term in terms))))


def product(*terms, over):
    """The sum of the products over an index."""
    left = together(*terms).replace(over, '')
    tensors, factors = [term for term in terms if term.indices], [term.values for term in terms if not term.indices]
    values = np.einsum(','.join(term.indices for term in tensors) + '->' + left, *(term.values for term in tensors))
    values = functools.reduce(lambda x, y: y * x, factors, values)
    return Term(functools.reduce(lambda x, y: x * y, [term.node for term in terms]), values, left,
                ' * '.join(f'({term.text})' for term in terms))


def cast(term, datatype):
    return Term(yf.cast(term.node, datatype), term.values.astype(datatype.nptype()), term.indices,
                f'yf.cast({term.text}, {datatype})', term.exact)


def clear(term, bound):
    """The term, if no rounding takes its values across the bound or, next to it, far away."""
    if not term.exact and np.any(np.abs(term.values - bound) < 1e-2):
        raise Unsuitable
    return term


UNARY = {'abs': np.abs, 'sin': np.sin, 'cos': np.cos, 'tanh': np.tanh, 'atan': np.arctan}
COMPARISONS = {'less': np.less, 'less_equal': np.less_equal, 'greater': np.greater,
               'greater_equal': np.greater_equal, 'equal': np.equal, 'not_equal': np.not_equal}
FOLDS = {'sum': np.sum, 'max': np.max, 'min': np.min, 'prod': np.prod}


class Tensors:
    """What the kernels compute with, for an architecture, and the values it has at first."""

    def __init__(self, arch, seed):
        numbers = np.random.default_rng(seed)
        block = np.zeros((N, N), dtype=bool)
        block[1:4, 2:5] = True
        scattered = np.array([[(3 * i + 2 * j) % 5 < 2 for j in range(N)] for i in range(N)])
        single, integer, truth = ({'datatype': datatype} for datatype in (Datatype.F32, Datatype.I32, Datatype.BOOL))
        passing = {'temporary': True}
        self.arch = arch
        self.scalars = {name: Scalar(name) for name in 'rs'}
        self.inputs = {tensor.name(): tensor for tensor in [
            Tensor('A', (N, N)), Tensor('B', (N, N)), Tensor('P', (N, N), spp=block),
            Tensor('Q', (N, N), spp=scattered, memoryLayoutClass=CSCMemoryLayout), Tensor('K', (N, N, N)),
            Tensor('a', (N,)), Tensor('b', (N,)), Tensor('F', (N, N), **single), Tensor('n', (N,), **integer),
            Tensor('w', (), **truth)]}
        self.outputs = {tensor.name(): tensor for tensor in [
            Tensor('C', (N, N)), Tensor('D', (N, N)), Tensor('G', (N, N), **single), Tensor('c', (N,)),
            Tensor('d', (N,))]}
        self.temporaries = {tensor.name(): tensor for tensor in [
            Tensor('S', (N, N), **passing), Tensor('T', (N, N), **passing), Tensor('X', (N, N), **passing, **single),
            Tensor('W', (N, N), **passing, **truth), Tensor('t', (N,), **passing)]}
        self.values = {}
        for name, tensor in {**self.inputs, **self.outputs}.items():
            # numbers that a float holds as well
            values = np.round(numbers.uniform(-2, 2, tensor.shape()) * 1024) / 1024
            if name == 'n':
                values = np.arange(N) - 2
            if name in 'PQ':
                values = np.where(block if name == 'P' else scattered, values, 0)
            self.values[name] = np.asarray(values > 0 if name == 'w' else values, dtype=self.type(tensor).nptype())
        self.values.update(r=arch.datatype.nptype()(0.75), s=arch.datatype.nptype()(-1.5))

    def type(self, tensor):
        return tensor.getDatatype(self.arch)


class Kernel:
    """Statements that take up what those before them have left."""

    def __init__(self, rng, tensors):
        self.rng, self.tensors = rng, tensors
        self.values = dict(tensors.values)
        #: the tensors that hold a value
        self.known = {**tensors.inputs, **tensors.outputs}
        self.fresh = dict(tensors.temporaries)
        self.statements, self.text = [], []
        #: the part of an index that the statement is about
        self.window = {}
        for _ in range(rng.randint(1, 5)):
            self.attempt(self.statement)

    def call(self, name, ofNumpy, *terms, exact=False):
        """A function of yateto and the one of NumPy, for each entry of the terms."""
        indices = together(*terms)
        values = ofNumpy(*(term.along(indices) for term in terms))
        if values.dtype.kind == 'f':
            # a float next to an integer stays one, as in C++; numbers are what the architecture has
            floats = {term.values.dtype for term in terms if term.indices and term.kind == 'f'}
            values = values.astype(max(floats, default=self.tensors.arch.datatype.nptype()))
        return Term(getattr(yf, name)(*(term.node for term in terms)), values, indices,
                    f'yf.{name}({", ".join(term.text for term in terms)})', exact and all(term.exact for term in terms))

    def attempt(self, build, *arguments):
        """What `build` gives, the first time that it is suitable."""
        while True:
            try:
                return build(*arguments)
            except Unsuitable:
                pass

    def read(self, name, indices, exact=True):
        tensor = self.known[name]
        node, values, text = tensor[indices], self.values[name], f"{name}['{indices}']"
        for index, (start, stop) in self.window.items():
            if index in indices:
                shift = self.rng.randint(0, N - (stop - start))
                start, stop = shift, shift + stop - start
                node = node.subslice(index, start, stop)
                values = values.take(range(start, stop), axis=indices.index(index))
                text += f".subslice('{index}', {start}, {stop})"
        return Term(node, values, indices, text, exact)

    def ofRank(self, rank, factor=False):
        """The names of the tensors of the rank that hold numbers; as a factor, of the usual datatype."""
        def fits(tensor):
            datatype = self.tensors.type(tensor)
            return len(tensor.shape()) == rank and not datatype.isBool() and (
                not factor or datatype == self.tensors.arch.datatype)
        return [name for name, tensor in self.known.items() if fits(tensor)]

    def leaf(self, indices, factor=False):
        rng = self.rng
        if len(indices) > 1 and rng.random() < 0.2:
            indices = rng.choice(indices)
        elif len(indices) > 2:
            indices = ''.join(rng.sample(indices, rng.choice([2, 2, 3])))
        name = rng.choice(self.ofRank(len(indices), factor))
        # a temporary may have been rounded
        exact = name in self.tensors.values and np.array_equal(self.values[name], self.tensors.values[name])
        return self.read(name, ''.join(rng.sample(indices, len(indices))), exact)

    def term(self, indices, depth, free='klmopq'):
        """An expression of the indices; `free` are the letters nothing around it uses."""
        if depth <= 0 or self.rng.random() < 0.1:
            return self.leaf(indices)
        kinds = [self.unary, self.unary, self.binary, self.binary, self.binary, self.choice, self.choice,
                 self.scaled, self.root, self.power, self.cast]
        if len(free) > 1:
            kinds += [self.product, self.product, self.fold]
        return self.attempt(lambda: self.rng.choice(kinds)(indices, depth, free))

    def operand(self, indices, depth, free):
        """A term, or a number."""
        if self.rng.random() < 0.25:
            return number(self.rng.choice(NUMBERS))
        return self.term(indices, depth - 1, free)

    def product(self, indices, depth, free):
        rng = self.rng
        over, free = free[0], free[1:]
        half = len(free) // 2
        def factor(own, letters):
            if depth > 1 and rng.random() < 0.2:
                term = self.term(own, depth - 1, letters)
                # the factors have to be of one datatype
                return cast(term, self.tensors.arch.datatype)
            return self.leaf(own, factor=True)
        if len(indices) == 1:
            factors = [factor(indices + over, free[:half]), factor(over, free[half:])]
        else:
            factors = [factor(indices[0] + over, free[:half]), factor(over + indices[1], free[half:])]
            if rng.random() < 0.15:
                factors = [self.read('K', ''.join(rng.sample(indices + over, 3))), factor(over, free)]
        if rng.random() < 0.3:
            factors.insert(0, self.scale())
        if sum(over in term.indices for term in factors) < 2:
            # which yateto refuses
            raise Unsuitable
        return product(*factors, over=over)

    def scale(self):
        if self.rng.random() < 0.5:
            return number(self.rng.choice(NUMBERS))
        name = self.rng.choice('rs')
        return Term(self.tensors.scalars[name], self.values[name], '', name, exact=True)

    def scaled(self, indices, depth, free):
        term, factor = self.term(indices, depth - 1, free), self.scale()
        if term.truth:
            raise Unsuitable
        return Term(factor.node * term.node, self.factor(factor, term) * term.values, term.indices,
                    f'{factor.text} * ({term.text})')

    @staticmethod
    def factor(number, term):
        """The number as what it is next to the term: integers that it scales stay integers."""
        if term.kind != 'i' or isinstance(number.values, np.floating):
            return number.values
        if number.values != int(number.values):
            # which yateto refuses
            raise Unsuitable
        return int(number.values)

    def unary(self, indices, depth, free):
        name = self.rng.choice(sorted(UNARY))
        term = self.term(indices, depth - 1, free)
        # (a function of an integer is one as well)
        if term.kind != 'f' and name != 'abs' or term.truth:
            raise Unsuitable
        return self.call(name, UNARY[name], term, exact=name == 'abs')

    def root(self, indices, depth, free):
        name, ofNumpy = self.rng.choice([('sqrt', np.sqrt), ('cbrt', np.cbrt), ('log1p', np.log1p), ('exp', np.exp)])
        term = clear(self.term(indices, depth - 1, free), 0)
        if term.kind != 'f':
            raise Unsuitable
        if name == 'exp':
            term = self.call('minimum', np.minimum, term, number(1.5))
        elif name != 'cbrt':
            term = self.call('abs', np.abs, term)
        return self.call(name, ofNumpy, term)

    def power(self, indices, depth, free):
        term = clear(self.term(indices, depth - 1, free), 0)
        if term.kind != 'f':
            raise Unsuitable
        return self.call('pow', np.power, self.call('abs', np.abs, term), number(self.rng.choice([2.0, 0.5, 1.5, 3.0])))

    def binary(self, indices, depth, free):
        x, y = self.operand(indices, depth, free), self.operand(indices, depth, free)
        if not x.indices + y.indices or x.truth or y.truth:
            raise Unsuitable
        name, ofNumpy = self.rng.choice([('add', np.add), ('mul', np.multiply), ('maximum', np.maximum),
                                         ('minimum', np.minimum), ('div', np.divide)])
        if name == 'div':
            y = self.call('add', np.add, self.call('abs', np.abs, y), number(0.5)) if y.indices else y
            # NumPy does not divide integers as C++ does
            if np.any(y.values == 0) or 'f' not in x.kind + y.kind:
                raise Unsuitable
        if name == 'mul' and not (x.indices and y.indices):
            x, y = (term if term.indices else Term(term.node, self.factor(term, other), '', term.text, exact=True)
                    for term, other in ((x, y), (y, x)))
        if name == 'add' and self.rng.random() < 0.5 and x.indices and y.indices:
            both = self.call(name, ofNumpy, x, y)
            return Term(x.node + y.node, both.values, both.indices, f'({x.text} + {y.text})')
        return self.call(name, ofNumpy, x, y, exact=name in ('maximum', 'minimum'))

    def cast(self, indices, depth, free):
        return cast(self.term(indices, depth - 1, free), self.rng.choice([Datatype.F32, Datatype.F64]))

    def condition(self, indices, depth, free):
        """Something that is true or false."""
        rng = self.rng
        kind = rng.random()
        if kind < 0.1 and 'W' in self.known and not self.window and len(indices) == 2:
            return self.read('W', indices)
        if kind < 0.25 and depth > 0:
            name, ofNumpy = rng.choice([('logical_and', np.logical_and), ('logical_or', np.logical_or)])
            return self.call(name, ofNumpy, *(self.condition(indices, depth - 1, free) for _ in range(2)), exact=True)
        if kind < 0.3:
            return self.call('logical_not', np.logical_not, self.condition(indices, depth, free), exact=True)
        if kind < 0.4 and depth > 0 and free:
            # of all entries along one more index
            name, ofNumpy = rng.choice([('any', np.any), ('all', np.all)])
            inner = self.attempt(self.condition, indices + free[0], 0, free[1:])
            if free[0] not in inner.indices or len(inner.indices) < 2:
                raise Unsuitable
            return self.folded(name, ofNumpy, inner, free[0])
        x, y = self.term(indices, depth, free), self.operand(indices, depth, free)
        if x.truth or y.truth:
            raise Unsuitable
        if not (x.exact and y.exact):
            both = together(x, y)
            if np.any(np.abs(x.along(both) - y.along(both)) < 1e-2):
                raise Unsuitable
        if rng.random() < 0.3:
            x, y = y, x
        name = rng.choice(sorted(COMPARISONS))
        return self.call(name, COMPARISONS[name], x, y, exact=True)

    def choice(self, indices, depth, free):
        condition = self.condition(indices, self.rng.choice([0, depth - 1]), free)
        yes, no = self.operand(indices, depth, free), self.operand(indices, depth, free)
        if yes.truth or no.truth:
            raise Unsuitable
        datatypes = {branch.values.dtype for branch in (yes, no) if branch.indices}
        if len(datatypes) > 1 or {yes.kind, no.kind} == {'f', 'i'}:
            # yateto wants to be told the datatype of the two
            yes, no = (cast(branch, Datatype.F64) if branch.indices else branch for branch in (yes, no))
        term = self.call('where', np.where, condition, yes, no)
        term.exact = yes.exact and no.exact
        return term

    def folded(self, name, ofNumpy, term, over):
        axis = tuple(term.indices.index(index) for index in over)
        left = ''.join(index for index in term.indices if index not in over)
        return Term(getattr(yf, name)(term.node, over), ofNumpy(term.values, axis=axis), left,
                    f"yf.{name}({term.text}, '{over}')", term.exact and name not in ('sum', 'prod'))

    def fold(self, indices, depth, free):
        rng = self.rng
        over, free = free[:1], free[1:]
        if len(indices) == 1 and rng.random() < 0.3:
            over, free = over + free[:1], free[1:]
        inner = self.term(indices + over, depth - 1, free)
        name = rng.choice(sorted(FOLDS))
        if inner.truth or not set(over) < set(inner.indices) or inner.text.startswith('Q['):
            # (yateto says that it has no folds of sparse tensors)
            raise Unsuitable
        return self.folded(name, FOLDS[name], inner, over)

    def statement(self):
        rng = self.rng
        name = rng.choice(sorted(self.tensors.outputs) + sorted(self.fresh))
        new = name in self.fresh
        target = self.fresh[name] if new else self.known[name]
        indices = 'ij'[:len(target.shape())]
        if not new and len(indices) == 2 and rng.random() < 0.25:
            self.window = {'j': rng.choice([(0, 2), (1, 4), (3, 5), (2, 3)])}
        try:
            datatype = self.tensors.type(target)
            value = (self.condition if datatype.isBool() else self.term)(indices, 2, 'klmopq')
            if value.truth != datatype.isBool():
                raise Unsuitable
            node, text = target[indices], f"{name}['{indices}']"
            place = tuple(slice(*self.window.get(index, (0, N))) for index in indices)
            for index, part in self.window.items():
                node, text = node.subslice(index, *part), f"{text}.subslice('{index}', {part[0]}, {part[1]})"
        finally:
            self.window = {}
        values = np.zeros(target.shape(), dtype=datatype.nptype()) if new else self.values[name].copy()
        result, right, written = value.along(indices), value.node, value.text
        if not new and rng.random() < 0.25:
            result, right, written = values[place] + result, node + right, f'{text} + {written}'
        condition = not new and rng.random() < 0.15
        if condition:
            if self.values['w']:
                values[place] = result
            statement, written = yf.assignIf(self.known['w'][''], node, right), f"yf.assignIf(w[''], {text}, {written})"
        else:
            values[place] = result
            statement, written = node <= right, f'{text} <= {written}'
        # the values the tensor has from now on
        Term(None, values, indices, '')
        self.values[name] = values
        if new:
            self.known[name] = self.fresh.pop(name)
        self.statements.append(statement)
        self.text.append(written)


def run(path, tensors, kernels):
    """Compiles the kernels, runs each of them once, and gives what it leaves in the outputs.

    The kernels are lists of statements, by their names.
    """
    generator = Generator(tensors.arch)
    for name, statements in kernels.items():
        generator.add(name, statements)
    generator.generate(str(path), gemm_cfg=GeneratorCollection([]))
    header = (path / 'kernel.h').read_text()

    given = {**tensors.inputs, **tensors.outputs}
    shape = lambda tensor: tensor.shape() + (1,) * (3 - len(tensor.shape()))
    entries = lambda tensor: 'ijk'[:len(tensor.shape())]
    code = [f'#include {header}' for header in ('"init.h"', '"kernel.h"', '<algorithm>', '<cstddef>', '<cstdio>')]
    code.append('''namespace {
template <typename F> void each(int I, int J, int K, F&& entry) {
  for (int k = 0; k < K; ++k)
    for (int j = 0; j < J; ++j)
      for (int i = 0; i < I; ++i) entry(i, j, k);
}''')
    used = {name for name in given if re.search(rf'struct {name} : tensor::{name} ', (path / 'init.h').read_text())}
    for name in sorted(used):
        tensor, at = given[name], ', '.join(entries(given[name]))
        numbers = ', '.join(repr(float(value)) for value in tensors.values[name].flatten(order='F'))
        extents = ', '.join(map(str, shape(tensor)))
        ctype = tensors.type(tensor).ctype()
        code.append(f'''struct {name}Data {{
  static constexpr std::size_t Size = yateto::tensor::{name}::Size;
  alignas(64) {ctype} data[Size + 8]{{}};
  {name}Data() {{
    std::fill_n(data + Size, 8, static_cast<{ctype}>(77));
    static double const values[] = {{{numbers}}};''')
        if at:
            code.append(f'''    auto view = yateto::init::{name}::view::create(data);
    each({extents}, [&](int i, int j, int k) {{
      if (view.isInRange({at})) view({at}) = static_cast<{ctype}>(values[i + {N} * (j + {N} * k)]);
    }});''')
        else:
            code.append(f'    data[0] = static_cast<{ctype}>(values[0]);')
        code.append('  }')
        if name in tensors.outputs:
            code.append(f'''  void print() {{
    if (std::count(data + Size, data + Size + 8, static_cast<{ctype}>(77)) != 8) {{
      std::printf("nan\\n");
      return;
    }}
    auto view = yateto::init::{name}::view::create(data);
    each({extents}, [&](int i, int j, int k) {{ std::printf(" %.17g", static_cast<double>(view({at}))); }});
    std::printf("\\n");
  }}''')
        code.append('};')
    code.append('}\nint main() {')
    written = {}
    for name in kernels:
        body = header[header.index(f'struct {name} {{'):]
        body = body[:body.index('void execute()')]
        members = set(re.findall(r'(\w+)(?:\{nullptr\}| = std::numeric_limits<\w+>::signaling_NaN\(\));', body))
        written[name] = sorted(members & set(tensors.outputs))
        code.append(f'  {{ yateto::kernel::{name} kernel;')
        for member in sorted(members):
            if member in tensors.scalars:
                code.append(f'    kernel.{member} = {float(tensors.values[member])!r};')
            else:
                code.append(f'    {member}Data {member}; kernel.{member} = {member}.data;')
        code.append('    kernel.execute();')
        code += [f'    {member}.print();' for member in written[name]]
        code.append('  }')
    code.append('}')
    (path / 'main.cpp').write_text('\n'.join(code))

    include = pathlib.Path(__file__).resolve().parents[2] / 'include'
    sources = [str(path / f'{name}.cpp') for name in ('main', 'init', 'tensor', 'kernel', 'pool', 'subroutine')]
    built = subprocess.run(['c++', '-std=c++17', '-O1', '-fopenmp-simd', f'-I{include}', f'-I{path}', *sources,
                            '-o', str(path / 'run')], capture_output=True, text=True)
    assert built.returncode == 0, built.stderr[-3000:]
    ran = subprocess.run([str(path / 'run')], capture_output=True, text=True)
    assert ran.returncode == 0, ran.stderr
    lines = iter(ran.stdout.splitlines())
    def values(member):
        # a tensor that the kernel has written past the end of has no values
        have, shape = np.array(next(lines).split(), dtype=float), tensors.outputs[member].shape()
        return np.full(shape, np.nan) if np.isnan(have).all() else have.reshape(shape, order='F')
    return {name: {member: values(member) for member in written[name]} for name in kernels}


pytestmark = pytest.mark.skipif(shutil.which('c++') is None, reason='needs a C++ compiler')
architectures = pytest.mark.parametrize('arch', ['dhsw', 'shsw', 'dskx'])


def compare(path, tensors, kernels, expected, text):
    """Holds what the kernels leave in the outputs against the values expected for some of them."""
    results = run(path, tensors, kernels)
    wrong = []
    for name in kernels:
        for output, values in expected[name].items():
            # an output that the kernel does not have keeps its values
            have = results[name].get(output, tensors.values[output])
            if not np.allclose(have, values, rtol=1e-3, atol=1e-3):
                wrong.append(f'{name}: {output} is off by {np.abs(have - values).max():.1e} after\n  {text[name]}')
    assert not wrong, '\n'.join(wrong)


@architectures
def test_random_kernels_give_what_numpy_gives(tmp_path, arch, seed=0, count=60):
    tensors = Tensors(useArchitectureIdentifiedBy(arch), seed)
    rng = random.Random(f'{arch} {seed}')
    kernels = {f'k{number}': Kernel(rng, tensors) for number in range(count)}
    compare(tmp_path, tensors, {name: kernel.statements for name, kernel in kernels.items()},
            {name: {output: kernel.values[output] for output in tensors.outputs} for name, kernel in kernels.items()},
            {name: '\n  '.join(kernel.text) for name, kernel in kernels.items()})


def replaced(tensor, place, values):
    """The values of a tensor, with others at some of its entries."""
    changed = tensor.copy()
    changed[place] = values
    return changed


#: What random kernels have found once, each as a statement for one of the outputs and as NumPy has it. The names are
#: those of the tensors and scalars, with their values for NumPy.
FOUND = {
    # a window next to an index that comes before it in the tensor
    'windowOfTheLastIndex': (lambda C, K, d: C['ij'].subslice('j', 2, 3) <= K['kij'].subslice('j', 4, 5) * d['k'],
                             lambda C, K, d: replaced(C, np.s_[:, 2:3], np.einsum('kij,k->ij', K[:, :, 4:5], d))),
    'windowOfTheMiddleIndex': (lambda C, K, d: C['ij'].subslice('i', 0, 4) <= K['kij'].subslice('i', 1, 5) * d['k'],
                               lambda C, K, d: replaced(C, np.s_[0:4], np.einsum('kij,k->ij', K[:, 1:5], d))),
    'windowOfASparseTensor': (lambda D, Q: D['ij'].subslice('j', 2, 3) <= Q['ji'].subslice('j', 1, 2),
                              lambda D, Q: replaced(D, np.s_[:, 2:3], Q.T[:, 1:2])),
    # a factor of zero, which leaves nothing to store of what it scales
    'zeroTimesAFunction': (lambda C, D, A: C['ij'] <= D['ij'] + 0.0 * yf.cos(A['ij']), lambda C, D, A: D),
    'zeroTimesAProduct': (
        lambda C, A, B, D: C['ij'] <= yf.where(yf.less(0.0 * A['ik'] * B['kj'], D['ij']), A['ij'], 1.0),
        lambda C, A, B, D: np.where(0 < D, A, 1)),
    'zeroDividedByAFunction': (
        lambda c, d: c['i'] <= c['i'] + yf.div(0.0, yf.add(yf.abs(yf.maximum(-1.0, d['i'])), 0.5)),
        lambda c, d: c),
    'nothingLeftOfAProduct': (
        lambda C, A, P: C['ij'].subslice('j', 3, 5) <= yf.cos(A['ki']) * P['kj'].subslice('j', 0, 2),
        lambda C, A, P: replaced(C, np.s_[:, 3:5], 0)),
    # a factor on top of another one
    'twoFactorsOfAProduct': (lambda c, Q, d: c['i'] <= yf.mul(3, 2 * Q['ki'] * d['k']), lambda c, Q, d: 6 * Q.T @ d),
    'twoFactorsOfAFunction': (lambda c, a, r: c['i'] <= yf.mul(r, 2.0 * yf.cos(a['i'])),
                              lambda c, a, r: 2 * r * np.cos(a)),
    # numbers of two datatypes
    'integerDividedByAFloat': (lambda c, n: c['i'] <= yf.div(n['i'], 3.0), lambda c, n: n / 3.0),
    'largerThanANumber': (lambda c, a: c['i'] <= yf.maximum(0, a['i']), lambda c, a: np.maximum(0, a)),
    'smallerOfTwoDatatypes': (lambda c, n, a: c['i'] <= yf.minimum(n['i'], a['i']), lambda c, n, a: np.minimum(n, a)),
    'productAsAFloat': (lambda G, K, c: G['ij'] <= K['kji'] * c['k'], lambda G, K, c: np.einsum('kji,k->ij', K, c)),
    'sparseProductAsAFloat': (lambda G, B, P: G['ij'] <= B['ik'] * P['jk'], lambda G, B, P: B @ P.T),
    # sums over an index that one of the factors lacks, and of operands that reach further than the other one
    'sumOfAScaledTensor': (lambda C, K, r: C['ij'] <= yf.sum(r * K['jki'], 'k'), lambda C, K, r: r * K.sum(axis=1).T),
    'sumOverAnIndexOfOneFactor': (lambda d, B, Q: d['i'] <= yf.sum(B['il'] * Q['lk'], 'k'),
                                  lambda d, B, Q: (B @ Q).sum(axis=1)),
    'sumOfAPointwiseProduct': (lambda D, P, K: D['ij'] <= D['ij'] + yf.sum(yf.mul(P['jk'], K['jik']), 'k'),
                               lambda D, P, K: D + np.einsum('jk,jik->ij', P, K)),
}


@architectures
def test_what_has_been_found_once(tmp_path, arch):
    tensors = Tensors(useArchitectureIdentifiedBy(arch), 0)
    named = {**tensors.inputs, **tensors.outputs, **tensors.temporaries, **tensors.scalars}
    # NumPy computes in double, whatever the architecture does
    values = {name: value.astype(float) if value.dtype.kind == 'f' else value for name, value in tensors.values.items()}
    of = lambda function, have: function(**{name: have[name] for name in inspect.signature(function).parameters})
    first = lambda function: next(iter(inspect.signature(function).parameters))
    compare(tmp_path, tensors, {name: of(statement, named) for name, (statement, _) in FOUND.items()},
            {name: {first(statement): of(expected, values)} for name, (statement, expected) in FOUND.items()},
            {name: '(see FOUND)' for name in FOUND})


@architectures
@pytest.mark.parametrize('datatype, positions', [(Datatype.I32, (0, 5, 31)), (Datatype.I64, (12, 40, 63))])
def test_a_statement_under_a_bit_runs_where_it_is_set(tmp_path, arch, datatype, positions):
    """One number says which statements of a kernel run, and other bits of it say nothing."""
    tensors = Tensors(useArchitectureIdentifiedBy(arch), 0)
    names, numbers = {**tensors.inputs, **tensors.outputs}, tensors.values
    kernels, expected = {}, {}
    for case in range(2 ** len(positions)):
        runs = [bool(case >> i & 1) for i in range(len(positions))]
        # (and one that no statement asks for)
        value = sum(2 ** position for position, does in zip(positions, runs) if does) + 2 ** 20
        number = Tensor(f'number{case}', (), datatype=datatype)
        tensors.inputs[number.name()] = number
        tensors.values[number.name()] = np.array(value - 2 ** 64 if value >= 2 ** 63 else value).astype(datatype.nptype())
        holds = [yf.bit(number[''], position) for position in positions]
        kernels[f'k{case}'] = [
            yf.assignIf(holds[0], names['C']['ij'], names['A']['ik'] * names['B']['kj']),
            yf.assignIf(holds[1], names['D']['ij'], names['D']['ij'] + names['C']['ij']),
            yf.assignIf(holds[2], names['c']['i'], names['a']['i'])]
        C = numbers['A'] @ numbers['B'] if runs[0] else numbers['C']
        expected[f'k{case}'] = {'C': C, 'D': numbers['D'] + C if runs[1] else numbers['D'],
                                'c': numbers['a'] if runs[2] else numbers['c']}
    compare(tmp_path, tensors, kernels, expected, {name: '(a case of the bits)' for name in kernels})
