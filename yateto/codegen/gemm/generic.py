import contextlib
import math

from ..common import hoisted

class Generic(object):
  #: a loop over the rows of a product of two dense operands computes at most
  #: this many columns, each of them the sum of at most this many products
  MAX_COLUMNS = 10
  MAX_PRODUCTS = 16

  def __init__(self, arch, descr):
    self._descr = descr

  @staticmethod
  def _scale(alpha):
    """The scale factor as a prefix, or nothing when it is one."""
    return '' if alpha == 1.0 else f'{alpha} * '

  def _denseAccess(self, name, offset, stride, i, j):
    return '{name}[{offset} + {stride[0]}*{i} + {stride[1]}*{j}]'.format(
			name = name,
			offset = offset,
			stride = stride,
      i = i,
      j = j
    )

  def _sparseAccess(self, name, offset, idx):
    return '{name}[{offset} + {idx}]'.format(
			name = name,
			offset = offset,
			idx = idx
    )

  def _accessFun(self, term, offset2, sparse, transpose, name=None):
    name = name or term.name
    if transpose:
      offset2 = offset2[::-1]
    offset = term.memoryLayout.subtensorOffset(offset2)
    if sparse:
      def access(idx):
        return self._sparseAccess(name, offset, idx)
      return access

    stride = term.memoryLayout.stride()
    if transpose:
      stride = stride[::-1]
    def access(i, j):
      return self._denseAccess(name, offset, stride, i, j)
    return access

  @staticmethod
  def _entries(term, rows, cols, trans):
    """(row, column, index) of the entries a sparse operand stores within
    rows x cols. Relative to the corner, and in the orientation the GEMM reads
    the operand in."""
    # the entries of a layout may go beyond both ends of a range
    for idx, entry in term.memoryLayout.entriesRel(*((cols, rows) if trans else (rows, cols))):
      i, j = entry[::-1] if trans else entry
      if 0 <= i < rows.size() and 0 <= j < cols.size():
        yield i, j, idx

  def _generateSparseSparse(self, cpp, alpha):
    d = self._descr
    m, n, k = d.mnk()

    # (assume C to be dense; though we actually _could_ assume otherwise)
    # (but that's not implemented right now anyways)

    Aaccess = self._accessFun(d.leftTerm, (m.start, k.start), d.isACsc, d.transA)
    Baccess = self._accessFun(d.rightTerm, (k.start, n.start), d.isBCsc, d.transB)
    Caccess = self._accessFun(d.result, (m.start, n.start), False, False)

    flops = 0
    if d.beta != 1.0:
      with cpp.For(f'int n = 0; n < {n.size()}; ++n'):
        flops += n.size() * self._sumsOfProducts(cpp, 'm', m.size(), [(Caccess('m', 'n'), [])], d.beta, alpha, self._neighbors(d.result))

    # one statement for each entry of the result that is not zero
    right = [[] for _ in range(k.size())]
    for i, j, idx in self._entries(d.rightTerm, k, n, d.transB):
      right[i].append((j, Baccess(idx)))
    sums = dict()
    for i, l, idx in self._entries(d.leftTerm, m, k, d.transA):
      for j, factor in right[l]:
        sums.setdefault((i, j), []).append(f'{Aaccess(idx)} * {factor}')
    for (i, j), products in sums.items():
      expression = ' + '.join(products)
      if alpha:
        expression = f'{alpha}({expression})'
      cpp(f'{Caccess(i, j)} += {expression};')
      flops += 2 * len(products) + (d.alpha != 1.0)
    return flops

  def _neighbors(self, term, transpose=False):
    """Whether consecutive rows of a dense operand, read as the product reads
    it, lie next to each other in memory."""
    return term.memoryLayout.stride()[1 if transpose else 0] == 1

  def _sumsOfProducts(self, cpp, index, size, sums, beta, alpha, simd):
    """Sums of products, for each value of an index: `sums` holds an entry of
    the result and the pairs of factors for each of them.

    There is one loop over the index, in which each sum is kept in a local and
    stored once. Added to the result product by product, it would be read from
    memory and written back each time, since the compiler cannot tell that no
    operand lies where the result does.
    """
    d = self._descr
    ctype = d.result.datatype.ctype()
    if beta == 1.0:
      sums = [(target, products) for target, products in sums if products]
    if not sums:
      return 0
    names = [f'_sum{n}' for n in range(len(sums))] if len(sums) > 1 else ['_sum']
    flops = 0
    if simd and size > 1:
      cpp('#pragma omp simd')
    with cpp.For(f'int {index} = 0; {index} < {size}; ++{index}'):
      for i in range(max(len(products) for _, products in sums)):
        for name, (_, products) in zip(names, sums):
          if i < len(products):
            left, right = products[i]
            cpp(f'{f"{ctype} {name} =" if i == 0 else f"{name} +="} {left} * {right};')
      for name, (target, products) in zip(names, sums):
        terms = [] if beta == 0.0 else [f'{self._scale(beta)}{target}']
        flops += beta not in (0.0, 1.0)
        if products:
          terms.append(f'{alpha}{name}')
          flops += 2 * len(products) - 1 + (d.alpha != 1.0) + (beta != 0.0)
        cpp(f'{target} = {" + ".join(terms) or d.result.datatype.literal(0)};')
    return size * flops

  def _generateDenseSparse(self, cpp, alpha):
    """A dense operand times a sparse one: a loop over the rows for each column
    of the result."""
    d = self._descr
    m, n, k = d.mnk()

    Aaccess = self._accessFun(d.leftTerm, (m.start, k.start), False, d.transA)
    Baccess = self._accessFun(d.rightTerm, (k.start, n.start), True, d.transB)
    Caccess = self._accessFun(d.result, (m.start, n.start), False, False)
    simd = self._neighbors(d.leftTerm, d.transA) and self._neighbors(d.result)

    columns = [[] for _ in range(n.size())]
    for i, j, idx in self._entries(d.rightTerm, k, n, d.transB):
      columns[j].append((Aaccess('m', i), Baccess(idx)))
    return sum(self._sumsOfProducts(cpp, 'm', m.size(), [(Caccess('m', column), products)], d.beta, alpha, simd)
               for column, products in enumerate(columns))

  def _generateSparseDense(self, cpp, alpha):
    """A sparse operand times a dense one: for each column of the result, its
    rows in blocks.

    Rows next to each other that read the same columns of the sparse operand,
    and find their entries next to each other as well, form a block, which is
    dense. A loop over its rows takes several at once.
    """
    d = self._descr
    m, n, k = d.mnk()

    Aaccess = self._accessFun(d.leftTerm, (m.start, k.start), True, d.transA)
    Baccess = self._accessFun(d.rightTerm, (k.start, n.start), False, d.transB)
    Caccess = self._accessFun(d.result, (m.start, n.start), False, False)

    rows = [[] for _ in range(m.size())]
    for i, j, idx in self._entries(d.leftTerm, m, k, d.transA):
      rows[i].append((j, idx))
    blocks = []
    for row, entries in enumerate(rows):
      if blocks and self._neighbors(d.result):
        first, size, given = blocks[-1]
        if entries == [(column, idx + size) for column, idx in given]:
          blocks[-1] = (first, size + 1, given)
          continue
      blocks.append((row, 1, entries))

    flops = 0
    with cpp.For(f'int n = 0; n < {n.size()}; ++n'):
      for first, size, entries in blocks:
        target = Caccess(f'({first} + m)' if size > 1 else first, 'n')
        products = [(Aaccess(f'{idx} + m' if size > 1 else idx), Baccess(column, 'n')) for column, idx in entries]
        flops += n.size() * self._sumsOfProducts(cpp, 'm', size, [(target, products)], d.beta, alpha, True)
    return flops

  @staticmethod
  def _blocks(size, limit):
    """`size` values in blocks of one size, at most `limit`, and what remains
    as another: the first value, the size and the number of the blocks."""
    if size == 0:
      return []
    length = math.ceil(size / math.ceil(size / limit))
    count, rest = divmod(size, length)
    return [(0, length, count)] + ([(size - rest, rest, 1)] if rest > 0 else [])

  @staticmethod
  @contextlib.contextmanager
  def _overBlocks(cpp, index, first, length, count):
    """A loop over blocks, unless there is only one, and the values of the
    index in a block."""
    if count == 1:
      yield range(first, first + length)
    else:
      with cpp.For(f'int {index} = 0; {index} < {count * length}; {index} += {length}'):
        yield [f'({index} + {i})' for i in range(length)]

  def _generateDenseDense(self, cpp, alpha):
    """Two dense operands: loops over the rows, for several columns of the
    result at a time.

    A sum on its own keeps the processor waiting for its last addition, while
    several can be added to side by side, and read the left operand once for
    all of them. Only a few columns of that operand are taken in one loop, so
    that the statements of a large product do not grow with its size.

    The addresses of the operands are members of the kernel object, which a
    store through one of them does not change. But a compiler looks at some of
    the statements of a loop only to find that out: with a hundred products in
    it, Clang reads the address of the result again for each row, and then
    takes one row at a time. So the loops use addresses in locals.
    """
    d = self._descr
    m, n, k = d.mnk()

    with cpp.AnonymousScope():
      for name, term, const in (('_left', d.leftTerm, ' const'), ('_right', d.rightTerm, ' const'),
                                ('_result', d.result, '')):
        cpp(f'{term.datatype.ctype()}{const}* const {name} = {term.name};')
      Aaccess = self._accessFun(d.leftTerm, (m.start, k.start), False, d.transA, '_left')
      Baccess = self._accessFun(d.rightTerm, (k.start, n.start), False, d.transB, '_right')
      Caccess = self._accessFun(d.result, (m.start, n.start), False, False, '_result')
      return self._denseLoops(cpp, m, n, k, Aaccess, Baccess, Caccess, alpha)

  def _denseLoops(self, cpp, m, n, k, Aaccess, Baccess, Caccess, alpha):
    d = self._descr
    simd = self._neighbors(d.leftTerm, d.transA) and self._neighbors(d.result)

    flops = 0
    beta = d.beta
    parts = self._blocks(k.size(), self.MAX_PRODUCTS)
    if sum(count for _, _, count in parts) != 1:
      # the sums come in parts, each of which adds to the result
      if beta != 1.0:
        with cpp.For(f'int n = 0; n < {n.size()}; ++n'):
          flops += n.size() * self._sumsOfProducts(cpp, 'm', m.size(), [(Caccess('m', 'n'), [])], beta, alpha, self._neighbors(d.result))
      beta = 1.0
    for columns in self._blocks(n.size(), self.MAX_COLUMNS):
      with self._overBlocks(cpp, 'n', *columns) as ns:
        for part in parts:
          with self._overBlocks(cpp, 'k', *part) as ks:
            sums = [(Caccess('m', j), [(Aaccess('m', i), Baccess(i, j)) for i in ks]) for j in ns]
            flops += columns[-1] * part[-1] * self._sumsOfProducts(cpp, 'm', m.size(), sums, beta, alpha, simd)
    return flops

  def _immediateEntries(self, term, rows, cols, trans):
    """(row, column, number) of an immediate operand within rows x cols.

    Relative to the corner, in the orientation the GEMM reads the operand in,
    and without its zeros: an entry that holds none is one no statement has
    to mention. The address is formed exactly as `_accessFun` would form it
    for a load, and the number is the one found there.
    """
    ml = term.memoryLayout
    numbers = term.immediate
    if ml.isSparse():
      for i, j, idx in self._entries(term, rows, cols, trans):
        yield i, j, numbers[idx]
      return
    corner = (cols.start, rows.start) if trans else (rows.start, cols.start)
    offset = ml.subtensorOffset(corner)
    stride = ml.stride()[::-1] if trans else ml.stride()
    for i in range(rows.size()):
      for j in range(cols.size()):
        address = offset + stride[0] * i + stride[1] * j
        if 0 <= address < len(numbers):
          yield i, j, numbers[address]

  def _nonzero(self, term, rows, cols, trans):
    datatype = term.datatype
    return [(i, j, datatype.asnumber(value))
            for i, j, value in self._immediateEntries(term, rows, cols, trans)
            if datatype.asnumber(value) != 0]

  def _sum(self, terms):
    """`c1 * x1 + c2 * x2 ...` with the numbers folded into the scale factor.

    A one is not a multiplication and a minus one is a sign, so a selector --
    one entry, holding one -- reads its operand and does nothing else.
    Returns the expression and its flops.
    """
    d = self._descr
    datatype = d.result.datatype
    text = ''
    flops = 0
    for n, (value, operand) in enumerate(terms):
      if isinstance(d.alpha, (int, float)):
        factor = d.alpha * value
        negative = factor < 0
        magnitude = abs(factor)
        scale = '' if magnitude == 1 else f'{datatype.literal(magnitude)} * '
      else:
        negative = value < 0
        magnitude = abs(value)
        scale = f'{d.alpha} * ' if magnitude == 1 else f'{d.alpha} * {datatype.literal(magnitude)} * '
      flops += scale.count('*')
      if n == 0:
        text = f'{"-" if negative else ""}{scale}{operand}'
      else:
        text += f' {"-" if negative else "+"} {scale}{operand}'
        flops += 1
    return text, flops

  def _assign(self, target, expression, flops):
    """`target` is `expression`, under whatever beta says about its old value."""
    d = self._descr
    if d.beta == 0.0:
      return f'{target} = {expression};', flops
    if d.beta == 1.0:
      return f'{target} += {expression};', flops + 1
    return f'{target} = {d.beta} * {target} + {expression};', flops + 2

  def _generateImmediate(self, cpp):
    """A GEMM with an operand whose numbers are written into the code.

    One loop per column of the result (per row, where the immediate is the
    left operand) over the other operand, and in it the sum of that column's
    entries -- the loop over k is gone, and so are the operand and its
    zeros. For a selector the sum is one term: the column of the other
    operand the one points at.
    """
    d = self._descr
    m, n, k = d.mnk()
    Caccess = self._accessFun(d.result, (m.start, n.start), False, False)
    zero = d.result.datatype.literal(0)
    flops = 0

    if d.leftTerm.immediate is not None and d.rightTerm.immediate is not None:
      # a product of two tables of numbers is a table of numbers
      A = self._nonzero(d.leftTerm, m, k, d.transA)
      B = self._nonzero(d.rightTerm, k, n, d.transB)
      entries = dict()
      for i, ka, a in A:
        for kb, j, b in B:
          if ka == kb:
            entries[(i, j)] = entries.get((i, j), 0) + a * b
      for j in range(n.size()):
        for i in range(m.size()):
          value = entries.get((i, j), 0)
          if value == 0 and d.beta == 1.0:
            continue
          if isinstance(d.alpha, (int, float)):
            expression, cost = d.result.datatype.literal(d.alpha * value), 0
          else:
            expression, cost = f'{d.alpha} * {d.result.datatype.literal(value)}', 1
          statement, cost = self._assign(Caccess(i, j), expression, cost)
          cpp(statement)
          flops += cost
      return flops

    if d.rightTerm.immediate is not None:
      assert not d.isACsc, 'an immediate operand meets a dense one'
      Aaccess = self._accessFun(d.leftTerm, (m.start, k.start), False, d.transA)
      B = self._nonzero(d.rightTerm, k, n, d.transB)
      for j in range(n.size()):
        terms = [(value, Aaccess('m', kk)) for kk, jj, value in B if jj == j]
        if not terms and d.beta == 1.0:
          continue
        expression, cost = self._sum(terms) if terms else (zero, 0)
        with cpp.For(f'int m = 0; m < {m.size()}; ++m'):
          statement, cost = self._assign(Caccess('m', j), expression, cost)
          cpp(statement)
        flops += m.size() * cost
      return flops

    assert not d.isBCsc, 'an immediate operand meets a dense one'
    Baccess = self._accessFun(d.rightTerm, (k.start, n.start), False, d.transB)
    A = self._nonzero(d.leftTerm, m, k, d.transA)
    for i in range(m.size()):
      terms = [(value, Baccess(kk, 'n')) for ii, kk, value in A if ii == i]
      if not terms and d.beta == 1.0:
        continue
      expression, cost = self._sum(terms) if terms else (zero, 0)
      with cpp.For(f'int n = 0; n < {n.size()}; ++n'):
        statement, cost = self._assign(Caccess(i, 'n'), expression, cost)
        cpp(statement)
      flops += n.size() * cost
    return flops

  def generate(self, cpp, routineCache):
    d = self._descr

    if d.leftTerm.immediate is not None or d.rightTerm.immediate is not None:
      return self._generateImmediate(cpp)

    product = {
      (True, True): self._generateSparseSparse,
      (True, False): self._generateSparseDense,
      (False, True): self._generateDenseSparse,
      (False, False): self._generateDenseDense,
    }[d.isACsc, d.isBCsc]
    with hoisted(cpp, d.result.datatype, d.alpha, '_alpha') as alpha:
      return product(cpp, '' if d.alpha == 1.0 else f'{alpha} * ')
