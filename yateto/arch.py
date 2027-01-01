##
# @file
# This file is part of SeisSol.
#
# @author Carsten Uphoff (c.uphoff AT tum.de, http://www5.in.tum.de/wiki/index.php/Carsten_Uphoff,_M.Sc.)
#
# @section LICENSE
# Copyright (c) 2015-2018, SeisSol Group
# All rights reserved.
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# 1. Redistributions of source code must retain the above copyright notice,
#    this list of conditions and the following disclaimer.
#
# 2. Redistributions in binary form must reproduce the above copyright notice,
#    this list of conditions and the following disclaimer in the documentation
#    and/or other materials provided with the distribution.
#
# 3. Neither the name of the copyright holder nor the names of its
#    contributors may be used to endorse or promote products derived from this
#    software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
# ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
# LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
# CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
# SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
# INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
# CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
# ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
# POSSIBILITY OF SUCH DAMAGE.
#
# @section DESCRIPTION
#

from .memory import MemoryLayout
from .type import Datatype
from collections import namedtuple
from typing import Union
import re

class Alignment(object):
  """What a layout aligns to: a width, in bytes and in elements.

  A layout needs no more of a machine than this. Saying so is what lets one
  be laid out for a width the run was not configured for -- a kernel on the
  host reading a constant padded for a device would otherwise have to take
  the device's padding along with it.

  `base`, in bytes, is what an element's storage starts on where that is
  more than a column: the storage of one element is then rounded up to a
  multiple of it (`alignedSize`), so that elements stored one after the
  other each start there. None: an element starts as a column does, which
  is what every layout did before a device layout rule could ask for more.
  """

  def __init__(self, alignment, elementSize, base=None):
    assert alignment % elementSize == 0
    self.alignment = alignment
    self.alignedReals = alignment // elementSize
    if base is not None:
      assert base % alignment == 0, 'an element starts on a multiple of a column\'s width'
    self.base = base
    self.baseReals = None if base is None else base // elementSize

  def alignedLower(self, index):
    return index - index % self.alignedReals

  def alignedUpper(self, index):
    return index + (self.alignedReals - index % self.alignedReals) % self.alignedReals

  def checkAlignment(self, offset):
    return offset % self.alignedReals == 0

  def alignedSize(self, reals):
    """The storage of an element of `reals` reals: rounded up to the base an
    element starts on, where there is one."""
    if self.baseReals is None:
      return reals
    return reals + (self.baseReals - reals % self.baseReals) % self.baseReals

  def startAlignment(self):
    """What an element's storage starts on, in bytes."""
    return self.alignment if self.base is None else self.base

  def __eq__(self, other):
    return (isinstance(other, Alignment) and self.alignment == other.alignment
            and self.alignedReals == other.alignedReals and self.base == other.base)

  def __hash__(self):
    return hash((self.alignment, self.alignedReals, self.base))

  def __repr__(self):
    base = '' if self.base is None else ', base {} B'.format(self.base)
    return 'Alignment({} B, {} reals{})'.format(self.alignment, self.alignedReals, base)


class LayoutRule(object):
  """How a build lays out its tensors for the device code generator that
  states it: the columns of a tensor that aligns padded to `columns` bytes,
  and the storage of each of its elements starting on `base` bytes.

  A device's needs, applied to every tensor of the build, the host's
  included: one layout for the host and the device, so that everything which
  moves or sizes the data -- copies, offsets, allocations -- goes on reading
  the generated constants it reads today. The kernels for the host take it
  as given (`Architecture.cpuAlignment`). Only a tensor that asks for an
  aligned layout follows it; one that does not stays as it is.

  An exporter states one through `device_layout_rule(arch)`
  (`ExportFactory.layoutRuleOf`), and a build opts into it by handing it to
  its architecture (`Architecture.setLayoutRule`) before it declares a
  tensor. Without one, a build is laid out as it always was.
  """

  KEYS = ('columns', 'base')

  def __init__(self, columns, base):
    for what, value in (('columns', columns), ('base', base)):
      if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f'a layout rule\'s {what} is a number of bytes, got {value!r}.')
    if base % columns != 0:
      raise ValueError(f'a layout rule\'s base ({base} B) is a multiple of its columns '
                       f'({columns} B): an element starts where a column may.')
    self.columns = columns
    self.base = base

  @classmethod
  def fromDict(cls, stated):
    """The rule an exporter states as a mapping; refused by name where it
    states a key this yateto does not know or leaves one out."""
    if not isinstance(stated, dict) or set(stated) != set(cls.KEYS):
      raise ValueError(f'a layout rule states exactly {", ".join(cls.KEYS)}; '
                       f'got {stated!r}.')
    return cls(stated['columns'], stated['base'])

  def asDict(self):
    return {'columns': self.columns, 'base': self.base}

  def alignment(self, elementSize):
    """What a layout that aligns aligns to under this rule."""
    return Alignment(self.columns, elementSize, self.base)

  def __eq__(self, other):
    return isinstance(other, LayoutRule) and self.asDict() == other.asDict()

  def __hash__(self):
    return hash((self.columns, self.base))

  def __repr__(self):
    return 'LayoutRule(columns={} B, base={} B)'.format(self.columns, self.base)


class Architecture(object):
  def __init__(self,
               name,
               precision,
               alignment,
               enablePrefetch=False,
               backend='cpp',
               host_name=None,
               cacheline=None,
               host_alignment=None):
    """

    Args:
      name (str): name of the compute (main) architecture e.g., skx, thunderx2t99, power9
        sm_60, sm_61, etc.,
      backend (str): backend name e.g., cpp, cuda, hip, oneapi, hipsycl
      precision (str): either 'd' (or 'f64') or 's' (or 'f32') which stands for 'double'/FP64 or 'single'/FP32 precision, respectively
      alignment (int): length of a cache line in bytes
      enablePrefetch (bool): indicates whether the compute (main) architecture supports
          data prefetching
      host_name (str): name of the host (CPU) architecture. If the code is intended to be generated
          for a CPU-like architecture then the field should be equal to None.
    """
    self.name = name
    self.backend = backend
    self.host_name = host_name

    self.precision = precision.upper()
    if self.precision in ('Q', 'F128'):
      self.epsilon = 2**-112
      self.datatype = Datatype.F128
    elif self.precision in ('D', 'F64'):
      self.epsilon = 2**-52
      self.datatype = Datatype.F64
    elif self.precision in ('S', 'F32'):
      self.epsilon = 2**-23
      self.datatype = Datatype.F32
    else:
      raise ValueError(f'Unknown precision type {self.precision}')
    self.alignment = alignment
    assert self.alignment % self.datatype.size() == 0
    self.alignedReals = self.alignment // self.datatype.size()
    #: What the host would align to, where that is not what this architecture
    #: aligns to. A kernel that runs on the host can ask for its constants at
    #: this width instead, and read them without the device's padding.
    self.hostAlignment = Alignment(host_alignment or alignment,
                                   self.datatype.size())
    self.enablePrefetch = enablePrefetch

    self.uintTypename = 'unsigned'
    self.ulongTypename = 'unsigned long'

    self._tmpStackLimit = 524288
    self.is_accelerator = backend != 'cpp' and self.host_name != None

    self.host_name = self.host_name or self.name

    self.cacheline = cacheline or self.alignment

    #: The device layout rule the build follows (`LayoutRule`), or None for
    #: the layouts every build had before there was one.
    self.layoutRule = None

  def setLayoutRule(self, rule):
    """Has the build lay out its tensors by `rule`; None for as before.

    Set before the build declares a tensor and before `fixArchitectureGlobal`:
    a layout is built when its tensor is declared, against what is fixed
    then. Only a build with a device can have one, since it is a device's
    rule; and the build has to generate its device kernels through an
    exporter that states that very rule, which `Generator.generate` checks.
    """
    if rule is not None:
      if not isinstance(rule, LayoutRule):
        raise ValueError(f'a layout rule is a LayoutRule, not a {type(rule).__name__}.')
      if not self.is_accelerator:
        raise ValueError(f'{self.name} is a build for the host alone; a device layout rule is '
                         f'for a build with a device.')
      if rule.base % self.datatype.size() != 0 or rule.columns % self.datatype.size() != 0:
        raise ValueError(f'{rule} does not hold whole {self.datatype} values.')
    self.layoutRule = rule

  def layoutAlignment(self):
    """What the layouts of this build align to: the rule's width where the
    build follows a device layout rule, and this architecture otherwise, as
    every build did."""
    if self.layoutRule is None:
      return self
    return self.layoutRule.alignment(self.datatype.size())

  def cpuAlignment(self):
    """The width the generators of the host kernels may take an operand to be
    aligned to.

    This architecture's own where its layouts align to it -- in a build with a
    device, the device's width, a multiple of the host's so far. Under a
    device layout rule the layouts align to the rule's columns, which are
    narrower than the host's vectors, and the host's width (`hostAlignment`)
    is what an operand has to be aligned to for a vector instruction of the
    host to take it so.
    """
    return self if self.layoutRule is None else self.hostAlignment

  def alignedSize(self, reals):
    """The storage of an element of `reals` reals: as many, since an element
    starts as a column does without a device layout rule."""
    return reals

  def startAlignment(self):
    """What an element's storage starts on, in bytes."""
    return self.alignment

  def setTmpStackLimit(self, tmpStackLimit):
    self._tmpStackLimit = tmpStackLimit

  def alignedLower(self, index):
    return index - index % self.alignedReals

  def alignedUpper(self, index):
    return index + (self.alignedReals - index % self.alignedReals) % self.alignedReals

  def alignedShape(self, shape):
    return (self.alignedUpper(shape[0]),) + shape[1:]

  def checkAlignment(self, offset):
    return offset % self.alignedReals == 0

  def formatConstant(self, constant):
    return self.datatype.literal(constant)

  # Backwards-compatible aliases; the datatype is the source of truth now.
  @property
  def typename(self):
    return self.datatype.ctype()

  @property
  def bytesPerReal(self):
    return self.datatype.size()

  def onHeap(self, byteCount):
    """`byteCount` is a size in bytes."""
    return byteCount > self._tmpStackLimit

  def __eq__(self, other):
    return self.name == other.name

  def headers(self):
    """
    Includes for the test framework. I.e. to make the GPU APIs run.
    """

    if self.backend in ['cpp']:
      return []
    elif self.backend in ['cuda']:
      return ['cuda_runtime.h']
    elif self.backend in ['hip']:
      return ['hip/hip_runtime.h']
    elif self.backend in ['oneapi', 'hipsycl', 'acpp']:
      return ['sycl/sycl.hpp']


def _get_name_and_precision(ident):
  return ident[1:], ident[0].upper()

def getHostArchProperties(name):
  arch = {
    'noarch': (16, False),
    'wsm': (16, False),
    'snb': (32, False),
    'hsw': (32, True),
    'skx': (64, True),
    'knc': (64, False),
    'knl': (64, True),
    'naples': (32, True),
    'rome': (32, True),
    'milan': (32, True),
    'bergamo': (64, True),
    'turin': (64, True),
    'thunderx2t99': (16, True),
    'a64fx': (64, True),
    'neon': (16, True),
    'apple-m1': (16, True),
    'apple-m2': (16, True),
    'apple-m3': (16, True),
    'apple-m4': (16, True),
    'sve128': (16, True),
    'sve256': (32, True),
    'sve512': (64, True),
    'sve1024': (128, True),
    'sve2048': (256, True),
    'power9': (16, False),
    'power10': (16, False),
    'power11': (16, False),
    'rvv128': (16, True),
    'rvv256': (32, True),
    'rvv512': (64, True),
    'rvv1024': (128, True),
    'rvv2048': (256, True),
    'rvv4096': (512, True),
    'avx2-128': (16, True),
    'avx2-256': (32, True),
    'avx10-128': (16, True),
    'avx10-256': (32, True),
    'avx10-512': (64, True),
    'lsx': (16, True),
    'lasx': (32, True),
  }
  if name in arch:
    return arch[name]
  else:
    return (None, None)

#: Cache line in bytes per host architecture, where it is not simply the vector
#: width. A buffer wants to start on a line boundary; a vector load only cares
#: about the vector width. The two coincide on most targets, which is why one
#: value used to serve for both.
def getHostCacheline(name):
  cachelines = {
    'power9': 128,
    'power10': 128,
    'power11': 128,
    'a64fx': 256,
    'apple-m1': 128,
    'apple-m2': 128,
    'apple-m3': 128,
    'apple-m4': 128,
  }
  vectorsize, _ = getHostArchProperties(name)
  if vectorsize is None:
    return None
  # 64 bytes is the smallest line size in use on any of the targets below, so
  # it is the floor; a wider vector needs at least its own width.
  return max(cachelines.get(name, 64), vectorsize)

def getArchitectureIdentifiedBy(ident):
  name, precision = _get_name_and_precision(ident)

  alignment, prefetch = getHostArchProperties(name)
  return Architecture(name,
                      precision,
                      alignment,
                      prefetch,
                      cacheline=getHostCacheline(name))


def getHeterogeneousArchitectureIdentifiedBy(host_arch, device_arch, device_backend):
  device_arch, device_precision = _get_name_and_precision(device_arch)
  host_name, host_precision = _get_name_and_precision(host_arch)

  if (device_precision != host_precision):
    raise ValueError(f'Precision of host and compute arch. must be the same. '
                     f'Given: {host_arch}, {device_arch}')

  if device_arch.startswith('sm_'):
    alignment = 64
  elif device_arch.startswith('gfx'):
    alignment = 128
  elif re.match(r"\d+_\d+_\d+", device_arch):
    alignment = 32
  else:
    print(f'Unknown device arch: {device_arch}. Setting alignment to 32.')
    alignment = 32

  host_alignment, _ = getHostArchProperties(host_name)
  return Architecture(device_arch, device_precision, alignment, False,
                      device_backend, host_name,
                      host_alignment=host_alignment)


def useArchitectureIdentifiedBy(host_arch, device_arch=None, device_backend=None, layoutRule=None):
  """The architecture, fixed for the layouts declared from here on; with
  `layoutRule`, a build that follows that device layout rule
  (`Architecture.setLayoutRule`)."""
  if not (device_arch or device_backend):
    arch = getArchitectureIdentifiedBy(host_arch)

  elif (device_arch and device_backend):
    arch = getHeterogeneousArchitectureIdentifiedBy(host_arch, device_arch, device_backend)
  else:
    raise ValueError(f'given an incomplete set of input parameters: '
                     f'{host_arch}, {device_arch}, {device_backend}')

  arch.setLayoutRule(layoutRule)
  fixArchitectureGlobal(arch)
  return arch

HostArchDefinition = namedtuple('HostArchDefinition', 'archname precision alignment prefetch')
DeviceArchDefinition = namedtuple('DeviceArchDefinition', 'archname vendor backend precision alignment')

def deriveArchitecture(host_def: HostArchDefinition, device_def: Union[DeviceArchDefinition, None]):
  alignment_given, prefetch = getHostArchProperties(host_def.archname)

  alignment = alignment_given

  if host_def.alignment is not None:
    alignment = host_def.alignment
  if host_def.prefetch is not None:
    prefetch = host_def.prefetch

  if alignment is None:
    raise NotImplementedError(f'The architecture {host_def.archname} is unknown to Yateto, and no custom alignment was given')

  if prefetch is None:
    raise NotImplementedError(f'The architecture {host_def.archname} is unknown to Yateto, and no custom prefetching info was given')

  host_alignment = alignment

  if device_def is not None:
    assert host_def.precision == device_def.precision
    alignment = device_def.alignment
    if alignment is None:
      if device_def.vendor == 'nvidia':
        alignment = 64
      elif device_def.vendor == 'amd':
        alignment = 128
      elif device_def.vendor == 'intel':
        alignment = 32
      else:
        print(f'Unknown device vendor: {device_def.vendor}. Setting alignment to 32.')
        alignment = 32

    cacheline = max(alignment, alignment_given)

    return Architecture(device_def.archname, device_def.precision, alignment,
                        False, device_def.backend, host_def.archname, cacheline,
                        host_alignment=host_alignment)
  else:
    cacheline = max(getHostCacheline(host_def.archname) or alignment, alignment)
    return Architecture(host_def.archname,
                        host_def.precision,
                        alignment,
                        prefetch,
                        cacheline=cacheline)

def fixArchitectureGlobal(arch):
  """Has the layouts declared from here on align as `arch` lays out its
  tensors: to the architecture itself, or to its device layout rule's width
  where it follows one (`Architecture.layoutAlignment`)."""
  layoutAlignment = getattr(arch, 'layoutAlignment', None)
  MemoryLayout.setAlignmentArch(arch if layoutAlignment is None else layoutAlignment())
