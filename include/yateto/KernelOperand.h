#ifndef YATETO_KERNELOPERAND_H_
#define YATETO_KERNELOPERAND_H_

#include <cstddef>
#include <cstdint>

namespace yateto {

/// How a kernel uses what its caller hands over.
enum class Access : std::uint8_t {
  /// By value: a scalar.
  Value,
  /// Through its address, only reading it.
  Read,
  /// Through its address, writing it; it may read it as well.
  Write
};

/// What a kernel says of an operand its caller hands over (see `visitOperands` of the generated
/// kernels): the tensor it is, whose class has its shape and size, or those of the members of its
/// family, and how the kernel uses it.
template <typename TensorT, Access AccessV>
struct KernelOperand {
  using Tensor = TensorT;
  static constexpr Access Use = AccessV;
};

/// The members of a kernel for a device by which it reaches an operand of every element of its
/// batch.
template <typename DataT>
struct BatchMember {
  /// The operand of the first element, or a table with a pointer for every element.
  DataT& data;
  /// An offset into the operand of every element, in entries.
  int& extraOffset;
  /// The distance from one element to the next, in entries, where the kernel leaves it to its
  /// caller; null elsewhere.
  std::size_t* stride;
  /// The position of the operand in the table of every element, likewise.
  unsigned* slot;
};

template <typename DataT>
BatchMember(DataT&, int&, std::size_t*, unsigned*) -> BatchMember<DataT>;

} // namespace yateto

#endif // YATETO_KERNELOPERAND_H_
