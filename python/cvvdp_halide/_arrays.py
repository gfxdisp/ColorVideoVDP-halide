"""Reading arrays without importing numpy or torch.

numpy arrays (and Pillow images, and anything else with
__array_interface__) and torch tensors describe their own memory: where it
starts, the shape, the strides, and the sample type. That's all the library
needs (it reads the samples where they are, or copies them into its own
order), so neither package is needed here, and neither is imported.
"""

import ctypes

from . import _lib

# numpy's typestr (without the byte order) and torch's dtype names ->
# (sample type, bits). torch.int16 is taken as uint16 packed into int16, as
# the official reads it (torch had no uint16 type).
_NUMPY_TYPES = {
    "u1": (_lib.SAMPLES_UINT, 8),
    "u2": (_lib.SAMPLES_UINT, 16),
    "f2": (_lib.SAMPLES_FLOAT, 16),
    "f4": (_lib.SAMPLES_FLOAT, 32),
}
_TORCH_TYPES = {
    "torch.uint8": (_lib.SAMPLES_UINT, 8),
    "torch.uint16": (_lib.SAMPLES_UINT, 16),
    "torch.int16": (_lib.SAMPLES_UINT, 16),
    "torch.float16": (_lib.SAMPLES_FLOAT, 16),
    "torch.float32": (_lib.SAMPLES_FLOAT, 32),
}
_SUPPORTED = "uint8, uint16, float16 or float32"


class ArrayView:
    """One array's memory: `address` of element (0, 0, ...), its `shape`,
    `strides` in bytes per dimension, `sample_type` (_lib.SAMPLES_*) and
    `bits`. `owner` keeps the memory alive while the view is used (e.g. a
    CPU copy of a GPU tensor)."""

    def __init__(self, address, shape, strides, sample_type, bits, owner):
        self.address = address
        self.shape = tuple(shape)
        self.strides = tuple(strides)
        self.sample_type = sample_type
        self.bits = bits
        self.owner = owner

    def type_name(self):
        kind = "float" if self.sample_type == _lib.SAMPLES_FLOAT else "uint"
        return f"{kind}{self.bits}"


def _contiguous_strides(shape, item_size):
    """The byte strides of a C-order (last dimension fastest) array."""
    strides = []
    step = item_size
    for size in reversed(shape):
        strides.append(step)
        step *= size
    return list(reversed(strides))


def _from_torch(tensor):
    if tensor.device.type != "cpu":
        # The library reads CPU memory: copy to it first (and keep the copy).
        tensor = tensor.detach().cpu()
    dtype = str(tensor.dtype)
    if dtype not in _TORCH_TYPES:
        raise TypeError(f"a tensor of {dtype}: frames must be {_SUPPORTED}")
    sample_type, bits = _TORCH_TYPES[dtype]
    item = tensor.element_size()
    strides = [s * item for s in tensor.stride()]  # torch's strides are in elements
    return ArrayView(tensor.data_ptr(), tensor.shape, strides, sample_type, bits, tensor)


def _from_array_interface(obj):
    interface = obj.__array_interface__
    typestr = interface["typestr"]
    if typestr[0] == ">" or typestr[1:] not in _NUMPY_TYPES:
        raise TypeError(f"an array of type '{typestr}': frames must be {_SUPPORTED} "
                        "(in the machine's byte order)")
    sample_type, bits = _NUMPY_TYPES[typestr[1:]]
    shape = interface["shape"]
    strides = interface.get("strides") or _contiguous_strides(shape, bits // 8)
    data = interface["data"]
    owner = obj
    if isinstance(data, tuple):
        address = data[0]  # (address, read-only flag)
    else:
        # The data itself (e.g. Pillow gives bytes): point into it.
        buffer = ctypes.create_string_buffer(bytes(data), len(data))
        address = ctypes.addressof(buffer)
        owner = (obj, buffer)
    if interface.get("offset"):
        address += interface["offset"]
    return ArrayView(address, shape, strides, sample_type, bits, owner)


def describe(obj, what):
    """An ArrayView of a numpy array, torch tensor or other array. `what`
    names it in messages (e.g. "the test frame")."""
    if hasattr(obj, "data_ptr") and hasattr(obj, "stride") and hasattr(obj, "element_size"):
        return _from_torch(obj)
    if hasattr(obj, "__array_interface__"):
        return _from_array_interface(obj)
    raise TypeError(f"{what} is a {type(obj).__name__}: pass a numpy array, a torch tensor, "
                    "or another object with __array_interface__")
