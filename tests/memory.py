"""Storage measurements for the memory-bound tests, in KiB, counting space reserved but never touched (a resident-size
measure would miss it). Importing it runs nothing.
- address_kib(): the storage this process holds now. Linux: VmSize in /proc/self/status (the address space). macOS:
  the bytes the malloc zones have handed out (malloc_zone_statistics), which cover the library's allocations (huge.c
  and the kernels allocate only through malloc, calloc and realloc).
- peak_kib(): the peak of VmSize (VmPeak) on Linux. None elsewhere: macOS keeps no peak of either measure, so a test
  of a peak prints UNCHECKED and checks only its outputs there."""
import ctypes
import ctypes.util
import sys

UNCHECKED = f"memory bound not checked: no peak address-space counter on {sys.platform}"


def _status(field):
    with open("/proc/self/status") as status:
        return next(int(line.split()[1]) for line in status if line.startswith(field + ":"))


class _Zones(ctypes.Structure):   # malloc_statistics_t
    _fields_ = [("blocks_in_use", ctypes.c_uint), ("size_in_use", ctypes.c_size_t),
                ("max_size_in_use", ctypes.c_size_t), ("size_allocated", ctypes.c_size_t)]


def address_kib():
    if sys.platform == "linux":
        return _status("VmSize")
    zones = _Zones()
    ctypes.CDLL(ctypes.util.find_library("c")).malloc_zone_statistics(None, ctypes.byref(zones))
    return zones.size_in_use >> 10


def peak_kib():
    return _status("VmPeak") if sys.platform == "linux" else None
