"""Keep the loaded models in RAM.

On a PC with little free memory and a hard disk, Windows moves idle memory to the page file. The models
then have to be read back from disk on the next turn, which can take minutes. Asking Windows to keep
the agent's current memory resident avoids that.
"""
import ctypes
import os
import sys


class _Counters(ctypes.Structure):
    _fields_ = [("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong),
                ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]


def keep_resident(extra_mb=150):
    """Pin the current memory (+ some room) in RAM. Returns the pinned size in MB, or None."""
    if sys.platform != "win32":
        return None
    k32, psapi = ctypes.WinDLL("kernel32"), ctypes.WinDLL("psapi")
    k32.GetCurrentProcess.restype = ctypes.c_void_p        # a 64-bit handle, not an int
    psapi.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong]
    proc = k32.GetCurrentProcess()
    c = _Counters()
    c.cb = ctypes.sizeof(c)
    if not psapi.GetProcessMemoryInfo(proc, ctypes.byref(c), c.cb):
        return None
    lo = c.WorkingSetSize + extra_mb * 2 ** 20
    hi = lo + 512 * 2 ** 20
    k32.SetProcessWorkingSetSizeEx.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_ulong]
    HARD_MIN, MAX_DISABLE = 0x1, 0x8          # keep at least `lo` resident; no upper limit
    if not k32.SetProcessWorkingSetSizeEx(proc, lo, hi, HARD_MIN | MAX_DISABLE):
        return None
    return lo // 2 ** 20


def physical_cores():
    return max(1, (os.cpu_count() or 2) // 2)
