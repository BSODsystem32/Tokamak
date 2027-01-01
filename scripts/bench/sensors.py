"""Read-only, optional CPU and GPU telemetry. Missing fields are never zero-filled."""
import ctypes as ct
import math
import os
from pathlib import Path
import re
import struct
import time

U32 = ct.c_uint32
U64 = ct.c_uint64
PTR = ct.c_void_p


class Field(ct.Structure):
    # nvmlFieldValue_t. Only use the unsigned 64-bit member of nvmlValue_t.
    _fields_ = [("field", U32), ("scope", U32), ("stamp", ct.c_int64),
                ("latency", ct.c_int64), ("kind", ct.c_int), ("code", ct.c_int),
                ("value", U64)]


class Memory(ct.Structure):
    _fields_ = [("version", U32), ("total", U64), ("reserved", U64), ("free", U64), ("used", U64)]


class Temperature(ct.Structure):
    _fields_ = [("version", U32), ("sensor", ct.c_int), ("temperature", ct.c_int)]


def bind(lib, name, result, *args):
    func = getattr(lib, name)
    func.restype, func.argtypes = result, args
    return func


class Nvml:
    counters = {74: "gpu_cap_ns", 75: "gpu_thermal_ns", 269: "gpu_sw_thermal_ns",
                270: "gpu_hw_thermal_ns", 271: "gpu_brake_ns"}

    def __init__(self, index):
        if os.name == "nt":
            self.lib = ct.WinDLL("nvml.dll", winmode=0x800)  # System32
        else:
            self.lib = ct.CDLL("libnvidia-ml.so.1")
        self.stop = bind(self.lib, "nvmlShutdown", ct.c_int)
        device = bind(self.lib, "nvmlDeviceGetHandleByIndex_v2", ct.c_int, U32, PTR)
        if bind(self.lib, "nvmlInit_v2", ct.c_int)():
            raise OSError("nvmlInit_v2")
        self.gpu = PTR()
        try:
            if index < 0 or device(index, ct.byref(self.gpu)):
                raise OSError("NVML device index")
            self.calls = []
            self.memory = bind(self.lib, "nvmlDeviceGetMemoryInfo_v2", ct.c_int, PTR, PTR) \
                if hasattr(self.lib, "nvmlDeviceGetMemoryInfo_v2") else None
            self.util = bind(self.lib, "nvmlDeviceGetUtilizationRates", ct.c_int, PTR, PTR)
            for key, name, args, kind in [
                ("gpu_sm_mhz", "ClockInfo", (1,), U32),
                ("gpu_mem_mhz", "ClockInfo", (2,), U32),
                ("gpu_power_mw", "PowerUsage", (), U32),
                ("gpu_limit_mw", "EnforcedPowerLimit", (), U32),
                ("gpu_reasons", "CurrentClocksEventReasons", (), U64),
            ]:
                try:
                    fn = bind(self.lib, "nvmlDeviceGet" + name, ct.c_int, PTR,
                              *([U32] * len(args)), PTR)
                    self.calls.append((key, fn, args, kind))
                except AttributeError:
                    pass
            self.temp = bind(self.lib, "nvmlDeviceGetTemperatureV", ct.c_int, PTR, PTR) \
                if hasattr(self.lib, "nvmlDeviceGetTemperatureV") else None
            if self.temp is None:
                fn = bind(self.lib, "nvmlDeviceGetTemperature", ct.c_int, PTR, U32, PTR)
                self.calls.append(("gpu_c", fn, (0,), U32))
            self.fields = bind(self.lib, "nvmlDeviceGetFieldValues", ct.c_int, PTR, ct.c_int, PTR)
        except Exception:
            self.stop()
            raise

    def sample(self):
        data = {}
        for key, func, args, kind in self.calls:
            value = kind()
            if not func(self.gpu, *args, ct.byref(value)):
                data[key] = value.value
        if self.temp:
            t = Temperature((1 << 24) | ct.sizeof(Temperature), 0, 0)
            if not self.temp(self.gpu, ct.byref(t)):
                data["gpu_c"] = t.temperature
        busy = (U32 * 2)()
        if not self.util(self.gpu, busy):
            data["gpu_usage_pct"], data["gpu_memory_usage_pct"] = busy
        if self.memory:
            size = Memory((2 << 24) | ct.sizeof(Memory))
            if not self.memory(self.gpu, ct.byref(size)):
                data["gpu_used_bytes"] = size.used
                data["gpu_free_bytes"] = size.free
        fields = (Field * len(self.counters))()
        for f, number in zip(fields, self.counters):
            f.field = number
        if not self.fields(self.gpu, len(fields), fields):
            for f in fields:
                if f.code == 0 and f.kind == 3:  # NVML_VALUE_TYPE_UNSIGNED_LONG_LONG
                    data[self.counters[f.field]] = f.value
        if "gpu_reasons" in data:
            data["gpu_thermal"] = bool(data["gpu_reasons"] & 0x60)
            data["gpu_power_cap"] = bool(data["gpu_reasons"] & 4)
        return data

    def close(self):
        self.stop()


HEADER = struct.Struct("<4sIIq6I")
SENSORS = {
    "DTS": {"CPU Package": "cpu_c", "Package/Ring Thermal Throttling": "cpu_thermal",
            "Package/Ring Power Limit Exceeded": "cpu_power_cap"},
    "Enhanced": {"CPU Package Power": "cpu_w", "PL1 Power Limit (Dynamic)": "cpu_pl1_w",
                 "PL2 Power Limit (Dynamic)": "cpu_pl2_w"},
    "Performance Limit Reasons": {"IA: Thermal Event": "cpu_ia_thermal",
                                  "IA: PROCHOT": "cpu_prochot",
                                  "IA: Package-Level RAPL/PBM PL1": "cpu_pl1",
                                  "IA: Package-Level RAPL/PBM PL2,PL3": "cpu_pl23"},
}


def layout(header):
    sig, version, _, poll, so, ss, ns, ro, rs, nr = HEADER.unpack_from(header)
    size = ro + rs * nr
    if (sig != b"HWiS" or version != 2 or ss < 264 or rs < 316 or
            not HEADER.size <= so <= so + ss * ns <= ro or size > 32 * 1024**2):
        raise ValueError("unexpected HWiNFO layout")
    return poll, so, ss, ns, ro, rs, nr, size


def decode(data, now, previous):
    poll, so, ss, ns, ro, rs, nr, size = layout(data)
    if len(data) < size:
        raise ValueError("truncated HWiNFO snapshot")
    result = {"poll": poll, "age_s": now - poll}
    if not 0 <= now - poll <= 4:
        return dict(result, state="stale")
    if previous is not None and poll <= previous:
        return dict(result, state="repeat" if poll == previous else "backward")

    def label(pos):
        return data[pos:pos+128].split(b"\0", 1)[0].decode("ascii", "replace")

    groups = [label(so + i * ss + 8) for i in range(ns)]
    seen = set()
    for i in range(nr):
        offset = ro + i * rs
        group = struct.unpack_from("<I", data, offset + 4)[0]
        if group >= ns:
            raise ValueError("HWiNFO group index")
        name = groups[group]
        if not name.startswith("CPU [#0]:"):
            continue
        section = name.rsplit(": ", 1)[-1]
        field = label(offset + 12)
        key = SENSORS.get(section, {}).get(field)
        core = re.fullmatch(r"([PE])-core (\d+) Thermal Throttling", field)
        thread = re.fullmatch(r"([PE])-core (\d+)(?: T(\d+))? (Effective Clock|Usage)", field)
        if core and section == "DTS":
            key = f"{core[1]}{core[2]}_thermal"
        elif thread and name.count(":") == 1:
            suffix = "mhz" if thread[4] == "Effective Clock" else "usage_pct"
            key = f"{thread[1]}{thread[2]}_t{thread[3] or 0}_{suffix}"
        if not key:
            continue
        value = struct.unpack_from("<d", data, offset + 284)[0]
        valid = math.isfinite(value)
        if key.endswith("_w"):
            valid &= 0 < value < 2000
        elif key.endswith("_c"):
            valid &= -25 < value < 150
        elif key.endswith("_mhz"):
            valid &= 0 <= value < 20000
        elif key.endswith("_pct"):
            valid &= 0 <= value <= 100
        else:
            valid &= value in (0, 1)
        result[key] = value if valid and key not in seen else None
        seen.add(key)
    return dict(result, state="new")


def hwinfo(previous):
    # Open an existing shared section read-only. Never create a mapping.
    kernel = ct.WinDLL("kernel32", use_last_error=True)
    handle = bind(kernel, "OpenFileMappingW", PTR, U32, ct.c_int, ct.c_wchar_p)(
        4, False, r"Global\HWiNFO_SENS_SM2")
    if not handle:
        raise ct.WinError(ct.get_last_error())

    def read(n):
        ptr = bind(kernel, "MapViewOfFile", PTR, PTR, U32, U32, U32, ct.c_size_t)(
            handle, 4, 0, 0, n)
        if not ptr:
            raise ct.WinError(ct.get_last_error())
        try:
            return ct.string_at(ptr, n)
        finally:
            bind(kernel, "UnmapViewOfFile", ct.c_int, PTR)(ptr)

    try:
        header = read(HEADER.size)
        data = read(layout(header)[-1])
        if data[:HEADER.size] != header or read(HEADER.size) != header:
            return {"state": "updating"}
        return decode(data, time.time(), previous)
    finally:
        bind(kernel, "CloseHandle", ct.c_int, PTR)(handle)


class PdhValue(ct.Structure):
    _fields_ = [("status", U32), ("value", ct.c_double)]


def core_masks(raw, width):
    """Group-relative logical CPU masks from RelationProcessorCore records."""
    result = []
    pos = 0
    while pos < len(raw):
        if width not in (4, 8) or pos + 32 > len(raw):
            raise ValueError("truncated processor header")
        relation, size = struct.unpack_from("<II", raw, pos)
        groups, = struct.unpack_from("<H", raw, pos + 30)
        if (relation != 0 or groups == 0 or pos + size > len(raw)
                or 32 + groups * (width + 8) > size):
            raise ValueError("invalid group affinity")
        masks = []
        for g in range(groups):
            p = pos + 32 + g * (width + 8)
            mask = int.from_bytes(raw[p:p+width], "little")
            group, = struct.unpack_from("<H", raw, p + width)
            masks.append(dict(group=group, logical=[j for j in range(width * 8) if mask & (1 << j)]))
        result.append(dict(efficiency=raw[pos+9], masks=masks))
        pos += size
    return result


def windows_cores():
    if os.name != "nt":
        return None
    try:
        query = bind(ct.WinDLL("kernel32"), "GetLogicalProcessorInformationEx",
                     ct.c_int, U32, PTR, PTR)
        n = U32()
        query(0, None, ct.byref(n))
        if 0 < n.value < 64 * 1024 ** 2:
            buf = ct.create_string_buffer(n.value)
            if query(0, buf, ct.byref(n)):
                return core_masks(buf.raw[:n.value], ct.sizeof(PTR))
    except (OSError, ValueError, AttributeError):
        pass
    return None


class WindowsCpu:
    """PDH counters and an optional existing HWiNFO shared section."""
    def __init__(self):
        api = ct.WinDLL("pdh.dll", winmode=0x800)
        self.poll = None
        self.query = PTR()
        self.handles = {}
        self.queries = bind(api, "PdhCollectQueryData", U32, PTR)
        self.get = bind(api, "PdhGetFormattedCounterValue", U32, PTR, U32, PTR, PTR)
        self.end = bind(api, "PdhCloseQuery", U32, PTR)
        if bind(api, "PdhOpenQueryW", U32, ct.c_wchar_p, PTR, PTR)(None, None, ct.byref(self.query)):
            return
        add = bind(api, "PdhAddEnglishCounterW", U32, PTR, ct.c_wchar_p, PTR, PTR)
        for name, key in (
            ("cpu_pkg_mw", r"\Energy Meter(RAPL_Package0_PKG)\Power"),
            ("cpu_mhz", r"\Processor Information(_Total)\Actual Frequency"),
            ("cpu_usage_pct", r"\Processor Information(_Total)\% Processor Time"),
        ):
            handle = PTR()
            if not add(self.query, key, None, ct.byref(handle)):
                self.handles[name] = handle
        self.queries(self.query)

    def sample(self):
        data = {}
        if self.query and not self.queries(self.query):
            for key, handle in self.handles.items():
                value = PdhValue()
                if (not self.get(handle, 0x8200, None, ct.byref(value))
                        and value.status in (0, 1) and math.isfinite(value.value)):
                    data[key] = value.value
        try:
            sensors = hwinfo(self.poll)
        except (OSError, ValueError, struct.error):
            sensors = {"state": "unavailable"}
        if sensors["state"] == "new":
            self.poll = sensors["poll"]
        return dict(data, **sensors)

    def close(self):
        if self.query:
            self.end(self.query)


def number(path):
    try:
        return int(path.read_text().strip())
    except (OSError, ValueError):
        return None


class LinuxCpu:
    """Read sysfs package 0 when exposed to the invoking user."""
    def __init__(self):
        self.previous = None
        self.rapl = Path("/sys/class/powercap/intel-rapl:0/energy_uj")
        self.temperature = None
        base = Path("/sys/class/hwmon")
        for label in base.glob("hwmon*/temp*_label"):
            try:
                if label.read_text().strip() in ("Package id 0", "Tctl"):
                    self.temperature = label.with_name(label.name.replace("_label", "_input"))
                    break
            except OSError:
                continue

    def sample(self):
        data = {}
        if self.temperature:
            mc = number(self.temperature)
            if mc is not None:
                data["cpu_c"] = mc / 1000
        energy = number(self.rapl)
        now = time.monotonic()
        if energy is not None and self.previous:
            delta = energy - self.previous[0]
            seconds = now - self.previous[1]
            if delta >= 0 and seconds > 0:
                data["cpu_w"] = delta / 1e6 / seconds
        self.previous = (energy, now) if energy is not None else None
        cpu = Path("/sys/devices/system/cpu/cpu0")
        khz = number(cpu / "cpufreq/scaling_cur_freq")
        if khz is not None:
            data["cpu0_scaling_mhz"] = khz / 1000
        data["cpu0_package_throttle_count"] = number(cpu / "thermal_throttle/package_throttle_count")
        return data

    def close(self):
        pass
