/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

//! Process-wide dynamic NVML loader shared across Helios, Flare, Flare CLI, and Heliopause.
//!
//! NVML is loaded and initialized once per process through a `OnceLock` and remains initialized
//! until process exit. Repeated `nvmlInit_v2` / `nvmlShutdown` cycles leak an NVML event file
//! descriptor per call, so long-lived polling processes (`HardwareMonitor`, `flare agent`) must
//! never shut down and reinitialize NVML.

use std::ffi::{CStr, c_char, c_int, c_uint, c_void};
use std::sync::OnceLock;

use libloading::Library;

/// `NVML_ERROR_NOT_SUPPORTED`.
pub const NOT_SUPPORTED: c_int = 3;
/// `NVML_P2P_CAPS_INDEX_NVLINK`.
pub const P2P_CAPS_INDEX_NVLINK: c_uint = 2;
/// `NVML_P2P_STATUS_OK`.
pub const P2P_STATUS_OK: c_uint = 0;
/// `NVML_TEMPERATURE_GPU`.
pub const TEMPERATURE_GPU: c_uint = 0;
/// `NVML_CLOCK_SM`.
pub const CLOCK_SM: c_uint = 1;

/// Opaque `nvmlDevice_t` handle owned by the loaded NVML library.
#[derive(Clone, Copy, Debug)]
pub struct Device(*mut c_void);

// SAFETY: NVML device handles are process-wide opaque pointers safe to share across threads.
unsafe impl Send for Device {}
unsafe impl Sync for Device {}

/// `nvmlMemory_t` (version 1) filled by `nvmlDeviceGetMemoryInfo`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Memory {
    pub total: u64,
    pub free: u64,
    pub used: u64,
}

/// `nvmlUtilization_t` filled by `nvmlDeviceGetUtilizationRates`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Utilization {
    pub gpu: c_uint,
    pub memory: c_uint,
}

/// `nvmlPciInfo_t` filled by `nvmlDeviceGetPciInfo_v3`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct PciInfo {
    _bus_id_legacy: [c_char; 16],
    _domain: c_uint,
    _bus: c_uint,
    _device: c_uint,
    /// PCI device ID in the high 16 bits and vendor ID in the low 16 bits.
    pub device_id: c_uint,
    _subsystem_id: c_uint,
    pub bus_id: [c_char; 32],
}

impl PciInfo {
    /// PCI `(domain, bus, device)` tuple for ordering devices in PCI bus order.
    pub fn pci_location(&self) -> (u32, u32, u32) {
        (self._domain, self._bus, self._device)
    }

    /// PCI subsystem vendor and device identifier.
    pub fn subsystem_id(&self) -> u32 {
        self._subsystem_id
    }

    /// NUL-terminated PCI bus ID string reported in `bus_id`.
    pub fn bus_id_lossy(&self) -> String {
        // SAFETY: NVML guarantees NUL termination within `bus_id`; fall back to full slice length.
        let bytes: &[u8] = unsafe {
            std::slice::from_raw_parts(self.bus_id.as_ptr().cast::<u8>(), self.bus_id.len())
        };
        let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
        String::from_utf8_lossy(&bytes[..end]).into_owned()
    }
}

type ErrorStringFn = unsafe extern "C" fn(c_int) -> *const c_char;
type InitFn = unsafe extern "C" fn() -> c_int;
type CountFn = unsafe extern "C" fn(*mut c_uint) -> c_int;
type HandleByIndexFn = unsafe extern "C" fn(c_uint, *mut *mut c_void) -> c_int;
type HandleByStrFn = unsafe extern "C" fn(*const c_char, *mut *mut c_void) -> c_int;
type GetIndexFn = unsafe extern "C" fn(*mut c_void, *mut c_uint) -> c_int;
type GetTextFn = unsafe extern "C" fn(*mut c_void, *mut c_char, c_uint) -> c_int;
type GetMemoryFn = unsafe extern "C" fn(*mut c_void, *mut Memory) -> c_int;
type GetPciFn = unsafe extern "C" fn(*mut c_void, *mut PciInfo) -> c_int;
type GetCapabilityFn = unsafe extern "C" fn(*mut c_void, *mut c_int, *mut c_int) -> c_int;
type GetUtilizationFn = unsafe extern "C" fn(*mut c_void, *mut Utilization) -> c_int;
type GetSensorFn = unsafe extern "C" fn(*mut c_void, c_uint, *mut c_uint) -> c_int;
type GetP2pFn = unsafe extern "C" fn(*mut c_void, *mut c_void, c_uint, *mut c_uint) -> c_int;
type GetU32Fn = unsafe extern "C" fn(*mut c_void, *mut c_uint) -> c_int;

/// Initialized process-wide NVML function table backed by a permanently loaded system library.
pub struct Nvml {
    _library: &'static Library,
    error_string: Option<ErrorStringFn>,
    get_count: CountFn,
    get_by_index: HandleByIndexFn,
    get_by_uuid: HandleByStrFn,
    get_by_pci: HandleByStrFn,
    get_index: Option<GetIndexFn>,
    get_name: GetTextFn,
    get_uuid: GetTextFn,
    get_memory: GetMemoryFn,
    get_pci: GetPciFn,
    get_capability: Option<GetCapabilityFn>,
    get_utilization: Option<GetUtilizationFn>,
    get_temperature: Option<GetSensorFn>,
    get_clock: Option<GetSensorFn>,
    get_p2p: Option<GetP2pFn>,
    get_enforced_power_limit: Option<GetU32Fn>,
    get_power_management_limit: Option<GetU32Fn>,
}

// SAFETY: All stored symbols point into a leaked process-lifetime dynamic library and NVML APIs
// are thread-safe after `nvmlInit_v2`.
unsafe impl Send for Nvml {}
unsafe impl Sync for Nvml {}

static NVML: OnceLock<std::result::Result<Nvml, String>> = OnceLock::new();

#[cfg(unix)]
const LIBRARY_NAME: &str = "libnvidia-ml.so.1";
#[cfg(windows)]
const LIBRARY_NAME: &str = "nvml.dll";

fn open_system_library() -> std::result::Result<Library, libloading::Error> {
    #[cfg(unix)]
    // SAFETY: Loading the system NVIDIA NVML shared library once for the lifetime of the process.
    unsafe {
        Library::new(LIBRARY_NAME)
    }
    #[cfg(windows)]
    // SAFETY: Restricting lookup to System32 prevents DLL search-order hijacking.
    unsafe {
        libloading::os::windows::Library::load_with_flags(
            LIBRARY_NAME,
            windows_sys::Win32::System::LibraryLoader::LOAD_LIBRARY_SEARCH_SYSTEM32,
        )
        .map(Library::from)
    }
}

fn load_symbol<T: Copy>(library: &'static Library, name: &[u8]) -> std::result::Result<T, String> {
    // SAFETY: Caller passes the exact C symbol name and matching ABI function pointer type.
    unsafe { library.get::<T>(name) }
        .map(|symbol| *symbol)
        .map_err(|error| error.to_string())
}

fn load_optional<T: Copy>(library: &'static Library, name: &[u8]) -> Option<T> {
    // SAFETY: Caller passes the exact C symbol name and matching ABI function pointer type.
    unsafe { library.get::<T>(name) }.ok().map(|symbol| *symbol)
}

fn describe_code(error_string: Option<ErrorStringFn>, code: c_int) -> String {
    if let Some(describe) = error_string {
        // SAFETY: `nvmlErrorString` accepts any return code and returns a static NUL string.
        let ptr = unsafe { describe(code) };
        if !ptr.is_null() {
            // SAFETY: Non-null pointer returned by `nvmlErrorString` is valid static NUL text.
            return unsafe { CStr::from_ptr(ptr) }
                .to_string_lossy()
                .into_owned();
        }
    }
    String::new()
}

impl Nvml {
    /// Load and initialize the system NVML library once for the lifetime of the process.
    pub fn load() -> std::result::Result<&'static Self, String> {
        NVML.get_or_init(|| {
            let library = open_system_library()
                .map_err(|error| format!("cannot load {LIBRARY_NAME}: {error}"))?;
            // Keep the library mapped permanently; calling `nvmlShutdown` leaks an event FD.
            let library: &'static Library = Box::leak(Box::new(library));
            let error_string = load_optional::<ErrorStringFn>(library, b"nvmlErrorString\0");
            let init = load_symbol::<InitFn>(library, b"nvmlInit_v2\0")?;
            // SAFETY: `nvmlInit_v2` takes no arguments and initializes process-wide NVML state.
            let code = unsafe { init() };
            if code != 0 {
                let message = describe_code(error_string, code);
                return Err(if message.is_empty() {
                    format!("nvmlInit_v2 failed with NVML error {code}")
                } else {
                    format!("nvmlInit_v2 failed with NVML error {code} ({message})")
                });
            }
            Ok(Self {
                _library: library,
                error_string,
                get_count: load_symbol(library, b"nvmlDeviceGetCount_v2\0")?,
                get_by_index: load_symbol(library, b"nvmlDeviceGetHandleByIndex_v2\0")?,
                get_by_uuid: load_symbol(library, b"nvmlDeviceGetHandleByUUID\0")?,
                get_by_pci: load_symbol(library, b"nvmlDeviceGetHandleByPciBusId_v2\0")?,
                get_index: load_optional(library, b"nvmlDeviceGetIndex\0"),
                get_name: load_symbol(library, b"nvmlDeviceGetName\0")?,
                get_uuid: load_symbol(library, b"nvmlDeviceGetUUID\0")?,
                get_memory: load_symbol(library, b"nvmlDeviceGetMemoryInfo\0")?,
                get_pci: load_symbol(library, b"nvmlDeviceGetPciInfo_v3\0")?,
                get_capability: load_optional(library, b"nvmlDeviceGetCudaComputeCapability\0"),
                get_utilization: load_optional(library, b"nvmlDeviceGetUtilizationRates\0"),
                get_temperature: load_optional(library, b"nvmlDeviceGetTemperature\0"),
                get_clock: load_optional(library, b"nvmlDeviceGetClockInfo\0"),
                get_p2p: load_optional(library, b"nvmlDeviceGetP2PStatus\0"),
                get_enforced_power_limit: load_optional(
                    library,
                    b"nvmlDeviceGetEnforcedPowerLimit\0",
                ),
                get_power_management_limit: load_optional(
                    library,
                    b"nvmlDeviceGetPowerManagementLimit\0",
                ),
            })
        })
        .as_ref()
        .map_err(Clone::clone)
    }

    /// Human-readable NVML error description when `nvmlErrorString` is present.
    pub fn error_string(&self, code: c_int) -> String {
        describe_code(self.error_string, code)
    }

    pub fn device_count(&self) -> std::result::Result<u32, c_int> {
        let mut count: c_uint = 0;
        // SAFETY: Output pointer is valid for the duration of the call.
        let code = unsafe { (self.get_count)(&mut count) };
        if code == 0 { Ok(count) } else { Err(code) }
    }

    pub fn device_by_index(&self, index: u32) -> std::result::Result<Device, c_int> {
        let mut handle: *mut c_void = std::ptr::null_mut();
        // SAFETY: Output pointer is valid for the duration of the call.
        let code = unsafe { (self.get_by_index)(index, &mut handle) };
        if code == 0 {
            Ok(Device(handle))
        } else {
            Err(code)
        }
    }

    pub fn device_by_uuid(&self, uuid: &CStr) -> std::result::Result<Device, c_int> {
        let mut handle: *mut c_void = std::ptr::null_mut();
        // SAFETY: `uuid` is NUL-terminated and `handle` is a valid output pointer.
        let code = unsafe { (self.get_by_uuid)(uuid.as_ptr(), &mut handle) };
        if code == 0 {
            Ok(Device(handle))
        } else {
            Err(code)
        }
    }

    pub fn device_by_pci_bus_id(&self, bus_id: &CStr) -> std::result::Result<Device, c_int> {
        let mut handle: *mut c_void = std::ptr::null_mut();
        // SAFETY: `bus_id` is NUL-terminated and `handle` is a valid output pointer.
        let code = unsafe { (self.get_by_pci)(bus_id.as_ptr(), &mut handle) };
        if code == 0 {
            Ok(Device(handle))
        } else {
            Err(code)
        }
    }

    pub fn device_index(&self, device: Device) -> Option<std::result::Result<u32, c_int>> {
        let query = self.get_index?;
        let mut index: c_uint = 0;
        // SAFETY: `device` is an active NVML handle and `index` is valid.
        let code = unsafe { query(device.0, &mut index) };
        Some(if code == 0 { Ok(index) } else { Err(code) })
    }

    pub fn device_name(&self, device: Device) -> std::result::Result<String, c_int> {
        let mut buffer = [0 as c_char; 256];
        // SAFETY: `buffer` has length 256 and NVML writes a NUL-terminated name.
        let code = unsafe { (self.get_name)(device.0, buffer.as_mut_ptr(), buffer.len() as c_uint) };
        if code == 0 {
            Ok(text_from_c_chars(&buffer))
        } else {
            Err(code)
        }
    }

    pub fn device_uuid(&self, device: Device) -> std::result::Result<String, c_int> {
        let mut buffer = [0 as c_char; 96];
        // SAFETY: `buffer` has length 96 and NVML writes a NUL-terminated UUID.
        let code = unsafe { (self.get_uuid)(device.0, buffer.as_mut_ptr(), buffer.len() as c_uint) };
        if code == 0 {
            Ok(text_from_c_chars(&buffer))
        } else {
            Err(code)
        }
    }

    pub fn device_memory_info(&self, device: Device) -> std::result::Result<Memory, c_int> {
        let mut memory = Memory::default();
        // SAFETY: `Memory` matches `nvmlMemory_t` layout and is valid for writing.
        let code = unsafe { (self.get_memory)(device.0, &mut memory) };
        if code == 0 { Ok(memory) } else { Err(code) }
    }

    pub fn device_pci_info(&self, device: Device) -> std::result::Result<PciInfo, c_int> {
        // SAFETY: `PciInfo` is a `#[repr(C)]` POD struct; zeroed bytes are valid.
        let mut pci: PciInfo = unsafe { std::mem::zeroed() };
        // SAFETY: `PciInfo` matches `nvmlPciInfo_t` layout for `nvmlDeviceGetPciInfo_v3`.
        let code = unsafe { (self.get_pci)(device.0, &mut pci) };
        if code == 0 { Ok(pci) } else { Err(code) }
    }

    pub fn device_cuda_compute_capability(
        &self,
        device: Device,
    ) -> Option<std::result::Result<(i32, i32), c_int>> {
        let query = self.get_capability?;
        let (mut major, mut minor) = (0 as c_int, 0 as c_int);
        // SAFETY: Output pointers are valid for the duration of the call.
        let code = unsafe { query(device.0, &mut major, &mut minor) };
        Some(if code == 0 {
            Ok((major, minor))
        } else {
            Err(code)
        })
    }

    pub fn device_utilization_rates(
        &self,
        device: Device,
    ) -> std::result::Result<Utilization, c_int> {
        let Some(query) = self.get_utilization else {
            return Err(NOT_SUPPORTED);
        };
        let mut rates = Utilization::default();
        // SAFETY: `Utilization` matches `nvmlUtilization_t` layout.
        let code = unsafe { query(device.0, &mut rates) };
        if code == 0 { Ok(rates) } else { Err(code) }
    }

    pub fn device_temperature(
        &self,
        device: Device,
        sensor: c_uint,
    ) -> std::result::Result<u32, c_int> {
        let Some(query) = self.get_temperature else {
            return Err(NOT_SUPPORTED);
        };
        let mut value: c_uint = 0;
        // SAFETY: Output pointer is valid for the duration of the call.
        let code = unsafe { query(device.0, sensor, &mut value) };
        if code == 0 { Ok(value) } else { Err(code) }
    }

    pub fn device_clock_info(
        &self,
        device: Device,
        clock_type: c_uint,
    ) -> std::result::Result<u32, c_int> {
        let Some(query) = self.get_clock else {
            return Err(NOT_SUPPORTED);
        };
        let mut value: c_uint = 0;
        // SAFETY: Output pointer is valid for the duration of the call.
        let code = unsafe { query(device.0, clock_type, &mut value) };
        if code == 0 { Ok(value) } else { Err(code) }
    }

    pub fn device_p2p_status(
        &self,
        device1: Device,
        device2: Device,
        p2p_index: c_uint,
    ) -> Option<std::result::Result<c_uint, c_int>> {
        let query = self.get_p2p?;
        let mut status: c_uint = 0;
        // SAFETY: Output pointer is valid for the duration of the call.
        let code = unsafe { query(device1.0, device2.0, p2p_index, &mut status) };
        Some(if code == 0 { Ok(status) } else { Err(code) })
    }

    /// Enforced power management limit rounded to whole watts (`nvmlDeviceGetEnforcedPowerLimit`,
    /// falling back to `nvmlDeviceGetPowerManagementLimit`, both reported by NVML in milliwatts).
    /// Returns `None` if neither symbol is present.
    pub fn device_enforced_power_limit_watts(
        &self,
        device: Device,
    ) -> Option<std::result::Result<u32, c_int>> {
        let mut last_err = None;
        for query in [self.get_enforced_power_limit, self.get_power_management_limit]
            .into_iter()
            .flatten()
        {
            let mut milliwatts: c_uint = 0;
            // SAFETY: `device` is an active NVML handle and `milliwatts` is a valid output pointer.
            let code = unsafe { query(device.0, &mut milliwatts) };
            if code == 0 {
                return Some(Ok((milliwatts.saturating_add(500)) / 1000));
            }
            last_err = Some(code);
        }
        last_err.map(Err)
    }
}

fn text_from_c_chars(buffer: &[c_char]) -> String {
    // SAFETY: Reinterpreting `c_char` bytes as `u8` for bounded NUL search.
    let bytes: &[u8] =
        unsafe { std::slice::from_raw_parts(buffer.as_ptr().cast::<u8>(), buffer.len()) };
    let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
    String::from_utf8_lossy(&bytes[..end]).into_owned()
}
