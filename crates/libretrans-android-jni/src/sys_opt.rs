use std::ffi::{c_char, c_int, c_long, c_void, CString};
use std::fs;
use std::ptr;
use std::sync::OnceLock;
use std::thread;
use std::time::Instant;

#[cfg(target_os = "android")]
const RTLD_NOW: c_int = 2;
#[cfg(target_os = "android")]
const RTLD_LOCAL: c_int = 0;
#[cfg(target_os = "android")]
const PROT_READ: c_int = 1;
#[cfg(target_os = "android")]
const MAP_PRIVATE: c_int = 2;
#[cfg(target_os = "android")]
const MADV_WILLNEED: c_int = 3;
#[cfg(all(unix, not(target_os = "android")))]
const PROT_READ: c_int = 1;
#[cfg(all(unix, not(target_os = "android")))]
const MAP_PRIVATE: c_int = 2;
#[cfg(all(unix, not(target_os = "android")))]
const MADV_WILLNEED: c_int = 3;
#[cfg(unix)]
const O_RDONLY: c_int = 0;

#[cfg(target_os = "android")]
extern "C" {
    fn dlopen(filename: *const c_char, flag: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
}

#[cfg(unix)]
extern "C" {
    fn open(path: *const c_char, oflag: c_int, ...) -> c_int;
    fn close(fd: c_int) -> c_int;
    fn lseek(fd: c_int, offset: c_long, whence: c_int) -> c_long;
    fn mmap(
        addr: *mut c_void,
        length: usize,
        prot: c_int,
        flags: c_int,
        fd: c_int,
        offset: c_long,
    ) -> *mut c_void;
    fn munmap(addr: *mut c_void, length: usize) -> c_int;
    fn madvise(addr: *mut c_void, length: usize, advice: c_int) -> c_int;
    fn sysconf(name: c_int) -> c_long;
    fn syscall(num: c_long, ...) -> c_long;
}

#[cfg(any(target_os = "linux", target_os = "android"))]
extern "C" {
    fn sched_setaffinity(pid: c_int, cpusetsize: usize, mask: *const usize) -> c_int;
}

#[cfg(all(any(target_os = "linux", target_os = "android"), target_arch = "aarch64"))]
const SYS_GETTID: c_long = 178;
#[cfg(all(any(target_os = "linux", target_os = "android"), target_arch = "x86_64"))]
const SYS_GETTID: c_long = 186;
#[cfg(all(any(target_os = "linux", target_os = "android"), target_arch = "arm"))]
const SYS_GETTID: c_long = 224;
#[cfg(all(any(target_os = "linux", target_os = "android"), not(any(target_arch = "aarch64", target_arch = "x86_64", target_arch = "arm"))))]
const SYS_GETTID: c_long = 178;

#[cfg(target_os = "android")]
const SC_PAGESIZE: c_int = 39;
#[cfg(all(unix, not(target_os = "android")))]
const SC_PAGESIZE: c_int = 30;
#[cfg(unix)]
const SEEK_END: c_int = 2;

#[derive(Copy, Clone, Debug)]
pub struct CpuTopologyMasks {
    pub all_mask: u64,
    pub little_mask: u64,
    pub fast_mask: u64,
    pub split_4t_mask: u64,
    pub part_a_mask: u64,
    pub part_b_mask: u64,
    pub fast_count: usize,
}

static TOPOLOGY: OnceLock<CpuTopologyMasks> = OnceLock::new();

fn detect_topology() -> CpuTopologyMasks {
    let mut freqs: Vec<(usize, u64)> = Vec::new();
    for cpu in 0..32usize {
        let p = format!("/sys/devices/system/cpu/cpu{cpu}/cpufreq/cpuinfo_max_freq");
        if let Ok(s) = fs::read_to_string(&p) {
            if let Ok(khz) = s.trim().parse::<u64>() {
                freqs.push((cpu, khz));
            }
        }
    }
    if freqs.len() < 4 {
        let n = thread::available_parallelism().map(|v| v.get()).unwrap_or(8).min(32);
        let all = if n >= 64 { u64::MAX } else { (1u64 << n) - 1 };
        return CpuTopologyMasks {
            all_mask: all,
            little_mask: all,
            fast_mask: all,
            split_4t_mask: all,
            part_a_mask: all,
            part_b_mask: all,
            fast_count: n,
        };
    }

    let mut all_mask = 0u64;
    let mut min_freq = u64::MAX;
    let mut max_freq = 0u64;
    for &(cpu, f) in &freqs {
        all_mask |= 1u64 << cpu;
        if f < min_freq {
            min_freq = f;
        }
        if f > max_freq {
            max_freq = f;
        }
    }

    let mut little = Vec::new();
    let mut fast = Vec::new();
    for &(cpu, f) in &freqs {
        if max_freq > min_freq + 200_000 && f <= min_freq + 100_000 {
            little.push((cpu, f));
        } else {
            fast.push((cpu, f));
        }
    }
    if fast.is_empty() {
        fast = freqs.clone();
        little.clear();
    }
    fast.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| b.0.cmp(&a.0)));

    let little_mask = if little.is_empty() {
        all_mask
    } else {
        little.iter().fold(0u64, |acc, &(c, _)| acc | (1u64 << c))
    };
    let fast_mask = fast.iter().fold(0u64, |acc, &(c, _)| acc | (1u64 << c));

    let split_4t_mask = if fast.len() >= 6 {
        (1u64 << fast[0].0)
            | (1u64 << fast[1].0)
            | (1u64 << fast[fast.len() - 2].0)
            | (1u64 << fast[fast.len() - 1].0)
    } else {
        fast.iter().take(4).fold(0u64, |acc, &(c, _)| acc | (1u64 << c))
    };

    let (part_a_mask, part_b_mask) = if fast.len() >= 6 {
        let a = (1u64 << fast[0].0) | (1u64 << fast[1].0);
        let b = fast[2..].iter().fold(0u64, |acc, &(c, _)| acc | (1u64 << c));
        (a, b)
    } else if fast.len() >= 2 {
        let half = fast.len() / 2;
        let a = fast[..half].iter().fold(0u64, |acc, &(c, _)| acc | (1u64 << c));
        let b = fast[half..].iter().fold(0u64, |acc, &(c, _)| acc | (1u64 << c));
        (a, b)
    } else {
        (fast_mask, fast_mask)
    };

    CpuTopologyMasks {
        all_mask,
        little_mask,
        fast_mask,
        split_4t_mask,
        part_a_mask,
        part_b_mask,
        fast_count: fast.len(),
    }
}

pub fn topology() -> CpuTopologyMasks {
    *TOPOLOGY.get_or_init(detect_topology)
}

#[cfg(any(target_os = "linux", target_os = "android"))]
pub fn pin_current_thread_mask(mask: u64) -> bool {
    if mask == 0 {
        return false;
    }
    let mut set = [0usize; 16];
    for cpu in 0..64usize {
        if (mask & (1u64 << cpu)) != 0 {
            let word = cpu / (usize::BITS as usize);
            let bit = cpu % (usize::BITS as usize);
            if word < set.len() {
                set[word] |= 1usize << bit;
            }
        }
    }
    unsafe { sched_setaffinity(0, std::mem::size_of_val(&set), set.as_ptr()) == 0 }
}

#[cfg(not(any(target_os = "linux", target_os = "android")))]
pub fn pin_current_thread_mask(_mask: u64) -> bool {
    false
}

pub fn pin_current_thread_role(role: i32) -> bool {
    let t = topology();
    let mask = match role {
        0 => t.little_mask,
        1 => t.fast_mask,
        2 => t.split_4t_mask,
        3 => t.part_a_mask,
        4 => t.part_b_mask,
        _ => t.all_mask,
    };
    pin_current_thread_mask(mask)
}

#[cfg(unix)]
pub fn prefault_file_parallel(path: &str, num_threads: usize) -> i64 {
    let t0 = Instant::now();
    let Ok(c_path) = CString::new(path) else {
        return -1;
    };
    let fd = unsafe { open(c_path.as_ptr(), O_RDONLY) };
    if fd < 0 {
        return -1;
    }
    let len_raw = unsafe { lseek(fd, 0, SEEK_END) };
    if len_raw <= 0 {
        unsafe { close(fd) };
        return 0;
    }
    let len = len_raw as usize;
    let ptr = unsafe { mmap(ptr::null_mut(), len, PROT_READ, MAP_PRIVATE, fd, 0) };
    unsafe { close(fd) };
    if ptr.is_null() || (ptr as isize) == -1 {
        return -1;
    }
    unsafe {
        madvise(ptr, len, MADV_WILLNEED);
    }
    let page = unsafe { sysconf(SC_PAGESIZE) }.max(4096) as usize;
    let n_threads = num_threads.clamp(1, 6).min((len / (page * 16)).max(1));
    let base_addr = ptr as usize;
    let fast_mask = topology().fast_mask;

    if n_threads <= 1 {
        let mut acc = 0u8;
        let mut off = 0usize;
        while off < len {
            acc ^= unsafe { ptr::read_volatile((base_addr + off) as *const u8) };
            off += page;
        }
        std::hint::black_box(acc);
    } else {
        let chunk = (len + n_threads - 1) / n_threads;
        let mut handles = Vec::with_capacity(n_threads);
        for tid in 0..n_threads {
            let start = tid * chunk;
            let end = ((tid + 1) * chunk).min(len);
            if start >= end {
                continue;
            }
            handles.push(thread::spawn(move || {
                pin_current_thread_mask(fast_mask);
                let mut acc = 0u8;
                let mut off = start;
                while off < end {
                    acc ^= unsafe { ptr::read_volatile((base_addr + off) as *const u8) };
                    off += page;
                }
                std::hint::black_box(acc);
            }));
        }
        for h in handles {
            let _ = h.join();
        }
    }
    unsafe {
        munmap(ptr, len);
    }
    t0.elapsed().as_millis() as i64
}

#[cfg(not(unix))]
pub fn prefault_file_parallel(_path: &str, _num_threads: usize) -> i64 {
    0
}

#[cfg(target_os = "android")]
type FnGetManager = unsafe extern "C" fn() -> *mut c_void;
type FnCreateSession = unsafe extern "C" fn(
    manager: *mut c_void,
    thread_ids: *const i32,
    size: usize,
    initial_target_work_duration_nanos: i64,
) -> *mut c_void;
type FnReportActual = unsafe extern "C" fn(session: *mut c_void, actual_duration_nanos: i64) -> c_int;
type FnUpdateTarget = unsafe extern "C" fn(session: *mut c_void, target_duration_nanos: i64) -> c_int;
type FnSetPowerEff = unsafe extern "C" fn(session: *mut c_void, enabled: bool) -> c_int;
type FnNotifyReset = unsafe extern "C" fn(
    session: *mut c_void,
    cpu: bool,
    gpu: bool,
    debug_name: *const c_char,
) -> c_int;
type FnCloseSession = unsafe extern "C" fn(session: *mut c_void);

struct AdpfApi {
    _handle: *mut c_void,
    manager: *mut c_void,
    create_session: FnCreateSession,
    report_actual: FnReportActual,
    update_target: Option<FnUpdateTarget>,
    set_power_eff: Option<FnSetPowerEff>,
    notify_reset: Option<FnNotifyReset>,
    close_session: FnCloseSession,
}

unsafe impl Send for AdpfApi {}
unsafe impl Sync for AdpfApi {}

static ADPF_ONCE: OnceLock<Option<AdpfApi>> = OnceLock::new();

#[cfg(target_os = "android")]
unsafe fn load_sym<T>(handle: *mut c_void, name: &[u8]) -> Option<T> {
    let p = dlsym(handle, name.as_ptr() as *const c_char);
    if p.is_null() {
        None
    } else {
        Some(std::mem::transmute_copy(&p))
    }
}

#[cfg(target_os = "android")]
fn init_adpf() -> Option<AdpfApi> {
    let c_lib = CString::new("libandroid.so").ok()?;
    let handle = unsafe { dlopen(c_lib.as_ptr(), RTLD_NOW | RTLD_LOCAL) };
    if handle.is_null() {
        return None;
    }
    unsafe {
        let get_mgr = load_sym::<FnGetManager>(handle, b"APerformanceHint_getManager\0")?;
        let create_session =
            load_sym::<FnCreateSession>(handle, b"APerformanceHint_createSession\0")?;
        let report_actual =
            load_sym::<FnReportActual>(handle, b"APerformanceHint_reportActualWorkDuration\0")?;
        let close_session =
            load_sym::<FnCloseSession>(handle, b"APerformanceHint_closeSession\0")?;
        let update_target =
            load_sym::<FnUpdateTarget>(handle, b"APerformanceHint_updateTargetWorkDuration\0");
        let set_power_eff =
            load_sym::<FnSetPowerEff>(handle, b"APerformanceHint_setPreferPowerEfficiency\0");
        let notify_reset =
            load_sym::<FnNotifyReset>(handle, b"APerformanceHint_notifyWorkloadReset\0");
        let manager = get_mgr();
        if manager.is_null() {
            return None;
        }
        Some(AdpfApi {
            _handle: handle,
            manager,
            create_session,
            report_actual,
            update_target,
            set_power_eff,
            notify_reset,
            close_session,
        })
    }
}

#[cfg(not(target_os = "android"))]
fn init_adpf() -> Option<AdpfApi> {
    None
}

fn adpf_api() -> Option<&'static AdpfApi> {
    ADPF_ONCE.get_or_init(init_adpf).as_ref()
}

#[cfg(any(target_os = "linux", target_os = "android"))]
fn current_tid() -> i32 {
    unsafe { syscall(SYS_GETTID) as i32 }
}

#[cfg(not(any(target_os = "linux", target_os = "android")))]
fn current_tid() -> i32 {
    0
}

struct ThreadAdpfSession {
    session: *mut c_void,
    target_ns: i64,
    last_burst_end: Instant,
}

impl Drop for ThreadAdpfSession {
    fn drop(&mut self) {
        if !self.session.is_null() {
            if let Some(api) = adpf_api() {
                unsafe { (api.close_session)(self.session) };
            }
            self.session = ptr::null_mut();
        }
    }
}

thread_local! {
    static TLS_ADPF: std::cell::RefCell<Option<ThreadAdpfSession>> = const { std::cell::RefCell::new(None) };
}

pub fn adpf_begin_burst(target_ms: i32) -> i64 {
    let target_ns = (target_ms.clamp(1, 500) as i64) * 1_000_000;
    if let Some(api) = adpf_api() {
        TLS_ADPF.with(|cell| {
            let mut slot = cell.borrow_mut();
            if slot.is_none() {
                let tid = current_tid();
                if tid > 0 {
                    let tids = [tid];
                    let sess = unsafe { (api.create_session)(api.manager, tids.as_ptr(), 1, target_ns) };
                    if !sess.is_null() {
                        if let Some(set_pe) = api.set_power_eff {
                            unsafe { set_pe(sess, false) };
                        }
                        *slot = Some(ThreadAdpfSession {
                            session: sess,
                            target_ns,
                            last_burst_end: Instant::now(),
                        });
                    }
                }
            }
            if let Some(st) = slot.as_mut() {
                if st.target_ns != target_ns {
                    if let Some(upd) = api.update_target {
                        unsafe { upd(st.session, target_ns) };
                    }
                    st.target_ns = target_ns;
                }
                if st.last_burst_end.elapsed().as_millis() >= 80 {
                    if let Some(reset) = api.notify_reset {
                        let tag = b"libretrans_burst\0";
                        unsafe { reset(st.session, true, false, tag.as_ptr() as *const c_char) };
                    }
                }
            }
        });
    }
    monotonic_now_ns()
}

pub fn adpf_end_burst(start_ns: i64) {
    let elapsed_ns = (monotonic_now_ns() - start_ns).clamp(100_000, 10_000_000_000);
    if let Some(api) = adpf_api() {
        TLS_ADPF.with(|cell| {
            if let Some(st) = cell.borrow_mut().as_mut() {
                unsafe { (api.report_actual)(st.session, elapsed_ns) };
                st.last_burst_end = Instant::now();
            }
        });
    }
}

fn monotonic_now_ns() -> i64 {
    static EPOCH: OnceLock<Instant> = OnceLock::new();
    let origin = EPOCH.get_or_init(Instant::now);
    origin.elapsed().as_nanos() as i64
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn topology_and_adpf_safe_on_host() {
        let t = topology();
        assert_ne!(t.all_mask, 0);
        assert_ne!(t.fast_mask, 0);
        assert!(t.fast_count >= 1);
        let t0 = adpf_begin_burst(10);
        adpf_end_burst(t0);
        let tmp = "/tmp/libretrans_prefault_test.bin";
        let _ = fs::write(tmp, vec![7u8; 65536]);
        let ms = prefault_file_parallel(tmp, 2);
        let _ = fs::remove_file(tmp);
        assert!(ms >= 0);
    }
}
