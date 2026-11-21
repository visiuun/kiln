//! Child processes: hidden windows, streamed output, and a kill-on-close job
//! object so nothing keeps training on the GPU after kiln exits.

use std::io::Read;
use std::os::windows::io::AsRawHandle;
use std::os::windows::process::CommandExt;
use std::path::Path;
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::mpsc::{Sender, channel};
use std::sync::{Arc, OnceLock};

use windows_sys::Win32::Foundation::HANDLE;
use windows_sys::Win32::System::JobObjects::{
    AssignProcessToJobObject, CreateJobObjectW, JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE, JOBOBJECT_EXTENDED_LIMIT_INFORMATION,
    JobObjectExtendedLimitInformation, SetInformationJobObject,
};

const CREATE_NO_WINDOW: u32 = 0x0800_0000;

struct Job(HANDLE);
unsafe impl Send for Job {}
unsafe impl Sync for Job {}

fn job() -> HANDLE {
    static JOB: OnceLock<Job> = OnceLock::new();
    JOB.get_or_init(|| unsafe {
        let h = CreateJobObjectW(std::ptr::null(), std::ptr::null());
        let mut info: JOBOBJECT_EXTENDED_LIMIT_INFORMATION = std::mem::zeroed();
        info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
        SetInformationJobObject(
            h,
            JobObjectExtendedLimitInformation,
            &info as *const _ as _,
            std::mem::size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>() as u32,
        );
        Job(h)
    })
    .0
}

/// Shared cancel flag plus the PID of whatever is running, so Stop can kill it.
#[derive(Clone, Default)]
pub struct Cancel {
    flag: Arc<AtomicBool>,
    pid: Arc<AtomicU32>,
}

impl Cancel {
    pub fn cancelled(&self) -> bool {
        self.flag.load(Ordering::SeqCst)
    }
    pub fn cancel(&self) {
        self.flag.store(true, Ordering::SeqCst);
        let pid = self.pid.load(Ordering::SeqCst);
        if pid != 0 {
            kill_tree(pid);
        }
    }
}

pub fn kill_tree(pid: u32) {
    let _ = Command::new("taskkill")
        .args(["/PID", &pid.to_string(), "/T", "/F"])
        .creation_flags(CREATE_NO_WINDOW)
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status();
}

pub fn command(program: &Path) -> Command {
    let mut c = Command::new(program);
    c.creation_flags(CREATE_NO_WINDOW)
        .env("PYTHONUNBUFFERED", "1")
        .env("PYTHONIOENCODING", "utf-8")
        .env("PYTHONNOUSERSITE", "1")
        .env("HF_HOME", crate::paths::hf_home())
        .env("HF_HUB_DISABLE_TELEMETRY", "1")
        .env("TF_CPP_MIN_LOG_LEVEL", "3");
    c
}

fn reader(mut r: impl Read + Send + 'static, tx: Sender<String>) -> std::thread::JoinHandle<()> {
    std::thread::spawn(move || {
        let mut buf = [0u8; 8192];
        let mut line = Vec::new();
        loop {
            let n = match r.read(&mut buf) {
                Ok(0) | Err(_) => break,
                Ok(n) => n,
            };
            for &b in &buf[..n] {
                if b == b'\n' || b == b'\r' {
                    if !line.is_empty() {
                        let _ = tx.send(String::from_utf8_lossy(&line).trim_end().to_string());
                        line.clear();
                    }
                } else {
                    line.push(b);
                }
            }
        }
        if !line.is_empty() {
            let _ = tx.send(String::from_utf8_lossy(&line).to_string());
        }
    })
}

/// Runs `cmd`, handing every output line (stdout and stderr, `\r` progress
/// updates included) to `on_line`. Returns the exit code, or `None` if cancelled.
pub fn run(mut cmd: Command, cancel: &Cancel, mut on_line: impl FnMut(&str)) -> std::io::Result<Option<i32>> {
    if cancel.cancelled() {
        return Ok(None);
    }
    cmd.stdout(Stdio::piped()).stderr(Stdio::piped()).stdin(Stdio::null());
    let mut child: Child = cmd.spawn()?;
    unsafe {
        AssignProcessToJobObject(job(), child.as_raw_handle() as HANDLE);
    }
    cancel.pid.store(child.id(), Ordering::SeqCst);
    if cancel.cancelled() {
        kill_tree(child.id());
    }
    let (tx, rx) = channel();
    let a = reader(child.stdout.take().unwrap(), tx.clone());
    let b = reader(child.stderr.take().unwrap(), tx);
    for line in rx {
        on_line(&line);
    }
    let _ = (a.join(), b.join());
    let status = child.wait()?;
    cancel.pid.store(0, Ordering::SeqCst);
    if cancel.cancelled() {
        return Ok(None);
    }
    Ok(Some(status.code().unwrap_or(-1)))
}
