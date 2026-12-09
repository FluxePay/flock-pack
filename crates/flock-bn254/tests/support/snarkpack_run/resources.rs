//! One systemd service per existing test child. The controller stays outside it.
use super::save_json;
use flock_bn254::snarkpack::circuit::resource::ResourceMonitor;
use std::{
    env,
    fs::{self, OpenOptions},
    path::Path,
    process::Command,
    time::{Duration, Instant},
};

type Result<T> = std::result::Result<T, String>;
fn required(key: &str) -> Result<String> {
    env::var(key).map_err(|_| format!("missing {key}"))
}
fn number(key: &str) -> Result<u64> {
    required(key)?.parse().map_err(|_| format!("invalid {key}"))
}
fn property(unit: &str, key: &str) -> Result<String> {
    let out = Command::new("systemctl")
        .args(["show", unit, "--property", key, "--value"])
        .output()
        .map_err(|e| e.to_string())?;
    if !out.status.success() {
        return Err(format!(
            "systemctl {key}: {}",
            String::from_utf8_lossy(&out.stderr)
        ));
    }
    Ok(String::from_utf8(out.stdout)
        .map_err(|_| "invalid systemctl output")?
        .trim()
        .to_owned())
}
struct Service(String, std::cell::Cell<bool>);
impl Service {
    fn stop(&self) -> Result<()> {
        if self.1.get() {
            return Ok(());
        }
        let group = property(&self.0, "ControlGroup")?;
        let status = Command::new("systemctl")
            .args(["stop", &self.0])
            .status()
            .map_err(|e| e.to_string())?;
        if !status.success() {
            return Err("service cleanup failed".into());
        }
        if !group.is_empty() {
            let events = fs::read_to_string(format!("/sys/fs/cgroup{group}/cgroup.events"));
            match events {
                Ok(v) if v.lines().any(|v| v == "populated 0") => (),
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => (),
                _ => return Err("service descendants remain or accounting unreadable".into()),
            }
        }
        self.1.set(true);
        Ok(())
    }
}
impl Drop for Service {
    fn drop(&mut self) {
        let _ = self.stop();
    }
}

/// Return true only after clean controls, zero child status and verified cleanup.
/// The shell remains idle after child exit so the parent can read final counters.
pub fn run(exe: &Path, test: &str, out: &Path, extra: &[(&str, String)]) -> Result<bool> {
    let controller = required("SP_CONTROLLER_UNIT")?;
    if !controller.ends_with(".service")
        || !controller
            .bytes()
            .all(|c| c.is_ascii_alphanumeric() || b"-_.".contains(&c))
    {
        return Err("invalid controller service".into());
    }
    let controller_group = property(&controller, "ControlGroup")?;
    let own_group = fs::read_to_string("/proc/self/cgroup").map_err(|e| e.to_string())?;
    if controller_group.is_empty()
        || !own_group
            .lines()
            .any(|v| v == format!("0::{controller_group}"))
        || property(&controller, "ActiveState")? != "active"
    {
        return Err("controller must run inside its own active system service".into());
    }
    let cap = number("SP_MEMORY_MAX_BYTES")?;
    let seconds = number("SP_CHILD_TIMEOUT_SECONDS")?;
    let uid = number("SP_WORKER_UID")?;
    let gid = number("SP_WORKER_GID")?;
    if cap == 0
        || seconds == 0
        || seconds > 86400
        || uid == 0
        || uid > u32::MAX as u64
        || gid > u32::MAX as u64
    {
        return Err("invalid finite service controls".into());
    }
    let host_runtime = property(&controller, "RuntimeMaxUSec")?;
    if host_runtime.is_empty() || host_runtime == "infinity" || host_runtime == "0" {
        return Err("finite whole-host controller deadline required".into());
    }
    let suffix = extra
        .iter()
        .find(|(key, _)| *key == "SP_TRUST_ATTACK")
        .map(|(_, v)| v.as_str())
        .unwrap_or("");
    let tag = format!("{test}{suffix}");
    if !tag.bytes().all(|v| v.is_ascii_alphanumeric() || v == b'_') {
        return Err("invalid child name".into());
    }
    let hold = out.join(format!("resource-{tag}"));
    fs::create_dir(&hold).map_err(|e| e.to_string())?;
    let log_path = out.join(format!("{tag}.log"));
    let _log = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&log_path)
        .map_err(|e| e.to_string())?;
    // Only freshly owned output directories change ownership; source and trust files do not.
    let owner = format!("{uid}:{gid}");
    if !Command::new("chown")
        .arg(&owner)
        .arg(out)
        .arg(&hold)
        .status()
        .map_err(|e| e.to_string())?
        .success()
    {
        return Err("cannot assign worker output ownership".into());
    }
    let workers = match env::var("RAYON_NUM_THREADS") {
        Ok(v) => v
            .parse::<u64>()
            .ok()
            .filter(|&n| n > 0)
            .ok_or("invalid RAYON_NUM_THREADS")?,
        Err(env::VarError::NotPresent) => std::thread::available_parallelism()
            .map(|n| n.get() as u64)
            .unwrap_or(1),
        Err(_) => return Err("invalid RAYON_NUM_THREADS".into()),
    };
    let tasks_max = workers.saturating_add(64).max(128);
    let unit = format!("flock-sp-{}-{}", std::process::id(), tag.replace('_', "-"));
    let service = Service(format!("{unit}.service"), std::cell::Cell::new(false));
    let mut cmd = Command::new("systemd-run");
    // Complete the exec start job before sampling worker credentials. The idle
    // wrapper stays alive for final accounting, so do not wait for service exit.
    cmd.args(["--quiet", "--service-type=exec", "--unit", &unit]);
    for p in [
        format!("User={uid}"),
        format!("Group={gid}"),
        "SupplementaryGroups=".into(),
        format!("StandardOutput=append:{}", log_path.display()),
        "StandardError=inherit".into(),
        "CapabilityBoundingSet=".into(),
        "AmbientCapabilities=".into(),
        "NoNewPrivileges=yes".into(),
        "ProtectControlGroups=yes".into(),
        "MemoryPressureWatch=off".into(),
        "RestrictNamespaces=yes".into(),
        "RestrictSUIDSGID=yes".into(),
        "MemoryAccounting=yes".into(),
        format!("MemoryMax={cap}"),
        "MemoryHigh=infinity".into(),
        "MemorySwapMax=0".into(),
        "OOMPolicy=kill".into(),
        format!("TasksMax={tasks_max}"),
        "LimitAS=infinity".into(),
        "LimitDATA=infinity".into(),
        "LimitCORE=0".into(),
        "OOMScoreAdjust=0".into(),
        "KillMode=control-group".into(),
        "TimeoutStopSec=10s".into(),
        "SendSIGKILL=yes".into(),
        format!("RuntimeMaxSec={seconds}s"),
        format!("BindsTo={controller}"),
        format!("After={controller}"),
    ] {
        cmd.arg("--property").arg(p);
    }
    for key in [
        "RAYON_NUM_THREADS",
        "SP_SRS_PATH",
        "SP_PIN_PATH",
        "SP_MAX_PROOF_BYTES",
        "FLOCK_NO_GRIND",
    ] {
        if let Some(value) = env::var_os(key) {
            cmd.arg("--setenv").arg(format!(
                "{key}={}",
                value.to_str().ok_or("non-UTF8 environment")?
            ));
        }
    }
    cmd.arg("--setenv")
        .arg(format!("SP_ARTIFACT_DIR={}", out.display()));
    for (key, value) in extra {
        cmd.arg("--setenv").arg(format!("{key}={value}"));
    }
    // Positional arguments preserve literal paths; no interpolation into shell code.
    cmd.args(["/bin/sh", "-c", r#"hold=$1; shift; "$@"; result=$?; (set -C; printf '%s\n' "$result" > "$hold/exit"); exec /bin/sleep infinity"#, "sh"])
        .arg(&hold).arg(exe).args(["--exact", test, "--include-ignored", "--nocapture", "--test-threads=1"]);
    let started = Instant::now();
    if !cmd.status().map_err(|e| e.to_string())?.success() {
        return Err("systemd service launch failed".into());
    }
    let mut monitor = None;
    let mut result = (|| -> Result<bool> {
        let pid = loop {
            let pid = property(&service.0, "MainPID")?.parse::<u32>().unwrap_or(0);
            if pid != 0 {
                break pid;
            }
            if started.elapsed() > Duration::from_secs(10) {
                return Err("service startup timeout".into());
            }
            std::thread::sleep(Duration::from_millis(100));
        };
        monitor = Some(ResourceMonitor::for_pid(pid)?);
        let monitor = monitor.as_ref().unwrap();
        if monitor.cap_bytes() != cap {
            return Err("configured worker cap mismatch".into());
        }
        let mut peak = 0;
        let mut samples = 0;
        loop {
            let (charge, available) = monitor.sample()?;
            peak = peak.max(charge);
            samples += 1;
            if hold.join("exit").exists() {
                let exit: i32 = fs::read_to_string(hold.join("exit"))
                    .map_err(|e| e.to_string())?
                    .trim()
                    .parse()
                    .map_err(|_| "invalid child exit evidence")?;
                save_json(
                    &hold.join("controls.json"),
                    &serde_json::json!({"cap_bytes":cap,
                    "sampled_peak_bytes":peak,"external_available_bytes":available,"samples":samples,
                    "clean_controls":true,"child_exit":exit,"cgroup":monitor.group()}),
                );
                monitor.finish()?;
                return Ok(exit == 0 && property(&service.0, "Result")? == "success");
            }

            if started.elapsed() >= Duration::from_secs(seconds) {
                return Err("child deadline exceeded".into());
            }
            std::thread::sleep(Duration::from_secs(1));
        }
    })();
    let group = property(&service.0, "ControlGroup");
    let system_result = property(&service.0, "Result");
    let accounting = group.as_ref().ok().filter(|s| !s.is_empty()).map(|group| {
        let path = format!("/sys/fs/cgroup{group}");
        [
            "memory.events",
            "memory.peak",
            "memory.swap.current",
            "pids.events",
        ]
        .map(|name| (name, fs::read_to_string(format!("{path}/{name}")).ok()))
    });
    if result.as_ref().is_ok_and(|v| *v) {
        if let Err(e) = monitor
            .as_ref()
            .ok_or("missing final resource monitor".to_owned())
            .and_then(ResourceMonitor::finish)
        {
            result = Err(e);
        }
        if accounting
            .as_ref()
            .is_none_or(|a| a.iter().any(|(_, value)| value.is_none()))
        {
            result = Err("missing final parent event read".into());
        }
    }
    let cleanup = service.stop();
    save_json(
        &hold.join("result.json"),
        &serde_json::json!({"clean":result.as_ref().is_ok_and(|v| *v),
        "detail":result.as_ref().err(),"cleanup":cleanup.is_ok(),"elapsed_seconds":started.elapsed().as_secs(),
        "systemd_result":system_result.ok(),"accounting":accounting}),
    );
    cleanup?;
    result
}
