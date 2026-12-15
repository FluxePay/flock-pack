//! Linux contained attempts. A finite cap does not certify completion.
use super::wire;
pub(super) fn memory_number(text: &str) -> wire::Result<u64> {
    let text = text.trim();
    if text.is_empty() || !text.bytes().all(|b| b.is_ascii_digit()) {
        return Err("invalid memory number");
    }
    text.parse().map_err(|_| "memory number overflow")
}
pub(super) fn memory_limit(text: &str, unlimited: &str) -> wire::Result<Option<u64>> {
    if text.trim() == unlimited {
        Ok(None)
    } else {
        memory_number(text).map(Some)
    }
}
pub(super) fn memory_line<'a>(text: &'a str, prefix: &str) -> wire::Result<&'a str> {
    let mut lines = text.lines().filter_map(|line| line.strip_prefix(prefix));
    let value = lines.next().ok_or("missing memory field")?;
    if lines.next().is_some() {
        return Err("duplicate memory field");
    }
    Ok(value)
}
pub(super) fn memory_kib(text: &str, prefix: &str) -> wire::Result<u64> {
    let mut fields = memory_line(text, prefix)?.split_whitespace();
    let value = memory_number(fields.next().ok_or("missing memory size")?)?;
    if fields.next() != Some("kB") || fields.next().is_some() {
        return Err("invalid memory units");
    }
    value.checked_mul(1024).ok_or("memory size overflow")
}
pub(super) fn memory_path(path: &str) -> wire::Result<()> {
    if !path.starts_with('/')
        || path.contains("//")
        || path.contains('\0')
        || path.split('/').any(|part| part == "." || part == "..")
    {
        return Err("unsupported cgroup path");
    }
    Ok(())
}
pub(super) fn mount_path(encoded: &str) -> wire::Result<String> {
    let mut result = Vec::new();
    let mut bytes = encoded.as_bytes().iter().copied();
    while let Some(byte) = bytes.next() {
        result.push(if byte == b'\\' {
            match [bytes.next(), bytes.next(), bytes.next()] {
                [Some(b'0'), Some(b'4'), Some(b'0')] => b' ',
                [Some(b'0'), Some(b'1'), Some(b'1')] => b'\t',
                [Some(b'0'), Some(b'1'), Some(b'2')] => b'\n',
                [Some(b'1'), Some(b'3'), Some(b'4')] => b'\\',
                _ => return Err("invalid mount path escape"),
            }
        } else {
            byte
        });
    }
    let result = String::from_utf8(result).map_err(|_| "invalid mount path")?;
    memory_path(&result)?;
    Ok(result)
}
/// Resolve only a fully visible v2 memory hierarchy. A subtree-only mount
/// cannot establish the limits of hidden ancestors; v1 memory is unsupported.
pub(super) fn memory_cgroup_paths(cgroup: &str, mountinfo: &str) -> wire::Result<(String, String)> {
    let mut group = None;
    for line in cgroup.lines() {
        let fields: Vec<_> = line.splitn(3, ':').collect();
        if fields.len() != 3 {
            return Err("invalid cgroup membership");
        }
        let id = memory_number(fields[0])?;
        if fields[1].split(',').any(|c| c == "memory") {
            return Err("cgroup v1 memory accounting unsupported");
        }
        if id == 0 && fields[1].is_empty() {
            memory_path(fields[2])?;
            if group.replace(fields[2].to_owned()).is_some() {
                return Err("ambiguous cgroup membership");
            }
        } else if id == 0 || fields[1].is_empty() {
            return Err("invalid cgroup membership");
        }
    }
    let group = group.ok_or("cannot establish cgroup v2 membership")?;
    let mut mount = None;
    for line in mountinfo.lines() {
        let (left, right) = line.split_once(" - ").ok_or("invalid mount metadata")?;
        if right.split_whitespace().next() != Some("cgroup2") {
            continue;
        }
        let fields: Vec<_> = left.split_whitespace().collect();
        if fields.len() < 6 {
            return Err("invalid cgroup mount");
        }
        let root = mount_path(fields[3])?;
        let point = mount_path(fields[4])?;
        if root == "/" && mount.replace(point).is_some() {
            return Err("ambiguous cgroup root mount");
        }
    }
    Ok((mount.ok_or("cgroup ancestors not fully visible")?, group))
}

use crate::backend::Geometry;
use std::{
    collections::BTreeMap,
    fs,
    os::unix::fs::MetadataExt,
    path::{Path, PathBuf},
};

pub const HOST_RESERVE: u64 = 8 << 30;
type Result<T> = std::result::Result<T, String>;

/// The margin is outside the entire worker cap, including retained allocations.
pub fn required_headroom(cap: u64, charged: u64) -> Result<u64> {
    cap.checked_sub(charged)
        .and_then(|growth| growth.checked_add(cap.div_ceil(5)))
        .and_then(|v| v.checked_add(HOST_RESERVE))
        .ok_or_else(|| "resource reserve overflow or charge exceeds cap".into())
}

pub(super) fn counters(text: &str, required: &[&str]) -> Result<BTreeMap<String, u64>> {
    let mut values = BTreeMap::new();
    for line in text.lines() {
        let fields: Vec<_> = line.split_whitespace().collect();
        if fields.len() != 2
            || values
                .insert(fields[0].to_owned(), memory_number(fields[1])?)
                .is_some()
        {
            return Err("invalid resource counters".into());
        }
    }
    if required.iter().any(|key| !values.contains_key(*key)) {
        return Err("missing resource counter".into());
    }
    Ok(values)
}

#[derive(Debug, PartialEq, Eq)]
pub(super) struct Controls {
    pub cap: u64,
    pub tasks: u64,
    pub group: String,
    pub mount: String,
    // Every ancestor limit is immutable during an attempt.
    pub limits: Vec<(String, Option<u64>, Option<u64>, Option<u64>)>,
    pub events: Vec<BTreeMap<String, u64>>,
}
#[derive(Debug)]
pub(super) struct Reading {
    pub controls: Controls,
    pub charged: u64,
    pub available: u64,
}

pub(super) fn read_controls(
    meminfo: &str,
    cgroup: &str,
    mountinfo: &str,
    limits: &str,
    read: impl Fn(&str) -> wire::Result<Option<String>>,
) -> Result<Reading> {
    // Virtual address and data limits are not interchangeable with a charged-memory cap.
    for prefix in ["Max address space", "Max data size"] {
        let fields: Vec<_> = memory_line(limits, prefix)?.split_whitespace().collect();
        if fields != ["unlimited", "unlimited", "bytes"] {
            return Err("AS and DATA soft/hard limits must be unlimited".into());
        }
    }
    let (mount, group) = memory_cgroup_paths(cgroup, mountinfo)?;
    if group == "/" {
        return Err("finite worker cgroup required".into());
    }
    for line in mountinfo.lines() {
        let (left, right) = line.split_once(" - ").ok_or("invalid mount metadata")?;
        if right.split_whitespace().next() == Some("cgroup2") {
            let f: Vec<_> = left.split_whitespace().collect();
            if f.len() < 6 || !f[5].split(',').any(|v| v == "ro") {
                return Err("all cgroup mounts must be read-only to worker".into());
            }
        }
    }
    let get = |dir: &Path, name: &str| -> Result<String> {
        read(dir.join(name).to_str().ok_or("invalid cgroup path")?)?
            .ok_or_else(|| format!("missing cgroup {name}"))
    };
    let root = Path::new(&mount);
    let controllers = get(root, "cgroup.controllers")?;
    for controller in ["memory", "pids"] {
        if !controllers.split_whitespace().any(|v| v == controller) {
            return Err(format!("missing {controller} controller"));
        }
    }
    for name in ["memory.max", "memory.high", "memory.current"] {
        if read(root.join(name).to_str().ok_or("invalid root path")?)?.is_some() {
            return Err("cgroup namespace ancestors not fully visible".into());
        }
    }
    let leaf = root.join(group.trim_start_matches('/'));
    if get(&leaf, "cgroup.type")?.trim() != "domain" {
        return Err("worker requires domain cgroup".into());
    }
    let cap = memory_limit(&get(&leaf, "memory.max")?, "max")?
        .filter(|&v| v > 0)
        .ok_or("finite nonzero worker memory.max required")?;
    if get(&leaf, "memory.high")?.trim() != "max"
        || memory_number(&get(&leaf, "memory.swap.max")?)? != 0
        || memory_number(&get(&leaf, "memory.swap.current")?)? != 0
        || memory_number(&get(&leaf, "memory.oom.group")?)? != 1
    {
        return Err("worker requires high=max, swap=0 and group OOM".into());
    }
    memory_number(&get(&leaf, "memory.peak")?)?;
    let tasks = memory_number(&get(&leaf, "pids.max")?)?;
    let used_tasks = memory_number(&get(&leaf, "pids.current")?)?;
    if tasks == 0 || used_tasks > tasks {
        return Err("invalid finite worker task cap".into());
    }
    let mut available = memory_kib(meminfo, "MemAvailable:")?;
    if memory_number(memory_line(meminfo, "HugePages_Total:")?)? != 0
        || memory_kib(meminfo, "Hugetlb:")? != 0
    {
        return Err("configured HugeTLB unsupported".into());
    }
    let mut ancestor_limits = Vec::new();
    let mut events = Vec::new();
    for (i, ancestor) in Path::new(&group).ancestors().enumerate() {
        if ancestor == Path::new("/") {
            break;
        }
        let dir = root.join(ancestor.strip_prefix("/").map_err(|_| "invalid ancestry")?);
        let max = memory_limit(&get(&dir, "memory.max")?, "max")?;
        let high = memory_limit(&get(&dir, "memory.high")?, "max")?;
        let current = memory_number(&get(&dir, "memory.current")?)?;
        let pids = memory_limit(&get(&dir, "pids.max")?, "max")?;
        let current_pids = memory_number(&get(&dir, "pids.current")?)?;
        if i > 0 {
            for ceiling in [max, high].into_iter().flatten() {
                available = available.min(ceiling.saturating_sub(current));
            }
            if pids.is_some_and(|v| v.saturating_sub(current_pids) < tasks - used_tasks) {
                return Err("ancestor task headroom below worker growth".into());
            }
        }
        let memory = counters(
            &get(&dir, "memory.events")?,
            &["low", "high", "max", "oom", "oom_kill", "oom_group_kill"],
        )?;
        let pid_events = counters(&get(&dir, "pids.events")?, &["max"])?;
        if i == 0
            && (["high", "max", "oom", "oom_kill", "oom_group_kill"]
                .iter()
                .any(|key| memory[*key] != 0)
                || pid_events["max"] != 0)
        {
            return Err("resource pressure event invalidates worker".into());
        }
        events.extend([memory, pid_events]);
        ancestor_limits.push((dir.to_string_lossy().into_owned(), max, high, pids));
    }
    let charged = memory_number(&get(&leaf, "memory.current")?)?;
    let required = required_headroom(cap, charged)?;
    if available < required {
        return Err(format!(
            "external reserve breached: required={required}, available={available}"
        ));
    }
    Ok(Reading {
        controls: Controls {
            cap,
            tasks,
            group,
            mount,
            limits: ancestor_limits,
            events,
        },
        charged,
        available,
    })
}

fn read_optional(path: &str) -> wire::Result<Option<String>> {
    match fs::read_to_string(path) {
        Ok(v) => Ok(Some(v)),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(_) => Err("cannot read resource control"),
    }
}
fn read(path: impl AsRef<Path>) -> Result<String> {
    fs::read_to_string(path.as_ref())
        .map_err(|e| format!("cannot read {}: {e}", path.as_ref().display()))
}

#[derive(Debug, PartialEq, Eq)]
struct Identity {
    pid: u32,
    start: u64,
    uid: u64,
    gid: u64,
    nodes: Vec<(PathBuf, u64, u64)>,
}
#[derive(Debug)]
struct Snapshot {
    identity: Identity,
    reading: Reading,
}
impl Snapshot {
    fn matches(&self, now: &Self) -> Result<()> {
        if now.identity != self.identity || now.reading.controls != self.reading.controls {
            return Err("resource identity, limits or events changed".into());
        }
        Ok(())
    }
}
fn snapshot(pid: u32) -> Result<Snapshot> {
    let proc = PathBuf::from(format!("/proc/{pid}"));
    let status = read(proc.join("status"))?;
    let uids: Vec<_> = memory_line(&status, "Uid:")?
        .split_whitespace()
        .map(memory_number)
        .collect::<wire::Result<Vec<_>>>()?;
    if uids.len() != 4 || uids[0] == 0 || uids.iter().any(|v| *v != uids[0]) {
        return Err("worker must use one unprivileged UID".into());
    }
    let gids: Vec<_> = memory_line(&status, "Gid:")?
        .split_whitespace()
        .map(memory_number)
        .collect::<wire::Result<Vec<_>>>()?;
    let groups: Vec<_> = memory_line(&status, "Groups:")?
        .split_whitespace()
        .map(memory_number)
        .collect::<wire::Result<Vec<_>>>()?;
    if gids.len() != 4
        || gids[0] == 0
        || gids.iter().any(|v| *v != gids[0])
        || groups.iter().any(|v| *v != gids[0])
    {
        return Err("worker requires unprivileged GID without supplementary groups".into());
    }
    for key in ["CapInh:", "CapPrm:", "CapEff:", "CapBnd:", "CapAmb:"] {
        if u64::from_str_radix(memory_line(&status, key)?.trim(), 16)
            .map_err(|_| "invalid capabilities")?
            != 0
        {
            return Err("worker capabilities must be empty".into());
        }
    }
    if memory_number(memory_line(&status, "NoNewPrivs:")?)? != 1 {
        return Err("worker requires no_new_privs".into());
    }
    if read(proc.join("oom_score_adj"))?
        .trim()
        .parse::<i32>()
        .map_err(|_| "invalid OOM adjustment")?
        < 0
    {
        return Err("OOM-protected worker forbidden".into());
    }
    let stat = read(proc.join("stat"))?;
    let start = memory_number(
        stat.rsplit_once(") ")
            .ok_or("invalid process identity")?
            .1
            .split_whitespace()
            .nth(19)
            .ok_or("missing process start time")?,
    )?;
    let reading = read_controls(
        &read("/proc/meminfo")?,
        &read(proc.join("cgroup"))?,
        &read(proc.join("mountinfo"))?,
        &read(proc.join("limits"))?,
        read_optional,
    )?;
    let leaf =
        Path::new(&reading.controls.mount).join(reading.controls.group.trim_start_matches('/'));
    let members = read(leaf.join("cgroup.procs"))?;
    if !members.lines().any(|v| v.parse::<u32>() == Ok(pid)) {
        return Err("process not in worker cgroup".into());
    }
    let mut nodes = Vec::new();
    let root = Path::new(&reading.controls.mount);
    for dir in leaf.ancestors() {
        let meta = fs::symlink_metadata(dir).map_err(|_| "cannot stat cgroup identity")?;
        if !meta.is_dir() || meta.uid() != 0 || meta.mode() & 0o022 != 0 {
            return Err("cgroup hierarchy must be root-owned and protected".into());
        }
        nodes.push((dir.to_owned(), meta.dev(), meta.ino()));
        if dir == root {
            break;
        }
    }
    for name in [
        "memory.max",
        "memory.high",
        "memory.swap.max",
        "memory.oom.group",
        "pids.max",
        "cgroup.procs",
        "cgroup.threads",
        "cgroup.kill",
    ] {
        let meta = fs::symlink_metadata(leaf.join(name))
            .map_err(|_| "missing protected cgroup control")?;
        if meta.uid() != 0 || meta.mode() & 0o022 != 0 || !meta.is_file() {
            return Err("worker cgroup controls must be root-owned and protected".into());
        }
    }
    Ok(Snapshot {
        identity: Identity {
            pid,
            start,
            uid: uids[0],
            gid: gids[0],
            nodes,
        },
        reading,
    })
}

/// Parent-side sampler; immutable controls and counters bind the whole child run.
#[derive(Debug)]
pub struct ResourceMonitor {
    initial: Snapshot,
    directory: fs::File,
}
impl ResourceMonitor {
    pub fn for_pid(pid: u32) -> Result<Self> {
        let initial = snapshot(pid)?;
        let (path, dev, ino) = &initial.identity.nodes[0];
        let directory = fs::File::open(path).map_err(|_| "cannot open cgroup identity")?;
        let meta = directory
            .metadata()
            .map_err(|_| "cannot inspect opened cgroup")?;
        if (meta.dev(), meta.ino()) != (*dev, *ino) {
            return Err("cgroup replaced during admission".into());
        }
        Ok(Self { initial, directory })
    }
    pub fn sample(&self) -> Result<(u64, u64)> {
        let meta = self
            .directory
            .metadata()
            .map_err(|_| "opened cgroup unavailable")?;
        if (meta.dev(), meta.ino())
            != (
                self.initial.identity.nodes[0].1,
                self.initial.identity.nodes[0].2,
            )
        {
            return Err("opened cgroup identity changed".into());
        }
        let now = snapshot(self.initial.identity.pid)?;
        self.initial.matches(&now)?;
        Ok((now.reading.charged, now.reading.available))
    }
    /// Final counters remain readable while the owning service is retained.
    pub fn finish(&self) -> Result<()> {
        for (i, (dir, max, high, pids)) in self.initial.reading.controls.limits.iter().enumerate() {
            let dir = Path::new(dir);
            for (file, expected) in [
                ("memory.max", max),
                ("memory.high", high),
                ("pids.max", pids),
            ] {
                if memory_limit(&read(dir.join(file))?, "max")? != *expected {
                    return Err("resource limit changed before finalization".into());
                }
            }
            for (offset, file, required) in [
                (
                    0,
                    "memory.events",
                    &["low", "high", "max", "oom", "oom_kill", "oom_group_kill"][..],
                ),
                (1, "pids.events", &["max"][..]),
            ] {
                if counters(&read(dir.join(file))?, required)?
                    != self.initial.reading.controls.events[2 * i + offset]
                {
                    return Err("resource pressure event invalidates finalization".into());
                }
            }
        }
        let leaf = &self.initial.identity.nodes[0].0;
        if memory_number(&read(leaf.join("memory.swap.current"))?)? != 0 {
            return Err("worker swap invalidates finalization".into());
        }
        Ok(())
    }
    pub fn cap_bytes(&self) -> u64 {
        self.initial.reading.controls.cap
    }
    pub fn group(&self) -> &str {
        &self.initial.reading.controls.group
    }
}

pub(super) fn configured_workers_from(raw: Option<std::ffi::OsString>) -> Result<Option<usize>> {
    let Some(raw) = raw else {
        return Ok(None);
    };
    let text = raw.to_str().ok_or("invalid Rayon count")?;
    let workers = text.parse::<usize>().map_err(|_| "invalid Rayon count")?;
    if workers == 0 {
        return Err("invalid Rayon count".into());
    }
    Ok(Some(workers))
}

fn configured_workers() -> Result<Option<usize>> {
    configured_workers_from(std::env::var_os("RAYON_NUM_THREADS"))
}

#[derive(Debug)]
pub struct EnforcedAttempt {
    monitor: ResourceMonitor,
    workers: usize,
}
impl EnforcedAttempt {
    pub fn current() -> Result<Self> {
        let workers = configured_workers()?.unwrap_or_else(rayon::current_num_threads);
        if workers == 0 {
            return Err("invalid Rayon count".into());
        }
        let monitor = ResourceMonitor::for_pid(std::process::id())?;
        if monitor.initial.reading.controls.tasks < (workers as u64).saturating_add(16) {
            return Err("task cap leaves insufficient helper slots".into());
        }
        if rayon::current_num_threads() != workers {
            return Err("actual Rayon count mismatch".into());
        }
        monitor.sample()?;
        Ok(Self { monitor, workers })
    }
    pub fn cap_bytes(&self) -> u64 {
        self.monitor.cap_bytes()
    }
    pub fn recheck(&self) -> Result<()> {
        let configured_ok = match configured_workers() {
            Ok(None) => true,
            Ok(Some(n)) => n == self.workers,
            Err(_) => false,
        };
        if self.monitor.initial.identity.pid != std::process::id()
            || rayon::current_num_threads() != self.workers
            || !configured_ok
        {
            return Err("attempt process or worker identity mismatch".into());
        }
        self.monitor.sample().map(|_| ())
    }
    pub(super) fn admit(&self, geometry: &Geometry) -> Result<Admission> {
        self.recheck()?;
        check_floor(geometry, self.cap_bytes())?;
        // A fresh handle captures the same live controls; no caller-created certificate.
        let attempt = Self::current()?;
        if attempt.monitor.initial.identity != self.monitor.initial.identity
            || attempt.monitor.initial.reading.controls != self.monitor.initial.reading.controls
        {
            return Err("resource controls changed during admission".into());
        }
        Ok(Admission {
            geometry: GeometryIdentity::new(geometry),
            attempt,
        })
    }
}

#[cfg(feature = "gpu")]
fn gpu_admission_floor(g: &Geometry) -> Result<u64> {
    // GPU path (m >= 24, committed_words >= 2^17): host never materializes (a, b, z)
    // generic buffers, codewords, merkle trees, or product_gkr layers; only staged
    // dense `q` and compact copy-class wiring metadata.
    let q = (g.committed_words as u128)
        .checked_mul(16)
        .ok_or("touched payload floor overflow")?;
    let dense_q = (g.dense_words as u128)
        .checked_mul(16)
        .ok_or("touched payload floor overflow")?;
    let wiring = (g.wired_cells as u128)
        .checked_mul(4)
        .and_then(|x| {
            x.checked_add(
                (g.copy_classes as u128)
                    .checked_add(1)?
                    .checked_mul(4)?,
            )
        })
        .ok_or("touched payload floor overflow")?;
    let bytes = dense_q
        .checked_add(wiring)
        .ok_or("touched payload floor overflow")?
        .max(q);
    u64::try_from(bytes).map_err(|_| "touched payload floor overflow".into())
}

pub(super) fn check_floor(geometry: &Geometry, cap: u64) -> Result<()> {
    #[cfg(feature = "gpu")]
    let floor = if geometry.committed_words >= (1usize << 17) {
        gpu_admission_floor(geometry)?
    } else {
        super::allocation_floor(geometry)?
    };
    #[cfg(not(feature = "gpu"))]
    let floor = super::allocation_floor(geometry)?;
    if floor > cap {
        return Err("source-proved allocation floor exceeds enforced cap; policy denial".into());
    }
    Ok(())
}
#[derive(Debug, PartialEq, Eq)]
pub(super) struct GeometryIdentity {
    fields: [usize; 9],
    tables: Vec<(String, [usize; 6])>,
}
impl GeometryIdentity {
    pub(super) fn new(g: &Geometry) -> Self {
        let mut tables: Vec<_> = g
            .tables
            .iter()
            .map(|t| {
                (
                    format!("{:?}", t.kind),
                    [
                        t.operations,
                        t.pack,
                        t.rows,
                        t.useful_bits,
                        t.width,
                        t.ports,
                    ],
                )
            })
            .collect();
        tables.sort();
        Self {
            fields: [
                g.width_sum,
                g.capacity,
                g.padded_bits,
                g.dense_words,
                g.committed_words,
                g.copy_cells,
                g.copy_classes,
                g.wired_cells,
                g.tables.len(),
            ],
            tables,
        }
    }
}
#[derive(Debug)]
pub struct Admission {
    geometry: GeometryIdentity,
    attempt: EnforcedAttempt,
}
impl Admission {
    pub fn cap_bytes(&self) -> u64 {
        self.attempt.cap_bytes()
    }
    pub fn recheck(&self, geometry: &Geometry) -> Result<()> {
        super::profile_preflight(geometry)?;
        if self.geometry != GeometryIdentity::new(geometry) {
            return Err("admission geometry mismatch".into());
        }
        self.attempt.recheck()?;
        check_floor(geometry, self.cap_bytes())
    }
}

#[cfg(test)]
#[test]
fn immutable_identity_controls_and_events_bind_each_recheck() {
    fn fixture() -> Snapshot {
        Snapshot {
            identity: Identity {
                pid: 1,
                start: 2,
                uid: 1001,
                gid: 1001,
                nodes: vec![(PathBuf::from("/cg/leaf"), 3, 4)],
            },
            reading: Reading {
                controls: Controls {
                    cap: 1 << 30,
                    tasks: 128,
                    group: "/leaf".into(),
                    mount: "/cg".into(),
                    limits: vec![("/cg/leaf".into(), Some(1 << 30), None, Some(128))],
                    events: vec![BTreeMap::from([("max".into(), 0)])],
                },
                charged: 0,
                available: 64 << 30,
            },
        }
    }
    for field in 0..16 {
        let initial = fixture();
        let mut now = fixture();
        match field {
            0 => now.identity.pid += 1,
            1 => now.identity.start += 1,
            2 => now.identity.uid += 1,
            3 => now.identity.gid += 1,
            4 => now.identity.nodes[0].0 = PathBuf::from("/other"),
            5 => now.identity.nodes[0].1 += 1,
            6 => now.identity.nodes[0].2 += 1,
            7 => now.reading.controls.cap += 1,
            8 => now.reading.controls.tasks += 1,
            9 => now.reading.controls.group.push('x'),
            10 => now.reading.controls.mount.push('x'),
            11 => now.reading.controls.limits[0].0.push('x'),
            12 => now.reading.controls.limits[0].1 = Some(1),
            13 => now.reading.controls.limits[0].2 = Some(1),
            14 => now.reading.controls.limits[0].3 = Some(1),
            _ => {
                now.reading.controls.events[0].insert("max".into(), 1);
            }
        }
        assert!(initial.matches(&now).is_err(), "modified field {field}");
    }
    let initial = fixture();
    let mut now = fixture();
    now.reading.charged += 1;
    now.reading.available -= 1;
    assert!(initial.matches(&now).is_ok());
}
