//! Disk cache of real Milestone-1 `(PublicInputs, ClientPqProof)` pairs.
//!
//! Library-agnostic helper shared by examples/tests via
//! `#[path = "common/client_cache.rs"] mod client_cache;`.
//!
//! File format (all integers little-endian):
//! ```text
//! header (64 B):
//!   magic      [u8; 8]  = b"FLXCPCv1"
//!   version    u32      = 1
//!   reserved   u32      = 0
//!   n          u64      number of records
//!   num_dummy  u64      number of DUMMY_NOOP_PUB records
//!   pp_seed    [u8; 32] ClientPublicParams::from_seed seed
//! records (n times):
//!   pub_len    u32      (= PUBLIC_INPUTS_BYTES = 168)
//!   pub_bytes  [u8; pub_len]     PublicInputs::to_bytes()
//!   proof_len  u32
//!   proof      [u8; proof_len]   ClientPqProof::to_bytes()
//! ```
#![allow(dead_code)]

use lnps_wire::{ClientPqProof, DUMMY_NOOP_PUB, PublicInputs};
use rayon::iter::{IntoParallelRefIterator, ParallelIterator};
use std::fs::File;
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

pub const CACHE_MAGIC: [u8; 8] = *b"FLXCPCv1";
pub const CACHE_VERSION: u32 = 1;
pub const CACHE_HEADER_BYTES: usize = 64;
pub const DEFAULT_CACHE_DIR: &str = "/home/ubuntu/teamwork_projects/fluxe_pq_workspace/cache";

/// Canonical cache path for `n` proofs: `<DEFAULT_CACHE_DIR>/client_proofs_n{n}.bin`.
pub fn default_cache_path(n: usize) -> PathBuf {
    Path::new(DEFAULT_CACHE_DIR).join(format!("client_proofs_n{n}.bin"))
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CacheHeader {
    pub version: u32,
    pub n: u64,
    pub num_dummy: u64,
    pub pp_seed: [u8; 32],
}

impl CacheHeader {
    fn to_bytes(self) -> [u8; CACHE_HEADER_BYTES] {
        let mut out = [0u8; CACHE_HEADER_BYTES];
        out[0..8].copy_from_slice(&CACHE_MAGIC);
        out[8..12].copy_from_slice(&self.version.to_le_bytes());
        out[16..24].copy_from_slice(&self.n.to_le_bytes());
        out[24..32].copy_from_slice(&self.num_dummy.to_le_bytes());
        out[32..64].copy_from_slice(&self.pp_seed);
        out
    }

    fn from_bytes(b: &[u8]) -> std::io::Result<Self> {
        if b.len() < CACHE_HEADER_BYTES || b[0..8] != CACHE_MAGIC {
            return Err(invalid("bad client-proof cache magic"));
        }
        let version = u32::from_le_bytes(b[8..12].try_into().unwrap());
        if version != CACHE_VERSION {
            return Err(invalid(&format!("unsupported cache version {version}")));
        }
        Ok(Self {
            version,
            n: u64::from_le_bytes(b[16..24].try_into().unwrap()),
            num_dummy: u64::from_le_bytes(b[24..32].try_into().unwrap()),
            pp_seed: b[32..64].try_into().unwrap(),
        })
    }
}

fn invalid(msg: &str) -> std::io::Error {
    std::io::Error::new(std::io::ErrorKind::InvalidData, msg.to_string())
}

/// Streaming writer: header is finalized (n / num_dummy patched) on `finish()`, and the
/// file is written to `<path>.tmp` and atomically renamed so partial runs never leave a
/// truncated cache at `path`.
pub struct ClientCacheWriter {
    path: PathBuf,
    tmp_path: PathBuf,
    out: BufWriter<File>,
    pp_seed: [u8; 32],
    n: u64,
    num_dummy: u64,
}

impl ClientCacheWriter {
    pub fn create(path: &Path, pp_seed: [u8; 32]) -> std::io::Result<Self> {
        if let Some(dir) = path.parent() {
            std::fs::create_dir_all(dir)?;
        }
        let tmp_path = path.with_extension("bin.tmp");
        let mut out = BufWriter::with_capacity(8 << 20, File::create(&tmp_path)?);
        let hdr = CacheHeader {
            version: CACHE_VERSION,
            n: 0,
            num_dummy: 0,
            pp_seed,
        };
        out.write_all(&hdr.to_bytes())?;
        Ok(Self {
            path: path.to_path_buf(),
            tmp_path,
            out,
            pp_seed,
            n: 0,
            num_dummy: 0,
        })
    }

    pub fn push(&mut self, pub_in: &PublicInputs, proof: &ClientPqProof) -> std::io::Result<()> {
        let pb = pub_in.to_bytes();
        let prb = proof
            .to_bytes()
            .map_err(|e| invalid(&format!("ClientPqProof::to_bytes: {e:?}")))?;
        self.out.write_all(&(pb.len() as u32).to_le_bytes())?;
        self.out.write_all(&pb)?;
        self.out.write_all(&(prb.len() as u32).to_le_bytes())?;
        self.out.write_all(&prb)?;
        self.n += 1;
        if *pub_in == DUMMY_NOOP_PUB {
            self.num_dummy += 1;
        }
        Ok(())
    }

    pub fn finish(self) -> std::io::Result<CacheHeader> {
        let mut f = self
            .out
            .into_inner()
            .map_err(|e| std::io::Error::other(format!("flush: {e}")))?;
        let hdr = CacheHeader {
            version: CACHE_VERSION,
            n: self.n,
            num_dummy: self.num_dummy,
            pp_seed: self.pp_seed,
        };
        f.seek(SeekFrom::Start(0))?;
        f.write_all(&hdr.to_bytes())?;
        f.sync_all()?;
        drop(f);
        std::fs::rename(&self.tmp_path, &self.path)?;
        Ok(hdr)
    }
}

/// Writes all `proofs` to `path` (see module docs for the format).
pub fn save_client_proofs(
    path: &Path,
    pp_seed: [u8; 32],
    proofs: &[(PublicInputs, ClientPqProof)],
) -> std::io::Result<CacheHeader> {
    let mut w = ClientCacheWriter::create(path, pp_seed)?;
    for (p, pr) in proofs {
        w.push(p, pr)?;
    }
    w.finish()
}

/// Reads only the 64-byte header.
pub fn read_cache_header(path: &Path) -> std::io::Result<CacheHeader> {
    let mut f = File::open(path)?;
    let mut b = [0u8; CACHE_HEADER_BYTES];
    f.read_exact(&mut b)?;
    CacheHeader::from_bytes(&b)
}

/// Loads the cache, returning the header and all records (decoded in parallel).
pub fn load_client_proofs_with_header(
    path: &Path,
) -> std::io::Result<(CacheHeader, Vec<(PublicInputs, ClientPqProof)>)> {
    let bytes = std::fs::read(path)?;
    let hdr = CacheHeader::from_bytes(&bytes)?;
    let n = usize::try_from(hdr.n).map_err(|_| invalid("n overflows usize"))?;

    // Sequential offset scan (cheap), then parallel decode.
    let mut spans: Vec<(usize, usize, usize, usize)> = Vec::with_capacity(n);
    let mut off = CACHE_HEADER_BYTES;
    let rd_u32 = |o: usize| -> std::io::Result<usize> {
        bytes
            .get(o..o + 4)
            .map(|s| u32::from_le_bytes(s.try_into().unwrap()) as usize)
            .ok_or_else(|| invalid("truncated cache (length prefix)"))
    };
    for _ in 0..n {
        let pl = rd_u32(off)?;
        let ps = off + 4;
        let ql = rd_u32(ps + pl)?;
        let qs = ps + pl + 4;
        if qs + ql > bytes.len() {
            return Err(invalid("truncated cache (record body)"));
        }
        spans.push((ps, pl, qs, ql));
        off = qs + ql;
    }
    if off != bytes.len() {
        return Err(invalid("trailing bytes after last record"));
    }

    let out: Result<Vec<_>, String> = spans
        .par_iter()
        .map(|&(ps, pl, qs, ql)| {
            let p = PublicInputs::from_bytes(&bytes[ps..ps + pl])
                .map_err(|e| format!("PublicInputs::from_bytes: {e:?}"))?;
            let q = ClientPqProof::from_bytes(&bytes[qs..qs + ql])
                .map_err(|e| format!("ClientPqProof::from_bytes: {e:?}"))?;
            Ok((p, q))
        })
        .collect();
    let out = out.map_err(|e| invalid(&e))?;
    Ok((hdr, out))
}

/// Loads all `(PublicInputs, ClientPqProof)` records from `path`. Panics on I/O / format errors.
pub fn load_client_proofs(path: impl AsRef<Path>) -> Vec<(PublicInputs, ClientPqProof)> {
    let path = path.as_ref();
    load_client_proofs_with_header(path)
        .unwrap_or_else(|e| panic!("failed to load client-proof cache {}: {e}", path.display()))
        .1
}
