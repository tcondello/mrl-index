//! Opt-in page-level AES-256-GCM AEAD encryption, HKDF-SHA256 subkeys, HMAC-SHA256
//! manifest signing, and instant crypto-shredding (`--features crypto`).
//!
//! Inspired by HorizonKV's NVMe L4 security architecture (`SECURITY.md`):
//! - Each encrypted index generates a random 128-bit `salt` and derives isolated 256-bit
//!   subkeys per [`FileKind`] via RFC 5869 HKDF-SHA256.
//! - Fixed-size random-access pages (e.g. 4 KiB `PaxBlock64` / `Stage2` v3 pages or 16 KiB
//!   `FSST` passage pages) are stored at deterministic offset `page_idx * (page_bytes + 20)` as:
//!   `[4-byte big-endian write_epoch | ciphertext | 16-byte GCM tag]`
//!   with 96-bit nonce `BE(write_epoch) || BE(page_idx)` and GCM AAD binding
//!   `(salt, file_kind, page_idx, write_epoch)`.
//! - Any bit-flip, truncation, cross-file/cross-page swap, wrong key, or stale-epoch replay
//!   fails closed with [`CryptoError::IntegrityViolation`].
//! - [`MasterKey`] implements `Zeroize` + `ZeroizeOnDrop` so ephemeral session keys are
//!   crypto-shredded on drop or explicit [`MasterKey::shred`].

use std::collections::BTreeMap;
use std::fs::{File, OpenOptions};
use std::io::{self, Write};
use std::path::{Path, PathBuf};

use aes_gcm::aead::{Aead, KeyInit, Payload};
use aes_gcm::{Aes256Gcm, Nonce};
use hkdf::Hkdf;
use hmac::{Hmac, Mac};
use rand::rngs::OsRng;
use rand::RngCore;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use zeroize::{Zeroize, ZeroizeOnDrop, Zeroizing};

type HmacSha256 = Hmac<Sha256>;

/// Length of an AES-256 master key in bytes.
pub const MASTER_KEY_LEN: usize = 32;
/// Length of a per-index HKDF salt in bytes.
pub const SALT_LEN: usize = 16;
/// Length of an AES-256-GCM authentication tag in bytes.
pub const GCM_TAG_LEN: usize = 16;
/// Length of the big-endian `write_epoch` prefix per encrypted page record.
pub const EPOCH_BYTES: usize = 4;
/// Fixed per-page storage overhead: `4 B write_epoch + 16 B GCM tag = 20 B`
/// (`+0.49%` on 4 KiB pages, `+0.12%` on 16 KiB pages).
pub const RECORD_OVERHEAD: usize = EPOCH_BYTES + GCM_TAG_LEN;
/// Filename for the HMAC-SHA256 signed index security manifest.
pub const SECURITY_MANIFEST_FILE: &str = "security_manifest.json";
/// Standard index metadata files covered by [`CryptoContext::sign_index_manifest`].
pub const DEFAULT_MANIFEST_FILES: &[&str] = &[
    "config.json",
    "ivf.json",
    "rotation.f32",
    "rotation.json",
    "eden_prefix.json",
    "generation.json",
    "passages/manifest.json",
];

#[derive(Debug, thiserror::Error)]
pub enum CryptoError {
    #[error("integrity violation: {0}")]
    IntegrityViolation(String),
    #[error("invalid key material: {0}")]
    InvalidKey(String),
    #[error("io error: {0}")]
    Io(#[from] io::Error),
    #[error("json error: {0}")]
    Json(#[from] serde_json::Error),
}

/// Logical file domain for HKDF subkey derivation and GCM AAD domain separation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FileKind {
    Stage2,
    Blocks,
    Passages,
    DeltaWal,
    Manifest,
    Rotation,
    Custom(u8),
}

impl FileKind {
    /// Stable 1-byte domain tag bound into HKDF `info` and GCM AAD.
    pub fn tag(self) -> u8 {
        match self {
            FileKind::Stage2 => 0x01,
            FileKind::Blocks => 0x02,
            FileKind::Passages => 0x03,
            FileKind::DeltaWal => 0x04,
            FileKind::Manifest => 0x05,
            FileKind::Rotation => 0x06,
            FileKind::Custom(b) => b,
        }
    }
}

/// 256-bit master key with automatic zeroization on drop (`ZeroizeOnDrop`).
#[derive(Clone, Zeroize, ZeroizeOnDrop)]
pub struct MasterKey([u8; MASTER_KEY_LEN]);

impl MasterKey {
    /// Generate a fresh 256-bit key from the OS CSPRNG.
    pub fn generate() -> Self {
        let mut bytes = [0u8; MASTER_KEY_LEN];
        OsRng.fill_bytes(&mut bytes);
        Self(bytes)
    }

    /// Wrap raw 32-byte key material.
    pub fn from_bytes(bytes: [u8; MASTER_KEY_LEN]) -> Self {
        Self(bytes)
    }

    /// Decode a 64-character hex string into a [`MasterKey`].
    pub fn from_hex(hex: &str) -> Result<Self, CryptoError> {
        let s = hex.trim();
        if s.len() != MASTER_KEY_LEN * 2 {
            return Err(CryptoError::InvalidKey(format!(
                "expected {} hex chars, got {}",
                MASTER_KEY_LEN * 2,
                s.len()
            )));
        }
        let bytes = s.as_bytes();
        let mut out = [0u8; MASTER_KEY_LEN];
        for i in 0..MASTER_KEY_LEN {
            let hi = hex_nibble(bytes[2 * i])?;
            let lo = hex_nibble(bytes[2 * i + 1])?;
            out[i] = (hi << 4) | lo;
        }
        Ok(Self(out))
    }

    /// Read a hex-encoded 256-bit key from environment variable `var_name`.
    /// When `scrub_env` is `true`, removes the variable from the process environment immediately.
    pub fn from_env(var_name: &str, scrub_env: bool) -> Result<Self, CryptoError> {
        let raw = std::env::var(var_name)
            .map_err(|_| CryptoError::InvalidKey(format!("env var '{var_name}' not set")))?;
        let key = Self::from_hex(&raw);
        if scrub_env {
            std::env::remove_var(var_name);
        }
        key
    }

    /// Access raw key bytes (for explicit persistence to an OS keychain or KMS only).
    pub fn as_bytes(&self) -> &[u8; MASTER_KEY_LEN] {
        &self.0
    }

    /// Explicitly zeroize and consume this key immediately (crypto-shredding).
    pub fn shred(mut self) {
        self.0.zeroize();
    }
}

impl std::fmt::Debug for MasterKey {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("MasterKey([REDACTED])")
    }
}

/// Per-index cryptographic context binding a [`MasterKey`] and random 128-bit `salt`.
pub struct CryptoContext {
    salt: [u8; SALT_LEN],
    master_key: MasterKey,
}

impl CryptoContext {
    /// Create a new context with a fresh CSPRNG 128-bit salt.
    pub fn new(master_key: MasterKey) -> Self {
        let mut salt = [0u8; SALT_LEN];
        OsRng.fill_bytes(&mut salt);
        Self { salt, master_key }
    }

    /// Reconstruct a context from an existing persisted 128-bit `salt` and `master_key`.
    pub fn with_salt(master_key: MasterKey, salt: [u8; SALT_LEN]) -> Self {
        Self { salt, master_key }
    }

    pub fn salt(&self) -> &[u8; SALT_LEN] {
        &self.salt
    }

    pub fn salt_hex(&self) -> String {
        encode_hex(&self.salt)
    }

    /// Derive an isolated 256-bit subkey for `kind` using RFC 5869 HKDF-SHA256.
    pub fn derive_subkey(&self, kind: FileKind) -> Zeroizing<[u8; MASTER_KEY_LEN]> {
        let hk = Hkdf::<Sha256>::new(Some(&self.salt), self.master_key.as_bytes());
        let mut info = [0u8; 19];
        info[..18].copy_from_slice(b"mrl-index-aead-v1|");
        info[18] = kind.tag();
        let mut okm = Zeroizing::new([0u8; MASTER_KEY_LEN]);
        hk.expand(&info, okm.as_mut())
            .expect("HKDF-SHA256 expand 32 bytes cannot fail");
        okm
    }

    /// Public 16-byte key-check tag (hex) stored in manifests to fail closed on wrong keys
    /// without ever exposing key material.
    pub fn key_check_hex(&self) -> String {
        let hk = Hkdf::<Sha256>::new(Some(&self.salt), self.master_key.as_bytes());
        let mut tag = [0u8; 16];
        hk.expand(b"mrl-index-key-check-v1", &mut tag)
            .expect("HKDF-SHA256 expand 16 bytes cannot fail");
        encode_hex(&tag)
    }

    /// Encrypt one fixed-size page with AES-256-GCM.
    ///
    /// Output format: `[write_epoch (4 B BE) | ciphertext | GCM tag (16 B)]`
    /// (`plaintext.len() + RECORD_OVERHEAD` bytes).
    pub fn encrypt_page(
        &self,
        kind: FileKind,
        page_idx: u64,
        write_epoch: u32,
        plaintext: &[u8],
    ) -> Result<Vec<u8>, CryptoError> {
        let subkey = self.derive_subkey(kind);
        let cipher = Aes256Gcm::new_from_slice(subkey.as_ref())
            .map_err(|e| CryptoError::InvalidKey(e.to_string()))?;
        let nonce_bytes = build_nonce(write_epoch, page_idx);
        let aad = build_aad(&self.salt, kind, page_idx, write_epoch);
        let ct = cipher
            .encrypt(
                Nonce::from_slice(&nonce_bytes),
                Payload {
                    msg: plaintext,
                    aad: &aad,
                },
            )
            .map_err(|e| CryptoError::IntegrityViolation(format!("aead encrypt failed: {e}")))?;

        let mut out = Vec::with_capacity(EPOCH_BYTES + ct.len());
        out.extend_from_slice(&write_epoch.to_be_bytes());
        out.extend_from_slice(&ct);
        Ok(out)
    }

    /// Decrypt and authenticate one page record, enforcing `write_epoch >= min_epoch`.
    pub fn decrypt_page(
        &self,
        kind: FileKind,
        page_idx: u64,
        min_epoch: u32,
        record: &[u8],
    ) -> Result<Vec<u8>, CryptoError> {
        if record.len() < RECORD_OVERHEAD {
            return Err(CryptoError::IntegrityViolation(format!(
                "truncated page record ({} B < {RECORD_OVERHEAD} B)",
                record.len()
            )));
        }
        let write_epoch = u32::from_be_bytes([record[0], record[1], record[2], record[3]]);
        if write_epoch < min_epoch {
            return Err(CryptoError::IntegrityViolation(format!(
                "stale epoch rollback on page {page_idx}: record epoch {write_epoch} < floor {min_epoch}"
            )));
        }
        let subkey = self.derive_subkey(kind);
        let cipher = Aes256Gcm::new_from_slice(subkey.as_ref())
            .map_err(|e| CryptoError::InvalidKey(e.to_string()))?;
        let nonce_bytes = build_nonce(write_epoch, page_idx);
        let aad = build_aad(&self.salt, kind, page_idx, write_epoch);
        cipher
            .decrypt(
                Nonce::from_slice(&nonce_bytes),
                Payload {
                    msg: &record[EPOCH_BYTES..],
                    aad: &aad,
                },
            )
            .map_err(|_| {
                CryptoError::IntegrityViolation(format!(
                    "AES-256-GCM tag verification failed (kind=0x{:02x}, page={page_idx}, epoch={write_epoch})",
                    kind.tag()
                ))
            })
    }

    /// Compute SHA-256 digests of all present standard metadata files (plus any `extra_files`)
    /// under `dir`, sign them with an HKDF-derived HMAC-SHA256 tag, and atomically persist
    /// `security_manifest.json`.
    pub fn sign_index_manifest(
        &self,
        dir: impl AsRef<Path>,
        extra_files: &[&str],
    ) -> Result<SignedManifest, CryptoError> {
        let dir = dir.as_ref();
        let mut files = BTreeMap::new();
        for &rel in DEFAULT_MANIFEST_FILES.iter().chain(extra_files.iter()) {
            let full = dir.join(rel);
            if full.is_file() {
                let digest = sha256_file(&full)?;
                files.insert(rel.to_string(), digest);
            }
        }
        let key_check = self.key_check_hex();
        let salt_hex = self.salt_hex();
        let canonical = canonical_manifest_payload(1, &salt_hex, &key_check, &files);
        let mac_hex = self.compute_manifest_mac(&canonical);
        let manifest = SignedManifest {
            version: 1,
            scheme: "aes-256-gcm-v1".to_string(),
            salt_hex,
            key_check,
            files,
            manifest_mac_hex: mac_hex,
        };
        let tmp = dir.join(format!("{SECURITY_MANIFEST_FILE}.tmp"));
        let dst = dir.join(SECURITY_MANIFEST_FILE);
        let body = serde_json::to_vec_pretty(&manifest)?;
        {
            let mut f = File::create(&tmp)?;
            f.write_all(&body)?;
            f.sync_all()?;
        }
        std::fs::rename(&tmp, &dst)?;
        Ok(manifest)
    }

    /// Load and verify `security_manifest.json` in `dir`, checking `key_check`, HMAC-SHA256
    /// (constant-time), and the live SHA-256 digest of every covered file.
    pub fn verify_index_manifest(
        &self,
        dir: impl AsRef<Path>,
    ) -> Result<SignedManifest, CryptoError> {
        let dir = dir.as_ref();
        let path = dir.join(SECURITY_MANIFEST_FILE);
        if !path.exists() {
            return Err(CryptoError::IntegrityViolation(format!(
                "missing {}",
                path.display()
            )));
        }
        let bytes = std::fs::read(&path)?;
        let manifest: SignedManifest = serde_json::from_slice(&bytes)?;
        if manifest.version != 1 || manifest.scheme != "aes-256-gcm-v1" {
            return Err(CryptoError::IntegrityViolation(format!(
                "unsupported manifest version={} scheme='{}'",
                manifest.version, manifest.scheme
            )));
        }
        let expected_salt = self.salt_hex();
        if manifest.salt_hex != expected_salt {
            return Err(CryptoError::IntegrityViolation(
                "manifest salt mismatch".into(),
            ));
        }
        if manifest.key_check != self.key_check_hex() {
            return Err(CryptoError::IntegrityViolation(
                "wrong encryption key (key_check mismatch)".into(),
            ));
        }
        let canonical = canonical_manifest_payload(
            manifest.version,
            &manifest.salt_hex,
            &manifest.key_check,
            &manifest.files,
        );
        let mac_bytes = decode_hex(&manifest.manifest_mac_hex)?;
        let subkey = self.derive_subkey(FileKind::Manifest);
        let mut mac = <HmacSha256 as Mac>::new_from_slice(subkey.as_ref())
            .map_err(|e| CryptoError::InvalidKey(e.to_string()))?;
        mac.update(canonical.as_bytes());
        mac.verify_slice(&mac_bytes).map_err(|_| {
            CryptoError::IntegrityViolation("manifest HMAC-SHA256 verification failed".into())
        })?;

        for (rel, expected_sha) in &manifest.files {
            let full = dir.join(rel);
            if !full.is_file() {
                return Err(CryptoError::IntegrityViolation(format!(
                    "manifest file missing: {rel}"
                )));
            }
            let actual_sha = sha256_file(&full)?;
            if actual_sha != *expected_sha {
                return Err(CryptoError::IntegrityViolation(format!(
                    "SHA-256 mismatch for '{rel}'"
                )));
            }
        }
        Ok(manifest)
    }

    /// Consume and zeroize the underlying [`MasterKey`].
    pub fn shred(self) {
        self.master_key.shred();
    }

    fn compute_manifest_mac(&self, canonical: &str) -> String {
        let subkey = self.derive_subkey(FileKind::Manifest);
        let mut mac = <HmacSha256 as Mac>::new_from_slice(subkey.as_ref())
            .expect("HMAC-SHA256 accepts 32-byte key");
        mac.update(canonical.as_bytes());
        encode_hex(&mac.finalize().into_bytes())
    }
}

/// Persisted HMAC-SHA256 signed manifest covering index metadata files (never stores any key).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct SignedManifest {
    pub version: u32,
    pub scheme: String,
    pub salt_hex: String,
    pub key_check: String,
    pub files: BTreeMap<String, String>,
    pub manifest_mac_hex: String,
}

impl SignedManifest {
    /// Load `security_manifest.json` to extract its public `salt` before constructing
    /// a [`CryptoContext`] with [`CryptoContext::with_salt`].
    pub fn load_salt(dir: impl AsRef<Path>) -> Result<[u8; SALT_LEN], CryptoError> {
        let path = dir.as_ref().join(SECURITY_MANIFEST_FILE);
        let bytes = std::fs::read(&path)?;
        let manifest: SignedManifest = serde_json::from_slice(&bytes)?;
        let raw = decode_hex(&manifest.salt_hex)?;
        if raw.len() != SALT_LEN {
            return Err(CryptoError::IntegrityViolation(format!(
                "invalid salt length {} (expected {SALT_LEN})",
                raw.len()
            )));
        }
        let mut salt = [0u8; SALT_LEN];
        salt.copy_from_slice(&raw);
        Ok(salt)
    }
}

/// Fixed-stride random-access AES-256-GCM encrypted page file (`stride = page_bytes + 20`).
///
/// Designed for 4 KiB `PaxBlock64` / `Stage2` v3 pages or 16 KiB `FSST` passage pages,
/// with optional OS page-cache bypass via [`crate::io_advise`].
pub struct EncryptedPageFile {
    file: File,
    path: PathBuf,
    kind: FileKind,
    page_bytes: usize,
    stride: usize,
}

impl EncryptedPageFile {
    /// Create (or truncate) a new encrypted page file with fixed plaintext `page_bytes`.
    pub fn create(
        path: impl AsRef<Path>,
        kind: FileKind,
        page_bytes: usize,
        page_cache_bypass: bool,
    ) -> Result<Self, CryptoError> {
        if page_bytes == 0 {
            return Err(CryptoError::InvalidKey("page_bytes must be > 0".into()));
        }
        let path = path.as_ref().to_path_buf();
        let file = OpenOptions::new()
            .create(true)
            .truncate(true)
            .read(true)
            .write(true)
            .open(&path)?;
        if page_cache_bypass {
            crate::io_advise::enable_nocache(&file)?;
        }
        Ok(Self {
            file,
            path,
            kind,
            page_bytes,
            stride: page_bytes + RECORD_OVERHEAD,
        })
    }

    /// Open an existing encrypted page file read-only (`O_RDONLY`).
    pub fn open_readonly(
        path: impl AsRef<Path>,
        kind: FileKind,
        page_bytes: usize,
        page_cache_bypass: bool,
    ) -> Result<Self, CryptoError> {
        if page_bytes == 0 {
            return Err(CryptoError::InvalidKey("page_bytes must be > 0".into()));
        }
        let path = path.as_ref().to_path_buf();
        let file = File::open(&path)?;
        if page_cache_bypass {
            crate::io_advise::enable_nocache(&file)?;
        }
        Ok(Self {
            file,
            path,
            kind,
            page_bytes,
            stride: page_bytes + RECORD_OVERHEAD,
        })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn page_bytes(&self) -> usize {
        self.page_bytes
    }

    pub fn stride(&self) -> usize {
        self.stride
    }

    /// Encrypt and write a single page at `page_idx` (`offset = page_idx * stride`).
    pub fn write_page(
        &self,
        ctx: &CryptoContext,
        page_idx: u64,
        write_epoch: u32,
        plaintext: &[u8],
    ) -> Result<(), CryptoError> {
        if plaintext.len() != self.page_bytes {
            return Err(CryptoError::IntegrityViolation(format!(
                "plaintext length {} != page_bytes {}",
                plaintext.len(),
                self.page_bytes
            )));
        }
        let record = ctx.encrypt_page(self.kind, page_idx, write_epoch, plaintext)?;
        let offset = page_idx
            .checked_mul(self.stride as u64)
            .ok_or_else(|| CryptoError::IntegrityViolation("page offset overflow".into()))?;
        write_all_at(&self.file, &record, offset)?;
        Ok(())
    }

    /// Read, authenticate, and decrypt a single page at `page_idx`, enforcing `write_epoch >= min_epoch`.
    pub fn read_page(
        &self,
        ctx: &CryptoContext,
        page_idx: u64,
        min_epoch: u32,
    ) -> Result<Vec<u8>, CryptoError> {
        let offset = page_idx
            .checked_mul(self.stride as u64)
            .ok_or_else(|| CryptoError::IntegrityViolation("page offset overflow".into()))?;
        let mut buf = vec![0u8; self.stride];
        read_exact_at(&self.file, &mut buf, offset)?;
        ctx.decrypt_page(self.kind, page_idx, min_epoch, &buf)
    }

    /// Flush data and optionally evict from Linux OS page cache.
    pub fn sync_and_drop_cache(&self) -> Result<(), CryptoError> {
        crate::io_advise::drop_page_cache(&self.file, 0, 0, true)?;
        Ok(())
    }
}

fn build_nonce(write_epoch: u32, page_idx: u64) -> [u8; 12] {
    let mut n = [0u8; 12];
    n[0..4].copy_from_slice(&write_epoch.to_be_bytes());
    n[4..12].copy_from_slice(&page_idx.to_be_bytes());
    n
}

fn build_aad(salt: &[u8; SALT_LEN], kind: FileKind, page_idx: u64, write_epoch: u32) -> [u8; 29] {
    let mut aad = [0u8; 29];
    aad[0..16].copy_from_slice(salt);
    aad[16] = kind.tag();
    aad[17..25].copy_from_slice(&page_idx.to_be_bytes());
    aad[25..29].copy_from_slice(&write_epoch.to_be_bytes());
    aad
}

fn canonical_manifest_payload(
    version: u32,
    salt_hex: &str,
    key_check: &str,
    files: &BTreeMap<String, String>,
) -> String {
    let mut s = format!("v={version}|salt={salt_hex}|kc={key_check}");
    for (k, v) in files {
        s.push('|');
        s.push_str(k);
        s.push('=');
        s.push_str(v);
    }
    s
}

fn sha256_file(path: &Path) -> io::Result<String> {
    let bytes = std::fs::read(path)?;
    let mut hasher = Sha256::new();
    hasher.update(&bytes);
    Ok(encode_hex(&hasher.finalize()))
}

fn encode_hex(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

fn decode_hex(s: &str) -> Result<Vec<u8>, CryptoError> {
    let s = s.trim();
    if (s.len() & 1) != 0 {
        return Err(CryptoError::IntegrityViolation(
            "odd-length hex string".into(),
        ));
    }
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len() / 2);
    for i in 0..(bytes.len() / 2) {
        out.push((hex_nibble(bytes[2 * i])? << 4) | hex_nibble(bytes[2 * i + 1])?);
    }
    Ok(out)
}

fn hex_nibble(b: u8) -> Result<u8, CryptoError> {
    match b {
        b'0'..=b'9' => Ok(b - b'0'),
        b'a'..=b'f' => Ok(b - b'a' + 10),
        b'A'..=b'F' => Ok(b - b'A' + 10),
        _ => Err(CryptoError::InvalidKey(format!(
            "invalid hex character 0x{b:02x}"
        ))),
    }
}

#[cfg(unix)]
fn write_all_at(file: &File, mut buf: &[u8], mut offset: u64) -> io::Result<()> {
    use std::os::unix::fs::FileExt;
    while !buf.is_empty() {
        let n = file.write_at(buf, offset)?;
        if n == 0 {
            return Err(io::Error::new(
                io::ErrorKind::WriteZero,
                "short write_at in EncryptedPageFile",
            ));
        }
        buf = &buf[n..];
        offset += n as u64;
    }
    Ok(())
}

#[cfg(unix)]
fn read_exact_at(file: &File, mut buf: &mut [u8], mut offset: u64) -> io::Result<()> {
    use std::os::unix::fs::FileExt;
    while !buf.is_empty() {
        let n = file.read_at(buf, offset)?;
        if n == 0 {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "unexpected EOF in EncryptedPageFile",
            ));
        }
        buf = &mut buf[n..];
        offset += n as u64;
    }
    Ok(())
}

#[cfg(not(unix))]
fn write_all_at(file: &File, buf: &[u8], offset: u64) -> io::Result<()> {
    use std::io::{Seek, SeekFrom};
    let mut f = file.try_clone()?;
    f.seek(SeekFrom::Start(offset))?;
    f.write_all(buf)
}

#[cfg(not(unix))]
fn read_exact_at(file: &File, buf: &mut [u8], offset: u64) -> io::Result<()> {
    use std::io::{Read, Seek, SeekFrom};
    let mut f = file.try_clone()?;
    f.seek(SeekFrom::Start(offset))?;
    f.read_exact(buf)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn page_aead_roundtrip_and_tamper_vectors_fail_closed() {
        let ctx = CryptoContext::new(MasterKey::generate());
        let page = vec![0x42u8; 4096];

        // 1. Valid roundtrip.
        let mut rec = ctx.encrypt_page(FileKind::Stage2, 7, 1, &page).unwrap();
        assert_eq!(rec.len(), 4096 + RECORD_OVERHEAD);
        let dec = ctx.decrypt_page(FileKind::Stage2, 7, 1, &rec).unwrap();
        assert_eq!(dec, page);

        // 2. Wrong key fails closed.
        let wrong_ctx = CryptoContext::with_salt(MasterKey::generate(), *ctx.salt());
        assert!(matches!(
            wrong_ctx.decrypt_page(FileKind::Stage2, 7, 1, &rec),
            Err(CryptoError::IntegrityViolation(_))
        ));

        // 3. Cross-page swap (page 7 record read as page 8) fails closed.
        assert!(matches!(
            ctx.decrypt_page(FileKind::Stage2, 8, 1, &rec),
            Err(CryptoError::IntegrityViolation(_))
        ));

        // 4. Cross-file-kind swap (Stage2 record read as Passages) fails closed.
        assert!(matches!(
            ctx.decrypt_page(FileKind::Passages, 7, 1, &rec),
            Err(CryptoError::IntegrityViolation(_))
        ));

        // 5. Stale epoch rollback (record epoch 1 < floor 2) fails closed.
        assert!(matches!(
            ctx.decrypt_page(FileKind::Stage2, 7, 2, &rec),
            Err(CryptoError::IntegrityViolation(_))
        ));

        // 6. Single-bit ciphertext flip fails closed.
        rec[100] ^= 0x01;
        assert!(matches!(
            ctx.decrypt_page(FileKind::Stage2, 7, 1, &rec),
            Err(CryptoError::IntegrityViolation(_))
        ));
    }

    #[test]
    fn encrypted_page_file_random_access_and_cache_bypass() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("stage2_enc.bin");
        let ctx = CryptoContext::new(MasterKey::generate());

        let writer = EncryptedPageFile::create(&path, FileKind::Stage2, 4096, true).unwrap();
        let p0 = vec![0x11u8; 4096];
        let p3 = vec![0x33u8; 4096];
        writer.write_page(&ctx, 0, 1, &p0).unwrap();
        writer.write_page(&ctx, 3, 2, &p3).unwrap();
        writer.sync_and_drop_cache().unwrap();

        let reader = EncryptedPageFile::open_readonly(&path, FileKind::Stage2, 4096, true).unwrap();
        assert_eq!(reader.read_page(&ctx, 0, 1).unwrap(), p0);
        assert_eq!(reader.read_page(&ctx, 3, 2).unwrap(), p3);
        // Epoch floor enforcement on random-access read:
        assert!(matches!(
            reader.read_page(&ctx, 0, 2),
            Err(CryptoError::IntegrityViolation(_))
        ));
    }

    #[test]
    fn signed_manifest_verifies_and_detects_tamper_or_wrong_key() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("config.json"), b"{\"dims\":768}").unwrap();
        std::fs::write(dir.path().join("ivf.json"), b"{\"nlist\":64}").unwrap();
        std::fs::write(dir.path().join("rotation.f32"), vec![0u8; 128]).unwrap();

        let key = MasterKey::generate();
        let ctx = CryptoContext::new(key.clone());
        let signed = ctx.sign_index_manifest(dir.path(), &[]).unwrap();
        assert_eq!(signed.files.len(), 3);

        // Reconstruct context from persisted public salt + key and verify.
        let loaded_salt = SignedManifest::load_salt(dir.path()).unwrap();
        let verifier = CryptoContext::with_salt(key, loaded_salt);
        verifier.verify_index_manifest(dir.path()).unwrap();

        // Wrong key fails closed on key_check.
        let wrong = CryptoContext::with_salt(MasterKey::generate(), loaded_salt);
        assert!(matches!(
            wrong.verify_index_manifest(dir.path()),
            Err(CryptoError::IntegrityViolation(_))
        ));

        // Out-of-band file modification fails closed on SHA-256 mismatch.
        std::fs::write(dir.path().join("ivf.json"), b"{\"nlist\":999}").unwrap();
        assert!(matches!(
            verifier.verify_index_manifest(dir.path()),
            Err(CryptoError::IntegrityViolation(_))
        ));
    }

    #[test]
    fn master_key_hex_and_debug_redaction() {
        let k = MasterKey::generate();
        let hex = encode_hex(k.as_bytes());
        let parsed = MasterKey::from_hex(&hex).unwrap();
        assert_eq!(k.as_bytes(), parsed.as_bytes());
        assert_eq!(format!("{k:?}"), "MasterKey([REDACTED])");
        k.shred();
    }
}
