//! Recoverable multi-file commits for the main IVF slab.
//!
//! New contents are written to staged files and synced. Publishing `index_commit.json`
//! is the single commit point; after that, the staged files are renamed into place.
//! If the process stops after the commit point, the next open rolls the commit forward.

use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};

use parking_lot::Mutex;
use serde::{Deserialize, Serialize};

pub(crate) const COMMIT_JOURNAL: &str = "index_commit.json";
const JOURNAL_TMP: &str = "index_commit.json.tmp";
const MAX_JOURNAL_BYTES: u64 = 16 * 1024;
const ALLOWED: [&str; 4] = ["blocks.bin", "ivf.bin", "metadata.bin", "ivf.json"];

static COMMIT_LOCK: Mutex<()> = Mutex::new(());

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
struct Entry {
    name: String,
    /// `Some` replaces the file with its staged contents; `None` removes the file.
    replace: Option<FileDigest>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
struct FileDigest {
    len: u64,
    crc32: u32,
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Journal {
    version: u32,
    entries: Vec<Entry>,
}

pub(crate) enum MetadataChange<'a> {
    Keep,
    Write(&'a mut crate::metadata::MetadataIndex),
    Remove,
}

fn invalid(msg: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg.into())
}

fn staged_path(dir: &Path, name: &str) -> PathBuf {
    dir.join(format!("{name}.commit.tmp"))
}

fn exists_regular(path: &Path) -> io::Result<bool> {
    match fs::symlink_metadata(path) {
        Ok(m) if m.file_type().is_file() => Ok(true),
        Ok(_) => Err(invalid(format!(
            "{} must be a regular file",
            path.display()
        ))),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(false),
        Err(e) => Err(e),
    }
}

fn check_target(path: &Path) -> io::Result<()> {
    match fs::symlink_metadata(path) {
        Ok(m) if m.file_type().is_file() || m.file_type().is_symlink() => Ok(()),
        Ok(_) => Err(invalid(format!(
            "{} must be a regular file",
            path.display()
        ))),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(e),
    }
}

fn remove_if_exists(path: &Path) -> io::Result<()> {
    match fs::remove_file(path) {
        Ok(()) => Ok(()),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(e),
    }
}

pub(crate) fn sync_dir(dir: &Path) -> io::Result<()> {
    #[cfg(unix)]
    {
        let d = if dir.as_os_str().is_empty() {
            Path::new(".")
        } else {
            dir
        };
        match File::open(d)?.sync_all() {
            Ok(()) => Ok(()),
            Err(e)
                if matches!(
                    e.kind(),
                    io::ErrorKind::Unsupported | io::ErrorKind::InvalidInput
                ) =>
            {
                Ok(())
            }
            Err(e) => Err(e),
        }?;
    }
    #[cfg(not(unix))]
    {
        let _ = dir;
    }
    Ok(())
}

fn write_new(path: &Path, bytes: &[u8]) -> io::Result<FileDigest> {
    remove_if_exists(path)?;
    let mut f = OpenOptions::new().write(true).create_new(true).open(path)?;
    f.write_all(bytes)?;
    f.sync_all()?;
    Ok(FileDigest {
        len: bytes.len() as u64,
        crc32: crc32fast::hash(bytes),
    })
}

fn digest_file(path: &Path) -> io::Result<FileDigest> {
    let mut f = File::open(path)?;
    let mut hasher = crc32fast::Hasher::new();
    let mut len = 0u64;
    let mut buf = vec![0u8; 64 * 1024];
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
        len += n as u64;
    }
    Ok(FileDigest {
        len,
        crc32: hasher.finalize(),
    })
}

fn read_journal(dir: &Path) -> io::Result<Option<Journal>> {
    let path = dir.join(COMMIT_JOURNAL);
    if !exists_regular(&path)? {
        return Ok(None);
    }
    let f = File::open(&path)?;
    let mut bytes = Vec::new();
    f.take(MAX_JOURNAL_BYTES + 1).read_to_end(&mut bytes)?;
    if bytes.len() as u64 > MAX_JOURNAL_BYTES {
        return Err(invalid("index commit journal is too large"));
    }
    let journal: Journal = serde_json::from_slice(&bytes)
        .map_err(|e| invalid(format!("invalid index commit journal: {e}")))?;
    if journal.version != 1 {
        return Err(invalid(format!(
            "unsupported index commit journal version {}",
            journal.version
        )));
    }
    let mut seen = std::collections::HashSet::new();
    for e in &journal.entries {
        if !ALLOWED.contains(&e.name.as_str()) || !seen.insert(e.name.as_str()) {
            return Err(invalid(format!(
                "invalid file entry in index commit journal: {:?}",
                e.name
            )));
        }
    }
    Ok(Some(journal))
}

fn apply(dir: &Path, journal: &Journal, verify: bool) -> io::Result<()> {
    // Validate every entry before changing anything during recovery.
    if verify {
        for e in &journal.entries {
            let target = dir.join(&e.name);
            let staged = staged_path(dir, &e.name);
            let target_exists = exists_regular(&target)?;
            if let Some(expected) = &e.replace {
                let source = if exists_regular(&staged)? {
                    &staged
                } else if target_exists {
                    &target
                } else {
                    return Err(invalid(format!(
                        "index commit journal: missing data for {}",
                        e.name
                    )));
                };
                if &digest_file(source)? != expected {
                    return Err(invalid(format!(
                        "index commit journal: checksum mismatch for {}",
                        e.name
                    )));
                }
            }
        }
    }

    for (i, e) in journal.entries.iter().enumerate() {
        let target = dir.join(&e.name);
        if e.replace.is_some() {
            let staged = staged_path(dir, &e.name);
            if exists_regular(&staged)? {
                fs::rename(&staged, &target)?;
            }
        } else {
            remove_if_exists(&target)?;
        }
        fault(i + 1)?;
    }
    sync_dir(dir)?;
    fs::remove_file(dir.join(COMMIT_JOURNAL))?;
    // The new files are durable. If the journal reappears after a crash, recovery
    // verifies those files and removes it again.
    let _ = sync_dir(dir);
    Ok(())
}

fn recover_locked(dir: &Path) -> io::Result<()> {
    if let Some(journal) = read_journal(dir)? {
        apply(dir, &journal, true)?;
    }
    Ok(())
}

pub(crate) fn recover(dir: &Path) -> io::Result<()> {
    // Fast path: normal opens only check for the journal.
    match fs::symlink_metadata(dir.join(COMMIT_JOURNAL)) {
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(e),
        Ok(_) => {
            let _guard = COMMIT_LOCK.lock();
            recover_locked(dir)
        }
    }
}

/// Discard an interrupted commit when rebuilding an entire index directory.
pub(crate) fn discard_pending(dir: &Path) -> io::Result<()> {
    let _guard = COMMIT_LOCK.lock();
    let journal = dir.join(COMMIT_JOURNAL);
    let had_journal = fs::symlink_metadata(&journal).is_ok();
    remove_if_exists(&journal)?;
    remove_if_exists(&dir.join(JOURNAL_TMP))?;
    for name in ALLOWED {
        remove_if_exists(&staged_path(dir, name))?;
    }
    if had_journal {
        sync_dir(dir)?;
    }
    Ok(())
}

/// Files written and synced before taking the database write lock.
/// Dropping an unpublished commit removes its private staging files.
pub(crate) struct PreparedCommit {
    dir: PathBuf,
    files: Vec<(Entry, PathBuf)>,
    remove_metadata: bool,
}

impl PreparedCommit {
    pub(crate) fn new(
        dir: &Path,
        blocks: &[crate::block::PaxBlock64],
        ivf_bytes: &[u8],
        metadata: MetadataChange<'_>,
    ) -> io::Result<Self> {
        use std::sync::atomic::{AtomicU64, Ordering};
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let seq = SEQ.fetch_add(1, Ordering::Relaxed);
        let tag = format!("shadow-{}-{seq}", std::process::id());
        let mut out = Self {
            dir: dir.to_path_buf(),
            files: Vec::new(),
            remove_metadata: false,
        };
        out.add("blocks.bin", bytemuck::cast_slice(blocks), &tag)?;
        out.add("ivf.bin", ivf_bytes, &tag)?;
        match metadata {
            MetadataChange::Keep => {}
            MetadataChange::Write(m) => {
                let bytes = m.encode_bytes()?;
                out.add("metadata.bin", &bytes, &tag)?;
            }
            MetadataChange::Remove => out.remove_metadata = true,
        }
        Ok(out)
    }

    pub(crate) fn replace_ivf(&mut self, ivf_bytes: &[u8]) -> io::Result<()> {
        let Some(pos) = self.files.iter().position(|(e, _)| e.name == "ivf.bin") else {
            return Err(invalid("prepared commit has no ivf.bin"));
        };
        let path = self.files[pos].1.clone();
        let digest = write_new(&path, ivf_bytes)?;
        self.files[pos].0.replace = Some(digest);
        Ok(())
    }

    fn add(&mut self, name: &str, bytes: &[u8], tag: &str) -> io::Result<()> {
        let path = self.dir.join(format!("{name}.{tag}.tmp"));
        let digest = write_new(&path, bytes)?;
        self.files.push((
            Entry {
                name: name.to_string(),
                replace: Some(digest),
            },
            path,
        ));
        Ok(())
    }

    pub(crate) fn publish(mut self) -> io::Result<()> {
        let dir = self.dir.clone();
        let _guard = COMMIT_LOCK.lock();
        recover_locked(&dir)?;
        let mut entries = Vec::new();
        let prepare = (|| -> io::Result<()> {
            for (entry, path) in &self.files {
                check_target(&dir.join(&entry.name))?;
                fs::rename(path, staged_path(&dir, &entry.name))?;
                entries.push(entry.clone());
            }
            if self.remove_metadata {
                check_target(&dir.join("metadata.bin"))?;
                entries.push(Entry {
                    name: "metadata.bin".into(),
                    replace: None,
                });
            }
            finish_prepare(&dir, &mut entries)
        })();
        for (_, path) in self.files.drain(..) {
            let _ = remove_if_exists(&path);
        }
        complete(&dir, entries, prepare)
    }
}

impl Drop for PreparedCommit {
    fn drop(&mut self) {
        for (_, path) in &self.files {
            let _ = remove_if_exists(path);
        }
    }
}

fn finish_prepare(dir: &Path, entries: &mut Vec<Entry>) -> io::Result<()> {
    if dir.join("ivf.json").exists() {
        exists_regular(&dir.join("ivf.json"))?;
        entries.push(Entry {
            name: "ivf.json".into(),
            replace: None,
        });
    }
    fault(0)?;
    // Make staged directory entries durable before publishing the commit record.
    sync_dir(dir)?;
    let journal = Journal {
        version: 1,
        entries: entries.clone(),
    };
    let bytes = serde_json::to_vec(&journal).map_err(|e| invalid(e.to_string()))?;
    write_new(&dir.join(JOURNAL_TMP), &bytes)?;
    fs::rename(dir.join(JOURNAL_TMP), dir.join(COMMIT_JOURNAL))?;
    Ok(())
}

fn complete(dir: &Path, entries: Vec<Entry>, prepare: io::Result<()>) -> io::Result<()> {
    if let Err(e) = prepare {
        for name in ALLOWED {
            let _ = remove_if_exists(&staged_path(dir, name));
        }
        let _ = remove_if_exists(&dir.join(JOURNAL_TMP));
        return Err(e);
    }

    // The journal is now the commit point. Complete the commit; if this fails,
    // the journal remains and the next open rolls forward.
    sync_dir(dir)?;
    let journal = Journal {
        version: 1,
        entries,
    };
    fault(100)?;
    match apply(dir, &journal, false) {
        Ok(()) => Ok(()),
        Err(e) => {
            // A simulated crash must leave the journal for the next open.
            #[cfg(test)]
            if e.to_string().starts_with("injected commit failure") {
                return Err(e);
            }
            // The commit is durable in the journal. Retry once so the caller and disk agree.
            recover_locked(dir).map_err(|_| e)
        }
    }
}

pub(crate) fn commit_ivf(
    dir: &Path,
    blocks: &[crate::block::PaxBlock64],
    ivf_bytes: &[u8],
    metadata: MetadataChange<'_>,
) -> io::Result<()> {
    fs::create_dir_all(dir)?;
    let _guard = COMMIT_LOCK.lock();
    recover_locked(dir)?;

    let mut entries = Vec::new();
    let prepare = (|| -> io::Result<()> {
        let mut stage = |name: &str, bytes: &[u8]| -> io::Result<()> {
            check_target(&dir.join(name))?;
            let digest = write_new(&staged_path(dir, name), bytes)?;
            entries.push(Entry {
                name: name.to_string(),
                replace: Some(digest),
            });
            Ok(())
        };
        stage("blocks.bin", bytemuck::cast_slice(blocks))?;
        stage("ivf.bin", ivf_bytes)?;
        match metadata {
            MetadataChange::Keep => {}
            MetadataChange::Write(m) => {
                let bytes = m.encode_bytes()?;
                stage("metadata.bin", &bytes)?;
            }
            MetadataChange::Remove => {
                check_target(&dir.join("metadata.bin"))?;
                entries.push(Entry {
                    name: "metadata.bin".into(),
                    replace: None,
                });
            }
        }
        finish_prepare(dir, &mut entries)
    })();
    complete(dir, entries, prepare)
}

#[cfg(test)]
thread_local! {
    /// 0: before publishing the journal; 100: after publishing; 1..: after that many entries.
    pub(crate) static FAIL_AT: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
}

fn fault(point: usize) -> io::Result<()> {
    #[cfg(test)]
    {
        if FAIL_AT.with(|f| f.get()) == Some(point) {
            FAIL_AT.with(|f| f.set(None));
            return Err(io::Error::other(format!(
                "injected commit failure at {point}"
            )));
        }
    }
    let _ = point;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::db::MrlDatabase;
    use crate::metadata::{FilterExpr, MetadataDoc, MetadataValue};

    const DIMS: usize = 192;

    fn vecs(n: usize, seed: usize) -> Vec<f32> {
        let mut out = Vec::with_capacity(n * DIMS);
        for r in 0..n {
            let mut row: Vec<f32> = (0..DIMS)
                .map(|c| (((r + seed) * 31 + c * 17 + (r + seed) * c) % 101) as f32 / 101.0 - 0.5)
                .collect();
            let norm = row.iter().map(|x| x * x).sum::<f32>().sqrt();
            for x in &mut row {
                *x /= norm;
            }
            out.extend(row);
        }
        out
    }

    fn doc(id: usize) -> MetadataDoc {
        let mut d = MetadataDoc::new();
        d.insert("id".into(), MetadataValue::Int(id as i64));
        d
    }

    fn build(dir: &Path) -> MrlDatabase {
        let data = vecs(80, 1);
        let docs: Vec<_> = (0..80).map(doc).collect();
        MrlDatabase::build_from_slice_with_metadata(
            dir,
            &data,
            80,
            DIMS,
            None,
            Some(&docs),
            Some(16),
        )
        .unwrap()
    }

    fn add(db: &mut MrlDatabase, seed: usize) -> u64 {
        let id = db.live().next_id as usize;
        db.add_with_metadata(&vecs(1, seed), None, 0, 1, Some(&doc(id)))
            .unwrap()
    }

    fn assert_metadata_consistent(db: &MrlDatabase) {
        let live = db.live();
        let meta = live.ivf_meta.as_ref().expect("main metadata");
        for (packed, &id) in live.ivf.row_perm.iter().enumerate() {
            if id != u32::MAX {
                let bm = meta.evaluate(
                    &FilterExpr::eq("id", id as i64),
                    live.ivf.row_perm.len() as u32,
                );
                assert_eq!(
                    bm.iter().collect::<Vec<_>>(),
                    vec![packed as u32],
                    "id {id}"
                );
            }
        }
        for b in live.blocks.iter() {
            assert!(b.verify_crc());
        }
    }

    fn snapshot(dir: &Path) -> Vec<Vec<u8>> {
        ["blocks.bin", "ivf.bin", "metadata.bin"]
            .iter()
            .map(|n| fs::read(dir.join(n)).unwrap_or_default())
            .collect()
    }

    #[test]
    fn compaction_recovers_consistently_at_every_commit_step() {
        for point in [0usize, 100, 1, 2, 3] {
            let dir = tempfile::tempdir().unwrap();
            let mut db = build(dir.path());
            assert!(db.delete(3).unwrap());
            let added = add(&mut db, 200);
            let before = snapshot(dir.path());

            FAIL_AT.with(|f| f.set(Some(point)));
            assert!(db.compact().is_err(), "fault {point} should fail");
            assert_eq!(db.live().delta_len(), 1, "memory must retain delta");
            if point == 0 {
                assert_eq!(snapshot(dir.path()), before);
                assert!(!dir.path().join(COMMIT_JOURNAL).exists());
            } else {
                assert!(dir.path().join(COMMIT_JOURNAL).exists());
            }
            drop(db);

            let reopened = MrlDatabase::open(dir.path()).unwrap();
            assert!(!dir.path().join(COMMIT_JOURNAL).exists());
            assert_eq!(reopened.len(), 80);
            assert!(!reopened.live().is_live_id(3));
            assert!(reopened.live().is_live_id(added));
            assert_metadata_consistent(&reopened);
            if point == 0 {
                assert_eq!(reopened.delta_len(), 1);
            } else {
                assert_eq!(reopened.delta_len(), 0);
            }
        }
    }

    #[test]
    fn recovery_rejects_corrupt_or_unsafe_journals() {
        let dir = tempfile::tempdir().unwrap();
        let mut db = build(dir.path());
        add(&mut db, 300);
        FAIL_AT.with(|f| f.set(Some(100)));
        assert!(db.compact().is_err());
        drop(db);

        let journal_path = dir.path().join(COMMIT_JOURNAL);
        let original = fs::read(&journal_path).unwrap();
        fs::write(
            &journal_path,
            br#"{"version":1,"entries":[{"name":"../outside","replace":null}]}"#,
        )
        .unwrap();
        assert!(MrlDatabase::open(dir.path()).is_err());

        fs::write(&journal_path, &original).unwrap();
        let staged = staged_path(dir.path(), "ivf.bin");
        let good = fs::read(&staged).unwrap();
        let mut bad = good.clone();
        bad[0] ^= 0xff;
        fs::write(&staged, bad).unwrap();
        let before = snapshot(dir.path());
        assert!(MrlDatabase::open(dir.path()).is_err());
        assert_eq!(snapshot(dir.path()), before);

        fs::write(&staged, good).unwrap();
        let reopened = MrlDatabase::open(dir.path()).unwrap();
        assert_metadata_consistent(&reopened);
    }

    #[test]
    fn background_compaction_prepares_files_and_reconciles_concurrent_changes() {
        // 0: no concurrent change; 1: concurrent insert; 2: concurrent main delete;
        // 3: concurrent delete of a snapshotted delta row.
        for case in 0..4 {
            let dir = tempfile::tempdir().unwrap();
            let mut db = build(dir.path());
            assert!(db.delete(1).unwrap());
            let a = add(&mut db, 400);
            let b = add(&mut db, 401);

            let plan = db
                .live()
                .snapshot_for_background_compaction()
                .unwrap()
                .build_plan();
            assert!(plan.has_prepared_commit());

            let mut expected = 81usize;
            match case {
                1 => {
                    add(&mut db, 402);
                    expected += 1;
                }
                2 => {
                    assert!(db.delete(2).unwrap());
                    expected -= 1;
                }
                3 => {
                    assert!(db.delete(a).unwrap());
                    expected -= 1;
                }
                _ => {}
            }
            db.live_mut().apply_shadow_compaction(plan).unwrap();
            assert_eq!(db.len(), expected);
            assert!(db.live().blocks.is_mmap());
            assert_metadata_consistent(&db);
            assert!(db.live().is_live_id(b));
            assert!(!db.live().is_live_id(1));
            if case == 2 {
                assert!(!db.live().is_live_id(2));
            }
            if case == 3 {
                assert!(!db.live().is_live_id(a));
            }
            let next = db.live().next_id;
            drop(db);

            let reopened = MrlDatabase::open(dir.path()).unwrap();
            assert_eq!(reopened.len(), expected);
            assert_eq!(reopened.live().next_id, next);
            assert_metadata_consistent(&reopened);
            let leftovers: Vec<_> = fs::read_dir(dir.path())
                .unwrap()
                .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
                .filter(|n| n.ends_with(".tmp") || n == COMMIT_JOURNAL)
                .collect();
            assert!(leftovers.is_empty(), "leftover files: {leftovers:?}");
        }
    }
}
