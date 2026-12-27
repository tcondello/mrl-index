#![no_main]
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    let dir = std::env::temp_dir().join(format!("mrl-index-fuzz-{}", std::process::id()));
    if std::fs::create_dir_all(&dir).is_err() {
        return;
    }
    let path = dir.join("ivf.bin");
    if std::fs::write(&path, data).is_ok() {
        let _ = mrl_index::ivf::load_ivf_meta(&dir);
    }
    if data.len() >= 64 {
        let mut bytes = data.to_vec();
        let crc = crc32fast::hash(&bytes[64..]);
        bytes[56..60].copy_from_slice(&crc.to_le_bytes());
        if std::fs::write(&path, &bytes).is_ok() {
            let _ = mrl_index::ivf::load_ivf_meta(&dir);
        }
    }
});
