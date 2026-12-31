#![no_main]
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    let _ = mrl_index::MetadataIndex::from_bytes(data);
    // Also exercise the payload parser by wrapping arbitrary bytes in a valid header.
    if let Ok(len) = u32::try_from(data.len()) {
        let mut bytes = Vec::with_capacity(16 + data.len());
        bytes.extend_from_slice(b"META");
        bytes.extend_from_slice(&1u32.to_le_bytes());
        bytes.extend_from_slice(&len.to_le_bytes());
        bytes.extend_from_slice(&crc32fast::hash(data).to_le_bytes());
        bytes.extend_from_slice(data);
        let _ = mrl_index::MetadataIndex::from_bytes(&bytes);
    }
});
