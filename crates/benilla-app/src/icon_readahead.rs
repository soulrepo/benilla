//! Reads every icon file once at startup, on a thread of its own, so the system keeps them in
//! memory. An icon is read when it is first drawn and the frame waits for it, as in the reference
//! (`0x772fd0` → `0x770700` → `0x44acf0` with its wait set), and a disk in power saving takes
//! several milliseconds to answer. Nothing is decoded or kept here.

use std::sync::Mutex;

use bevy::prelude::*;

use benilla_assets::{AssetSet, LockRecover, WorldAssets};
use benilla_formats::Chain;

/// The folder read: some 4,200 files and 20 MB, every spell's and item's icon.
const ICONS: &str = "Interface\\Icons\\";

pub(crate) struct IconReadaheadPlugin;

impl Plugin for IconReadaheadPlugin {
    fn build(&self, app: &mut App) {
        app.add_systems(Startup, start.after(AssetSet::Open));
    }
}

fn start(assets: Option<Res<WorldAssets>>) {
    let Some(assets) = assets else { return };
    let chain = assets.chain.clone();
    let spawned = std::thread::Builder::new()
        .name("icon-readahead".into())
        .spawn(move || {
            let begun = std::time::Instant::now();
            let (files, bytes) = read_all(&chain, ICONS);
            debug!(
                "icon readahead: {files} files, {} MB in {} ms",
                bytes / 1_000_000,
                begun.elapsed().as_millis()
            );
        });
    if let Err(e) = spawned {
        warn!("icon readahead: no thread: {e}");
    }
}

/// Read every listed file under `prefix` and drop it; how many files and bytes. The chain is
/// locked to look a file up, never while it reads.
fn read_all(chain: &Mutex<Chain>, prefix: &str) -> (usize, usize) {
    let names = chain.lock_recover().enumerate_archive_files(prefix);
    let mut read = (0, 0);
    for name in names {
        let archive = chain.lock_recover().archive_for(&name);
        if let Some(bytes) = archive.ok().and_then(|a| a.read_file(&name).ok()) {
            read.0 += 1;
            read.1 += bytes.len();
        }
    }
    read
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_listed_icon_is_read() {
        let data = benilla_formats::wow_data_or_skip!();
        let chain = Mutex::new(Chain::open(&data).expect("open the chain"));
        let listed = chain.lock_recover().enumerate_archive_files(ICONS).len();
        let (files, bytes) = read_all(&chain, ICONS);
        assert!(files > 1_000 && files == listed, "{files} of {listed}");
        assert!(bytes > 1_000_000);
    }
}
