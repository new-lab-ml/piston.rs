use std::sync::Arc;
use std::sync::mpsc::{self, Receiver, Sender};
use std::thread::{self, JoinHandle};

use crate::error::IoError;
use crate::source::{TensorRegion, WeightSource};

struct PrefetchJob {
    region: TensorRegion,
    reply: Sender<Result<Vec<u8>, IoError>>,
}

/// Handle to an in-flight background read.
pub struct PrefetchHandle {
    rx: Receiver<Result<Vec<u8>, IoError>>,
}

impl PrefetchHandle {
    /// Blocks until the prefetched bytes are ready.
    pub fn wait(self) -> Result<Vec<u8>, IoError> {
        self.rx.recv().map_err(|_| IoError::PrefetchDisconnected)?
    }
}

/// Single-worker background prefetcher to overlap disk reads with CPU inference.
pub struct Prefetcher {
    tx: Option<Sender<PrefetchJob>>,
    worker: Option<JoinHandle<()>>,
}

impl Prefetcher {
    /// Spawns a background prefetch worker backed by `source`.
    pub fn new(source: Arc<dyn WeightSource>) -> Self {
        let (tx, rx) = mpsc::channel::<PrefetchJob>();
        let worker = thread::Builder::new()
            .name("piston-prefetch".into())
            .spawn(move || {
                while let Ok(job) = rx.recv() {
                    let res = source.read_region(job.region);
                    let _ = job.reply.send(res);
                }
            })
            .ok();

        Self {
            tx: Some(tx),
            worker,
        }
    }

    /// Enqueues a background read for `region` and returns a handle to await it.
    pub fn prefetch(&self, region: TensorRegion) -> Result<PrefetchHandle, IoError> {
        let tx = self.tx.as_ref().ok_or(IoError::PrefetchDisconnected)?;
        let (reply, rx) = mpsc::channel();
        tx.send(PrefetchJob { region, reply })
            .map_err(|_| IoError::PrefetchDisconnected)?;
        Ok(PrefetchHandle { rx })
    }
}

impl Drop for Prefetcher {
    fn drop(&mut self) {
        self.tx.take();
        if let Some(handle) = self.worker.take() {
            let _ = handle.join();
        }
    }
}
