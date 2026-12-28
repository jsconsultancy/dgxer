//! The vision tower on the engine's stream, for the worker's schedule ([`crate::pictures`]).

use std::collections::VecDeque;

use dgx_engine::Engine as Gpu;
use dgx_engine::vision::VisionTower;

use crate::pictures::{Part, Tower};

pub(crate) struct GpuTower {
    tower: VisionTower,
    /// The ends of the batches that the GPU may not have finished, oldest first.
    marks: VecDeque<dgx_gpu::Event>,
}

impl GpuTower {
    pub fn new(tower: VisionTower) -> Self {
        Self { tower, marks: VecDeque::new() }
    }
}

pub(crate) struct OnStream<'a> {
    pub gpu: &'a mut GpuTower,
    pub eng: &'a Gpu,
}

impl Tower for OnStream<'_> {
    fn steps(&self, patches: usize) -> usize {
        self.gpu.tower.steps_for(patches)
    }

    fn ready(&mut self) -> anyhow::Result<bool> {
        Ok(self.gpu.tower.ready()?)
    }

    fn begin(&mut self, patches: &[u16], h: u32, w: u32) -> anyhow::Result<()> {
        Ok(self.gpu.tower.begin_bf16(&self.eng.stream, patches, &[[1, h, w]])?)
    }

    fn step(&mut self) -> anyhow::Result<bool> {
        Ok(self.gpu.tower.step(&self.eng.stream)?)
    }

    fn copy(&mut self, src: usize, to: Part) -> anyhow::Result<()> {
        let rows = self.eng.media_rows().ok_or_else(|| anyhow::anyhow!("the engine was loaded without pictures"))?;
        Ok(self.gpu.tower.copy_rows(&self.eng.stream, src, to.n, rows, to.row0)?)
    }

    fn mark(&mut self) -> anyhow::Result<()> {
        self.gpu.marks.push_back(self.eng.stream_event()?);
        Ok(())
    }

    fn queued(&mut self) -> anyhow::Result<usize> {
        while let Some(e) = self.gpu.marks.front() {
            if !e.query()? {
                break;
            }
            self.gpu.marks.pop_front();
        }
        Ok(self.gpu.marks.len())
    }

    fn abandon(&mut self) {
        self.gpu.tower.abandon();
    }
}
