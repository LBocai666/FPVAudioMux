//! In-memory direct soundcard preview player built on `rodio` (`playback`-only feature).
//!
//! Uses a custom lock-free `Source` backed directly by `Arc<Vec<[i16; 2]>>` with atomic
//! frame-level seeking so dragging the mini waveform bar responds with zero latency and
//! never loses stereo channel alignment.

use std::num::NonZero;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering};
use std::time::Duration;

use rodio::{ChannelCount, DeviceSinkBuilder, MixerDeviceSink, Sample, SampleRate, Source};

struct SharedTrack {
    pcm: Arc<Vec<[i16; 2]>>,
    sample_rate: u32,
    frame_pos: AtomicUsize,
    playing: AtomicBool,
    stopped: AtomicBool,
    volume_bits: AtomicU32,
}

struct SeekablePcmSource {
    track: Arc<SharedTrack>,
    sample_rate: SampleRate,
    chan: u8,
    cached_right: f32,
}

impl SeekablePcmSource {
    fn new(track: Arc<SharedTrack>) -> Self {
        let sr =
            NonZero::new(track.sample_rate.max(8_000)).unwrap_or(NonZero::new(48_000).unwrap());
        Self {
            track,
            sample_rate: sr,
            chan: 0,
            cached_right: 0.0,
        }
    }
}

impl Iterator for SeekablePcmSource {
    type Item = Sample;

    fn next(&mut self) -> Option<Self::Item> {
        if self.track.stopped.load(Ordering::Acquire) {
            return None;
        }
        if self.chan == 1 {
            self.chan = 0;
            return Some(self.cached_right);
        }
        self.chan = 1;
        if !self.track.playing.load(Ordering::Acquire) {
            self.cached_right = 0.0;
            return Some(0.0);
        }
        let len = self.track.pcm.len();
        let idx = self.track.frame_pos.load(Ordering::Acquire);
        if idx >= len {
            self.track.playing.store(false, Ordering::Release);
            self.cached_right = 0.0;
            return Some(0.0);
        }
        let [l_i16, r_i16] = self.track.pcm[idx];
        // Advance frame index if not concurrently scrubbed to a different location
        let _ = self.track.frame_pos.compare_exchange(
            idx,
            idx + 1,
            Ordering::AcqRel,
            Ordering::Relaxed,
        );
        let vol = f32::from_bits(self.track.volume_bits.load(Ordering::Relaxed)).clamp(0.0, 1.5);
        let scale = vol / 32768.0;
        self.cached_right = f32::from(r_i16) * scale;
        Some(f32::from(l_i16) * scale)
    }
}

impl Source for SeekablePcmSource {
    fn current_span_len(&self) -> Option<usize> {
        None
    }

    fn channels(&self) -> ChannelCount {
        NonZero::new(2).unwrap()
    }

    fn sample_rate(&self) -> SampleRate {
        self.sample_rate
    }

    fn total_duration(&self) -> Option<Duration> {
        None
    }
}

pub struct PreviewAudioPlayer {
    sink: Option<MixerDeviceSink>,
    track: Option<Arc<SharedTrack>>,
    volume: f32,
    last_error: Option<String>,
}

impl Default for PreviewAudioPlayer {
    fn default() -> Self {
        Self::new()
    }
}

impl PreviewAudioPlayer {
    pub fn new() -> Self {
        Self {
            sink: None,
            track: None,
            volume: 0.90,
            last_error: None,
        }
    }

    fn ensure_sink(&mut self) -> Result<&MixerDeviceSink, String> {
        if self.sink.is_none() {
            match DeviceSinkBuilder::open_default_sink() {
                Ok(mut s) => {
                    s.log_on_drop(false);
                    self.sink = Some(s);
                    self.last_error = None;
                }
                Err(e) => {
                    let msg = format!("无法打开系统默认音频播放设备: {e}");
                    self.last_error = Some(msg.clone());
                    return Err(msg);
                }
            }
        }
        self.sink
            .as_ref()
            .ok_or_else(|| "音频播放设备未就绪".to_string())
    }

    pub fn load_and_play(
        &mut self,
        pcm: Arc<Vec<[i16; 2]>>,
        sample_rate: u32,
        autoplay: bool,
    ) -> Result<(), String> {
        self.stop_current_source();
        let vol_bits = self.volume.to_bits();
        let track = Arc::new(SharedTrack {
            pcm,
            sample_rate,
            frame_pos: AtomicUsize::new(0),
            playing: AtomicBool::new(autoplay),
            stopped: AtomicBool::new(false),
            volume_bits: AtomicU32::new(vol_bits),
        });
        let sink = self.ensure_sink()?;
        sink.mixer().add(SeekablePcmSource::new(Arc::clone(&track)));
        self.track = Some(track);
        Ok(())
    }

    fn stop_current_source(&mut self) {
        if let Some(old) = self.track.take() {
            old.playing.store(false, Ordering::Release);
            old.stopped.store(true, Ordering::Release);
        }
    }

    pub fn stop(&mut self) {
        self.stop_current_source();
    }

    pub fn toggle_play_pause(&mut self) {
        let Some(ref t) = self.track else {
            return;
        };
        if t.playing.load(Ordering::Acquire) {
            t.playing.store(false, Ordering::Release);
        } else {
            let len = t.pcm.len();
            if len > 0 && t.frame_pos.load(Ordering::Acquire) >= len {
                t.frame_pos.store(0, Ordering::Release);
            }
            t.playing.store(true, Ordering::Release);
        }
    }

    pub fn pause(&mut self) {
        if let Some(ref t) = self.track {
            t.playing.store(false, Ordering::Release);
        }
    }

    pub fn seek_fraction(&mut self, frac: f32) {
        let Some(ref t) = self.track else {
            return;
        };
        let len = t.pcm.len();
        if len == 0 {
            return;
        }
        let f = frac.clamp(0.0, 1.0);
        let idx = ((f as f64) * (len.saturating_sub(1) as f64)).round() as usize;
        t.frame_pos.store(idx.min(len), Ordering::Release);
    }

    pub fn set_volume(&mut self, vol: f32) {
        self.volume = vol.clamp(0.0, 1.0);
        if let Some(ref t) = self.track {
            t.volume_bits
                .store(self.volume.to_bits(), Ordering::Relaxed);
        }
    }

    pub fn volume(&self) -> f32 {
        self.volume
    }

    pub fn is_playing(&self) -> bool {
        self.track
            .as_ref()
            .is_some_and(|t| t.playing.load(Ordering::Acquire))
    }

    pub fn has_track(&self) -> bool {
        self.track.is_some()
    }

    pub fn duration_s(&self) -> f64 {
        let Some(ref t) = self.track else {
            return 0.0;
        };
        t.pcm.len() as f64 / f64::from(t.sample_rate.max(1))
    }

    pub fn position_s(&self) -> f64 {
        let Some(ref t) = self.track else {
            return 0.0;
        };
        let pos = t.frame_pos.load(Ordering::Acquire).min(t.pcm.len());
        pos as f64 / f64::from(t.sample_rate.max(1))
    }

    pub fn progress_01(&self) -> f32 {
        let Some(ref t) = self.track else {
            return 0.0;
        };
        let len = t.pcm.len();
        if len == 0 {
            return 0.0;
        }
        let pos = t.frame_pos.load(Ordering::Acquire).min(len);
        (pos as f32 / len as f32).clamp(0.0, 1.0)
    }
}

impl Drop for PreviewAudioPlayer {
    fn drop(&mut self) {
        self.stop_current_source();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn seekable_pcm_source_preserves_stereo_alignment_pause_seek_and_stop() {
        let pcm = Arc::new(vec![
            [1000i16, -1000],
            [2000, -2000],
            [3000, -3000],
            [4000, -4000],
        ]);
        let track = Arc::new(SharedTrack {
            pcm,
            sample_rate: 48_000,
            frame_pos: AtomicUsize::new(0),
            playing: AtomicBool::new(true),
            stopped: AtomicBool::new(false),
            volume_bits: AtomicU32::new(1.0f32.to_bits()),
        });
        let mut src = SeekablePcmSource::new(Arc::clone(&track));
        assert_eq!(src.channels().get(), 2);
        assert_eq!(src.sample_rate().get(), 48_000);

        // Frame 0 left & right
        let l0 = src.next().unwrap();
        let r0 = src.next().unwrap();
        assert!((l0 - 1000.0 / 32768.0).abs() < 1e-6);
        assert!((r0 + 1000.0 / 32768.0).abs() < 1e-6);

        // Pause outputs silence without advancing frame_pos (still at frame 1)
        track.playing.store(false, Ordering::Release);
        assert_eq!(src.next().unwrap(), 0.0);
        assert_eq!(src.next().unwrap(), 0.0);
        assert_eq!(track.frame_pos.load(Ordering::Acquire), 1);

        // Seek directly to frame 3 and resume
        track.frame_pos.store(3, Ordering::Release);
        track.playing.store(true, Ordering::Release);
        let l3 = src.next().unwrap();
        let r3 = src.next().unwrap();
        assert!((l3 - 4000.0 / 32768.0).abs() < 1e-6);
        assert!((r3 + 4000.0 / 32768.0).abs() < 1e-6);

        // End of buffer auto-pauses cleanly
        assert_eq!(src.next().unwrap(), 0.0);
        assert_eq!(src.next().unwrap(), 0.0);
        assert!(!track.playing.load(Ordering::Acquire));

        // Stop flag terminates iterator
        track.stopped.store(true, Ordering::Release);
        assert!(src.next().is_none());
    }
}
