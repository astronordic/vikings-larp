//! What recording asks of a pipeline at every draw or dispatch and only its
//! programs decide, kept as a bit each: the answer never changes once the
//! pipeline is made, and finding it anew walked its stages to the text of each
//! program's hash, memory that little else on the path reads, several times
//! for one indirect draw or dispatch.
//!
//! Adapted from Vodka Continued 59c056f5 (skuzadev, GPL-3.0-or-later).

use std::sync::OnceLock;

use super::host::HostPipeline;

/// The hits' distances (the title's program that writes them).
const HIT_DISTANCE: &str = "63381c3250b287fa";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Is {
    /// Its indirect draws read what the distant windows' culling wrote
    /// (`crate::draw` `take_window_mask_wait`).
    WindowMask,
    /// It stores to buffers: an indirect record read later can change.
    Stores,
    /// `crate::rrhit`'s resolve.
    RrResolve,
    RrHitDistance,
    /// It reads a table of the hair's (`crate::hairtables`).
    HairTables,
    /// The exposure histogram's sums (`crate::draw` `exposure_uav_barrier_for`).
    ExposureSums,
    /// A gather that also walks the far structure (`crate::bvh`).
    FarGather,
    /// The title's water pass (`crate::rr::water`).
    WaterPass,
}

impl Is {
    const ALL: [Is; 8] = [
        Is::WindowMask, Is::Stores, Is::RrResolve, Is::RrHitDistance, Is::HairTables, Is::ExposureSums, Is::FarGather,
        Is::WaterPass,
    ];

    fn bit(self) -> u16 {
        1 << self as u16
    }

    /// Whether a stage of kind `stage`, program `hash`, that stores to
    /// buffers or not, makes its pipeline this.
    fn by(self, (stage, hash, stores): (&str, &str, bool)) -> bool {
        match self {
            Is::WindowMask => stage == "pixel" && hash == crate::draw::WINDOW_MASK_PIXEL,
            Is::Stores => stores,
            Is::RrResolve => hash == crate::rrhit::RESOLVE,
            Is::RrHitDistance => hash == HIT_DISTANCE,
            Is::HairTables => !crate::hairtables::views(hash).is_empty(),
            Is::ExposureSums => hash == crate::draw::EXPOSURE_HISTOGRAM_SUMS,
            Is::FarGather => crate::bvh::is_far_gather(hash),
            Is::WaterPass => crate::rr::water::is_pass(hash),
        }
    }
}

/// The answers for one pipeline, found at the first question.
#[derive(Default)]
pub(crate) struct Known(OnceLock<u16>);

fn answers<'a>(stages: impl Iterator<Item = (&'a str, &'a str, bool)>) -> u16 {
    stages.fold(0, |bits, stage| Is::ALL.iter().filter(|what| what.by(stage)).fold(bits, |bits, what| bits | what.bit()))
}

impl HostPipeline {
    fn programs(&self) -> impl Iterator<Item = (&str, &str, bool)> {
        self.stages.iter().map(|s| (s.shader.stage, s.shader.hash.as_str(), s.translated().stores))
    }

    /// Whether a stage of this pipeline makes it `what`: kept, or
    /// (`LARP_PIPELINE_KNOWN=0`) found at every ask.
    #[inline]
    pub(crate) fn is(&self, what: Is) -> bool {
        if crate::perf_flags::pipeline_known() {
            self.known.0.get_or_init(|| answers(self.programs())) & what.bit() != 0
        } else {
            self.programs().any(|stage| what.by(stage))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn known(stages: &[(&str, &str, bool)]) -> Vec<Is> {
        let bits = answers(stages.iter().copied());
        let kept: Vec<_> = Is::ALL.into_iter().filter(|what| bits & what.bit() != 0).collect();
        // The answer found at every ask is the kept one.
        assert_eq!(kept, Is::ALL.into_iter().filter(|what| stages.iter().any(|s| what.by(*s))).collect::<Vec<_>>());
        kept
    }

    #[test]
    fn each_question_has_a_bit_of_its_own() {
        for (i, what) in Is::ALL.into_iter().enumerate() {
            assert_eq!(what as usize, i);
            assert_eq!(what.bit(), 1 << i);
        }
    }

    #[test]
    fn a_program_answers_for_what_it_is_and_nothing_else() {
        for (hash, what) in [
            (crate::rrhit::RESOLVE, Is::RrResolve),
            (HIT_DISTANCE, Is::RrHitDistance),
            ("1c8165626a581de4", Is::HairTables),
            ("72f552f4553fb5f9", Is::HairTables),
            ("214cae4f6e1ef745", Is::ExposureSums),
            (crate::bvh::PRIMARY_GATHER_WITH_FAR, Is::FarGather),
            (crate::bvh::IRRADIANCE_GATHER_WITH_FAR, Is::FarGather),
            ("049459e0c78e0d50", Is::WaterPass),
            ("11276d0c8bbe180a", Is::WaterPass),
        ] {
            assert_eq!(known(&[("compute", hash, false)]), [what], "{hash}");
            assert_eq!(known(&[("compute", hash, true)]), if what as u16 > Is::Stores as u16 { [Is::Stores, what] } else { [what, Is::Stores] });
        }
        assert!(known(&[("compute", "0000000000000000", false)]).is_empty());
        assert!(known(&[]).is_empty());
    }

    #[test]
    fn the_distant_windows_are_a_pixel_stage_and_any_stage_can_store() {
        let windows = "a09dcf112c9345a7";
        for geometry in ["vertex", "mesh"] {
            assert_eq!(known(&[(geometry, "1111111111111111", false), ("pixel", windows, false)]), [Is::WindowMask]);
            assert!(known(&[(geometry, windows, false), ("pixel", "1111111111111111", false)]).is_empty());
            assert_eq!(known(&[(geometry, "1111111111111111", true), ("pixel", "2222222222222222", false)]), [Is::Stores]);
            assert_eq!(known(&[(geometry, "1111111111111111", false), ("pixel", "2222222222222222", true)]), [Is::Stores]);
        }
    }
}
