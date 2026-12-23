// SPDX-License-Identifier: BSD-2-Clause-Patent
//! What the render passes of an app cost, measured on the GPU, and where a long one is to be cut.
//!
//! The GPU changes from one ring to the other only between submissions. A pass of 20 ms in one submission keeps the screen waiting that
//! long, in four it waits for a quarter of it. How long a pass takes is not guessed: the GPU writes the time after every few draws, and
//! the next pass of the same kind is cut by what the last one took.

use crate::PassWatch;

/// (draws so far, µs since the pass began), rising in both.
pub type CostCurve = Vec<(u32, f32)>;

const MAX_KINDS: usize = 48;
/// More parts than this are not worth their loads and stores.
pub const MAX_PARTS: usize = 8;
/// A part may be this much longer than wanted before there is one more.
const SLACK: f32 = 1.1;
/// A pass is cut from this many wanted parts on.
const WORTH_IT: f32 = 4.0 / 3.0;

#[derive(Debug)]
struct Cost {
    kind: u64,
    /// The last two passes of the kind. Two that take turns, as with an app that draws two pictures, are both long enough for the longer one.
    last: [CostCurve; 2],
    used: u64,
}

#[derive(Debug, Default)]
pub struct PassCosts {
    known: Vec<Cost>,
    open: Vec<(u64, CostCurve)>,
    clock: u64,
}

/// Where to cut a pass that is about to be recorded.
#[derive(Debug, Default, Clone, PartialEq)]
pub struct PassCuts {
    /// Between this pass and what was recorded before it.
    pub before: bool,
    /// Before the draws with these numbers, rising, none of them 0.
    pub draws: Vec<u32>,
    /// µs from the last cut to the end of the pass.
    pub rest: f32,
}

fn length(c: &CostCurve) -> f32 {
    c.last().map_or(0.0, |&(_, us)| us)
}

impl PassCosts {
    /// One part of a pass as the GPU drew it: times since that part began. The parts come in their order, the time between two of them
    /// is not the pass's own and does not count.
    pub fn add(&mut self, watch: &PassWatch, samples: &[(u32, f32)]) {
        let at = self.open.iter().position(|&(kind, _)| kind == watch.kind);
        let mut curve = at.map_or_else(CostCurve::new, |i| self.open.swap_remove(i).1);
        if watch.first_draw == 0 {
            curve.clear();
        }
        let (drawn, spent) = curve.last().copied().unwrap_or((0, 0.0));
        let took = samples.last().map_or(0.0, |s| s.1);
        if watch.draws == 0 && drawn == watch.first_draw && (0.0..1.0e6).contains(&took) {
            // Only loads and stores: known, and never cut.
            if watch.first_draw == 0 {
                curve.push((0, took));
            }
            return self.learned(watch, curve);
        }
        let rises = samples.windows(2).all(|w| w[0].0 < w[1].0 && w[0].1 <= w[1].1);
        let fits = samples.last().is_some_and(|&(draws, us)| draws == watch.draws && us.is_finite() && us < 1.0e6);
        if drawn != watch.first_draw || !rises || !fits || samples[0].1 < 0.0 {
            return;
        }
        curve.extend(samples.iter().filter(|&&(draws, _)| draws > 0).map(|&(draws, us)| (drawn + draws, spent + us)));
        self.learned(watch, curve);
    }

    fn learned(&mut self, watch: &PassWatch, curve: CostCurve) {
        if watch.goes_on {
            if self.open.len() >= MAX_PARTS {
                self.open.remove(0);
            }
            self.open.push((watch.kind, curve));
            return;
        }
        self.clock += 1;
        let used = self.clock;
        if let Some(c) = self.known.iter_mut().find(|c| c.kind == watch.kind) {
            c.last.swap(0, 1);
            c.last[0] = curve;
            c.used = used;
            return;
        }
        if self.known.len() >= MAX_KINDS {
            if let Some(oldest) = (0..self.known.len()).min_by_key(|&i| self.known[i].used) {
                self.known.swap_remove(oldest);
            }
        }
        self.known.push(Cost { kind: watch.kind, last: [curve, CostCurve::new()], used });
    }

    /// The longer one of the last two passes of this kind.
    pub fn of(&self, kind: u64) -> Option<&CostCurve> {
        let c = self.known.iter().find(|c| c.kind == kind)?;
        Some(if length(&c.last[1]) > length(&c.last[0]) { &c.last[1] } else { &c.last[0] })
    }

    /// `already`: µs of the passes recorded since the last cut, `part`: µs a part should take. None: this kind was never measured.
    pub fn cuts(&self, kind: u64, already: f32, part: f32) -> Option<PassCuts> {
        Some(cut_curve(self.of(kind)?, already, part))
    }
}

fn cut_curve(curve: &CostCurve, already: f32, part: f32) -> PassCuts {
    let own = length(curve);
    let whole = already + own;
    if part <= 0.0 || whole <= part * WORTH_IT {
        return PassCuts { rest: whole, ..PassCuts::default() };
    }
    let n = ((whole / (part * SLACK)).ceil() as usize).clamp(2, MAX_PARTS);
    let each = whole / n as f32;
    if already > 0.0 && each - already < each * 0.15 {
        return PassCuts { before: true, ..cut_curve(curve, 0.0, part) };
    }
    let all = curve.last().map_or(0, |&(draws, _)| draws);
    let mut out = PassCuts { rest: whole, ..PassCuts::default() };
    for k in 1..n {
        let want = each * k as f32 - already;
        let i = curve.partition_point(|&(_, us)| us < want);
        let Some(&(d1, t1)) = curve.get(i) else { break };
        let (d0, t0) = if i == 0 { (0, 0.0) } else { curve[i - 1] };
        let share = if t1 > t0 { (want - t0) / (t1 - t0) } else { 1.0 };
        let draw = d0 + ((d1 - d0) as f32 * share).round() as u32;
        if draw == 0 || draw >= all || out.draws.last().is_some_and(|&d| d >= draw) {
            continue;
        }
        out.draws.push(draw);
        out.rest = own - want;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn watch(first_draw: u32, draws: u32, goes_on: bool) -> PassWatch {
        PassWatch { pass_id: 1, kind: 7, first_draw, draws, goes_on }
    }
    fn even(draws: u32, us: f32) -> CostCurve {
        (1..=draws).map(|d| (d, us * d as f32 / draws as f32)).collect()
    }
    /// What each part of a pass takes.
    fn parts(curve: &CostCurve, already: f32, cuts: &PassCuts) -> Vec<f32> {
        let at = |d: u32| curve.iter().find(|c| c.0 >= d).map_or(0.0, |c| c.1);
        let mut from = if cuts.before { 0.0 } else { -already };
        let mut out = Vec::new();
        for t in cuts.draws.iter().map(|&d| at(d)).chain([length(curve)]) {
            out.push(t - from);
            from = t;
        }
        out
    }

    #[test]
    fn unknown_passes_and_short_ones_stay_whole() {
        let mut c = PassCosts::default();
        assert_eq!(c.cuts(7, 0.0, 4500.0), None);
        c.add(&watch(0, 100, false), &even(100, 5900.0));
        assert_eq!(c.cuts(7, 0.0, 4500.0), Some(PassCuts { before: false, draws: vec![], rest: 5900.0 }));
        assert_eq!(c.cuts(8, 0.0, 4500.0), None);
    }

    #[test]
    fn long_ones_get_parts_of_the_wanted_length() {
        for (us, n) in [(7000.0, 2), (14000.0, 3), (25000.0, 6), (90000.0, 8)] {
            let curve = even(700, us);
            let cuts = cut_curve(&curve, 0.0, 4500.0);
            let p = parts(&curve, 0.0, &cuts);
            assert_eq!(p.len(), n, "{us}: {p:?}");
            assert!(p.iter().all(|t| (t - us / n as f32).abs() < us / 500.0), "{us}: {p:?}");
            assert!((cuts.rest - us / n as f32).abs() < us / 500.0);
        }
    }

    #[test]
    fn what_was_recorded_before_counts() {
        let curve = even(500, 5000.0);
        let cuts = cut_curve(&curve, 3000.0, 4500.0);
        assert!(!cuts.before);
        assert_eq!(parts(&curve, 3000.0, &cuts).len(), 2);
        assert!(parts(&curve, 3000.0, &cuts).iter().all(|&t| (t - 4000.0).abs() < 20.0));
        let cuts = cut_curve(&curve, 4400.0, 4500.0);
        assert_eq!(cuts, PassCuts { before: true, draws: vec![], rest: 5000.0 });
        let long = even(500, 12000.0);
        let cuts = cut_curve(&long, 4400.0, 4500.0);
        assert!(cuts.before && cuts.draws.len() == 2, "{cuts:?}");
    }

    #[test]
    fn one_long_draw_cannot_be_cut() {
        assert_eq!(cut_curve(&vec![(1, 20000.0)], 0.0, 4500.0).draws, Vec::<u32>::new());
        let curve = vec![(1, 100.0), (2, 20000.0), (3, 20100.0)];
        let cuts = cut_curve(&curve, 0.0, 4500.0);
        assert!(cuts.draws.iter().all(|&d| d == 1 || d == 2) && cuts.draws.windows(2).all(|w| w[0] < w[1]), "{cuts:?}");
    }

    #[test]
    fn the_parts_make_the_same_curve_as_the_whole() {
        let whole = even(300, 15000.0);
        let mut c = PassCosts::default();
        let piece = |from: usize, to: usize| -> CostCurve {
            let t0 = if from == 0 { 0.0 } else { whole[from - 1].1 };
            whole[from..to].iter().map(|&(d, t)| (d - from as u32, t - t0)).collect()
        };
        c.add(&watch(0, 100, true), &piece(0, 100));
        c.add(&watch(100, 80, true), &piece(100, 180));
        assert!(c.of(7).is_none());
        c.add(&watch(180, 120, false), &piece(180, 300));
        let got = c.of(7).unwrap();
        assert_eq!(got.len(), 300);
        assert!(got.iter().zip(&whole).all(|(a, b)| a.0 == b.0 && (a.1 - b.1).abs() < 0.1));
        // A part is missing: nothing is learned from the rest, and what was known stays.
        c.add(&watch(0, 100, true), &piece(0, 100));
        c.add(&watch(180, 120, false), &piece(180, 300));
        assert_eq!(c.of(7).unwrap().len(), 300);
    }

    #[test]
    fn nonsense_from_the_gpu_is_not_learned() {
        let mut c = PassCosts::default();
        c.add(&watch(0, 3, false), &[(1, 5.0), (2, 4.0), (3, 6.0)]);
        c.add(&watch(0, 3, false), &[(1, 5.0), (2, 6.0)]);
        c.add(&watch(0, 0, false), &[(0, f32::NAN)]);
        c.add(&watch(0, 1, false), &[(1, f32::NAN)]);
        assert!(c.of(7).is_none());
    }

    #[test]
    fn of_two_that_take_turns_the_longer_one_counts() {
        let mut c = PassCosts::default();
        for us in [20000.0, 3000.0, 20000.0, 3000.0] {
            c.add(&watch(0, 100, false), &even(100, us));
        }
        assert!(!c.cuts(7, 0.0, 4500.0).unwrap().draws.is_empty());
        c.add(&watch(0, 100, false), &even(100, 3000.0));
        assert!(c.cuts(7, 0.0, 4500.0).unwrap().draws.is_empty());
    }

    #[test]
    fn the_list_stays_short() {
        let mut c = PassCosts::default();
        for kind in 0..200 {
            c.add(&PassWatch { kind, ..watch(0, 10, false) }, &even(10, 8000.0));
        }
        assert_eq!(c.known.len(), MAX_KINDS);
        assert!(c.of(199).is_some() && c.of(0).is_none());
    }

    #[test]
    fn a_pass_without_draws_is_known_and_never_cut() {
        let mut costs = PassCosts::default();
        costs.add(&watch(0, 0, false), &[(0, 2000.0)]);
        assert_eq!(costs.cuts(7, 0.0, 4500.0), Some(PassCuts { rest: 2000.0, ..PassCuts::default() }));
        costs.add(&watch(0, 0, false), &[(0, 9000.0)]);
        assert!(costs.cuts(7, 0.0, 4500.0).unwrap().draws.is_empty());
        // What is recorded after it is part of the same submission.
        assert_eq!(costs.cuts(7, 1000.0, 20000.0).unwrap().rest, 10000.0);
        costs.add(&watch(0, 0, false), &[]);
        assert_eq!(costs.of(7).unwrap(), &vec![(0, 9000.0)]);
        // The last part of a cut pass that drew less than expected.
        let mut costs = PassCosts::default();
        costs.add(&watch(0, 10, true), &even(10, 100.0));
        costs.add(&watch(10, 0, false), &[(0, 5.0)]);
        assert_eq!(costs.of(7).unwrap().last(), Some(&(10, 100.0)));
    }
}
