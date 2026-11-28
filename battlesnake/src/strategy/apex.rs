//! A leaf evaluation ported from Apex, the strongest public Duels bot we have.
//!
//! Apex wins the length race against every arm we wrote ourselves: its static
//! evaluation prices the whole space race with body release times and pays 120
//! for a segment where ours paid 42. Rather than guess at the missing terms one
//! experiment at a time, this module reproduces the mechanism that was measured
//! to work and leaves the search side (bitboard alpha-beta at four million
//! nodes per second against Apex's 1.9) as our own contribution.
//!
//! Everything here is restricted to the 11x11 Standard board, because the
//! whole evaluation lives in one `u128`. `ApexVoronoi` therefore falls back to
//! the classic leaf on any other board.
use super::{Board, Point, Projection};

pub(super) const SIDE: i32 = 11;
pub(super) const CELLS: usize = (SIDE * SIDE) as usize;
/// Largest release time the timeline table stores; longer bodies stay blocked
/// for the whole walk instead of silently becoming free ground.
const HORIZON: usize = CELLS + 1;
const NEVER: u8 = u8::MAX;

/// Evaluation weights. The defaults are Apex's own (`eval.rs`, `Params`), kept
/// as a plain struct so an offline search can move them without touching the
/// shape of the evaluation.
#[derive(Clone, Copy, Debug)]
pub struct Weights {
    pub area: i32,
    pub opp_area: i32,
    pub lead: i32,
    pub lead_cap: i32,
    pub alive_opp: i32,
    pub trapped_me: i32,
    /// Graduated self-crowding, per free cell short of one body length of room.
    /// `trapped_me` only fires when the region cannot hold the body at all,
    /// which is six plies before death in the state that lost `a891ef2f`.
    pub slack: i32,
    pub trapped_opp: i32,
    pub hunger: i32,
    pub food_dist: i32,
    pub want_lead: i32,
    pub hunt: i32,
    pub fear: i32,
    pub center: i32,
    /// Extra growth drive in the opening, in percent of `lead`, halving every `half` turns.
    pub early: i32,
    pub half: i32,
    /// Weight of (my_area / (my_area + rival_area))^3, per thousand.
    pub share: i32,
    pub grow: i32,
    /// If above zero, segments past (rival length + cap) stop adding value.
    pub gcap: i32,
    /// Local crowding at the head, in open orthogonal neighbours this snake has
    /// fewer than its rival. The pocket study separates the turns before a
    /// trapped death on exactly this feature (AUC 0.61), and it is invisible to
    /// the area terms: a region can be large and still have one exit.
    pub mob: i32,
}

impl Weights {
    /// The weights the search uses. `SNAKE_WEIGHTS` replaces them field by
    /// field (`area=6,hunt=0`), so an offline search can move one weight
    /// without rebuilding; unset keeps Apex's values and every decision.
    pub(super) fn active() -> Weights {
        static ACTIVE: std::sync::OnceLock<Weights> = std::sync::OnceLock::new();
        *ACTIVE.get_or_init(|| {
            std::env::var("SNAKE_WEIGHTS")
                .ok()
                .map(|text| Weights::APEX.overridden(&text))
                .unwrap_or(Weights::APEX)
        })
    }

    fn overridden(mut self, spec: &str) -> Weights {
        for pair in spec.split(',') {
            let Some((name, value)) = pair.split_once('=') else {
                continue;
            };
            let Ok(value) = value.trim().parse::<i32>() else {
                continue;
            };
            match name.trim() {
                "area" => self.area = value,
                "opp_area" => self.opp_area = value,
                "lead" => self.lead = value,
                "lead_cap" => self.lead_cap = value,
                "alive_opp" => self.alive_opp = value,
                "trapped_me" => self.trapped_me = value,
                "slack" => self.slack = value,
                "trapped_opp" => self.trapped_opp = value,
                "hunger" => self.hunger = value,
                "food_dist" => self.food_dist = value,
                "want_lead" => self.want_lead = value,
                "hunt" => self.hunt = value,
                "fear" => self.fear = value,
                "center" => self.center = value,
                "early" => self.early = value,
                "half" => self.half = value,
                "share" => self.share = value,
                "grow" => self.grow = value,
                "gcap" => self.gcap = value,
                "mob" => self.mob = value,
                _ => {}
            }
        }
        self
    }

    /// Apex plus the graduated self-crowding term at the value the loss suite
    /// picked (400 per free cell short of one body length of spare room).
    pub const SLACK: Weights = Weights {
        slack: 400,
        ..Weights::APEX
    };

    /// Apex plus the head-mobility term, priced from the pocket study's only
    /// separating feature.
    pub const MOB: Weights = Weights {
        mob: 40,
        ..Weights::APEX
    };

    pub const APEX: Weights = Weights {
        area: 4,
        opp_area: 1,
        lead: 60,
        lead_cap: 6,
        alive_opp: 450,
        trapped_me: 3000,
        slack: 0,
        trapped_opp: 350,
        hunger: 12,
        food_dist: 10,
        want_lead: 4,
        hunt: 6,
        fear: 25,
        center: 1,
        early: 300,
        half: 25,
        share: 400,
        grow: 120,
        gcap: 0,
        mob: 0,
    };
}

use super::space::Grid;

#[cfg(test)]
fn index(p: Point) -> usize {
    (p.y * SIDE + p.x) as usize
}

#[cfg(test)]
fn point(k: usize) -> Point {
    Point {
        x: k as i32 % SIDE,
        y: k as i32 / SIDE,
    }
}

/// `blocked(t)` is the set of body cells still occupied after `t` of our moves.
///
/// Segment `i` of a length-`L` snake (the head is segment 0) frees after `L - i`
/// of its own moves, and a square shared by two bodies stays blocked until the
/// last copy leaves. Both bodies are read once, straight into the release
/// buckets; the `[u8; CELLS]` table this used to pass through cost a 121-entry
/// scan per leaf, and with it a clear of the whole suffix buffer.
struct Timeline {
    suffix: [u128; HORIZON],
    max_len: usize,
}

impl Timeline {
    const fn new() -> Self {
        Self {
            suffix: [0; HORIZON],
            max_len: 0,
        }
    }

    fn build(&mut self, a: &Projection<'_>, b: &Projection<'_>) {
        let mut max_len = 0;
        for snake in [a, b] {
            let length = snake.len();
            for (i, p) in std::iter::once(&snake.head)
                .chain(snake.retained)
                .enumerate()
            {
                // The tail leaves after one move, the head after `length`.
                let turns = (length - i).min(HORIZON);
                self.suffix[turns - 1] |= Grid::bit(*p);
                max_len = max_len.max(turns);
            }
        }
        for t in (0..max_len).rev() {
            self.suffix[t] |= self.suffix[t + 1];
        }
        self.max_len = max_len;
    }

    #[inline]
    fn blocked(&self, t: usize) -> u128 {
        if t >= self.max_len { 0 } else { self.suffix[t] }
    }
}

/// Area each snake can claim first, with ties going to the longer snake and
/// equal lengths leaving the cell neutral. Same rule and same walk order as
/// Apex's bitboard voronoi, so the numbers are comparable.
///
/// One deliberate difference: Apex's flood has no hazard mask at all and prices
/// a hazard cell as free ground. Here a hazard cell is never claimed, because
/// crossing it costs health every turn. The local profile and the panel have no
/// hazards, so this does not affect the measured numbers.
pub(super) struct Timed {
    pub area: [i32; 2],
    pub food: [u8; 2],
}

fn voronoi(
    timeline: &Timeline,
    food: u128,
    hazards: u128,
    a: &Projection<'_>,
    b: &Projection<'_>,
) -> Timed {
    let length = [a.len() as i32, b.len() as i32];
    let mut owned = [Grid::bit(a.head), Grid::bit(b.head)];
    let mut claimed = owned[0] | owned[1];
    let mut out = Timed {
        area: [0; 2],
        food: [NEVER; 2],
    };
    let mut t = 0usize;
    loop {
        t += 1;
        let free = !timeline.blocked(t) & !claimed & !hazards;
        let cand = [Grid::expand(owned[0]) & free, Grid::expand(owned[1]) & free];
        if cand[0] | cand[1] == 0 {
            if t > timeline.max_len {
                break;
            }
            continue;
        }
        for i in 0..2 {
            if cand[i] == 0 {
                continue;
            }
            let beaten = if length[1 - i] >= length[i] {
                cand[1 - i]
            } else {
                0
            };
            let win = cand[i] & !beaten;
            if win != 0 {
                owned[i] |= win;
                if out.food[i] == NEVER && win & food != 0 {
                    out.food[i] = t.min(usize::from(NEVER)) as u8;
                }
            }
        }
        claimed |= cand[0] | cand[1];
    }
    for (area, own) in out.area.iter_mut().zip(owned) {
        *area = own.count_ones() as i32 - 1;
    }
    out
}

/// Reachable cells for one snake, ignoring the rival's movement but respecting
/// body release times. Returns the cell count (head excluded) and the distance
/// to the first pellet met on the way, if any.
fn solo(
    timeline: &Timeline,
    hazards: u128,
    head: Point,
    food: u128,
    cap: i32,
) -> (i32, Option<i32>) {
    let mut owned = Grid::bit(head);
    let mut front = owned;
    let mut food_dist = None;
    let mut t = 0usize;
    loop {
        t += 1;
        let grown = Grid::expand(front) & !timeline.blocked(t) & !owned & !hazards;
        if grown == 0 {
            break;
        }
        owned |= grown;
        front = grown;
        if food_dist.is_none() && grown & food != 0 {
            food_dist = Some(t as i32);
        }
        let count = owned.count_ones() as i32 - 1;
        if count >= cap {
            return (count, food_dist);
        }
    }
    (owned.count_ones() as i32 - 1, food_dist)
}

fn manhattan(a: Point, b: Point) -> i32 {
    (a.x - b.x).abs() + (a.y - b.y).abs()
}

/// Score from our perspective. `None` when the bit layout does not apply, so
/// the caller keeps the classic leaf on other boards.
/// Cost of having less than one body length of spare room. Zero when the
/// region holds two body lengths or the term is off, so the default changes
/// nothing and the term only prices crowding that `trapped_me` still allows.
fn slack_penalty(w: &Weights, len: i32, reach: i32) -> i32 {
    if w.slack <= 0 || reach < len || reach >= 2 * len {
        return 0;
    }
    w.slack * (2 * len - reach)
}

pub(super) fn evaluate(
    board: &Board,
    a: &Projection<'_>,
    b: &Projection<'_>,
    damage: i32,
    w: &Weights,
) -> Option<i32> {
    if (board.width, board.height) != (SIDE, SIDE) {
        return None;
    }
    let food = Grid::mask(
        board
            .food
            .iter()
            .copied()
            .filter(|&p| board.contains(p) && p != a.head && p != b.head),
    );
    let hazards = if damage > 0 {
        Grid::mask(board.hazards.iter().copied().filter(|&p| board.contains(p)))
    } else {
        0
    };
    // One timeline per leaf: the voronoi walk and the solo flood read the same
    // release times, and building it twice was pure duplicate work.
    let mut timeline = Timeline::new();
    timeline.build(a, b);
    let vor = voronoi(&timeline, food, hazards, a, b);

    let my_len = a.len() as i32;
    let their_len = b.len() as i32;
    let mut score = w.area * vor.area[0];

    score -= w.alive_opp;
    score -= w.opp_area * vor.area[1];
    if w.mob > 0 {
        // Cells the bodies still hold, before either snake moves.
        let occupied = timeline.blocked(0);
        let open = |head: Point| (Grid::expand(Grid::bit(head)) & !occupied).count_ones() as i32;
        score += w.mob * (open(a.head) - open(b.head));
    }
    // Voronoi area is a lower bound on reachable space, so the flood is only
    // worth paying for when that bound is already short.
    if vor.area[1] < their_len {
        let (reach, _) = solo(&timeline, hazards, b.head, food, their_len);
        if reach < their_len {
            score += w.trapped_opp;
        }
    }
    let gap = manhattan(a.head, b.head);
    if my_len > their_len {
        score += w.hunt * (8 - gap).max(0);
    } else if gap <= 2 {
        score -= w.fear * (3 - gap);
    }

    score += w.grow
        * if w.gcap > 0 {
            my_len.min(their_len + w.gcap)
        } else {
            my_len
        };
    let lead = my_len - their_len;
    score += w.lead * lead.clamp(-w.lead_cap - 1, w.lead_cap);
    // The opening pays far more for length, decaying exponentially with the turn.
    let early = if w.early > 0 {
        w.early as f32 / 100.0 * (-(board.turn as f32) / w.half.max(1) as f32).exp2()
    } else {
        0.0
    };
    if early > 0.01 {
        score += (early * (w.lead * my_len) as f32) as i32;
    }
    if w.share > 0 {
        let (mine, theirs) = (vor.area[0] as f32, vor.area[1] as f32);
        if mine + theirs > 0.0 {
            score += (w.share as f32 * (mine / (mine + theirs)).powi(3)) as i32;
        }
    }

    // The solo flood only matters when the voronoi cannot already show room and
    // food within reach.
    let nearest = vor.food[0];
    let (reach, own_food) =
        if vor.area[0] >= my_len && nearest != NEVER && a.health >= i32::from(nearest) {
            (vor.area[0], Some(i32::from(nearest)))
        } else {
            solo(&timeline, hazards, a.head, food, 2 * my_len + 4)
        };
    if reach < my_len {
        score -= w.trapped_me + 20 * (my_len - reach);
    }
    // Spare room is worth paying for before the region can no longer hold the
    // body: the fatal pocket of `a891ef2f` was closed 30-60 turns before the
    // death, and only the last six plies are visible to `trapped_me`. Voronoi
    // area is a lower bound that unravels with the body, so this uses the solo
    // flood the trapped term already paid for.
    score -= slack_penalty(w, my_len, reach);

    let health = a.health;
    let food_dist = match (nearest, own_food) {
        (d, _) if d != NEVER => i32::from(d),
        (_, Some(d)) => d + 4,
        _ => 40,
    };
    if (own_food.is_none() && health < 40) || own_food.is_some_and(|d| health < d) {
        score -= 2500;
    }
    if health < 40 {
        score -= w.hunger * (40 - health);
    }
    if health < 40 || lead < w.want_lead || early > 0.1 {
        score -= w.food_dist * food_dist.min(20);
    }

    let centre = (2 * a.head.x - (SIDE - 1)).abs() + (2 * a.head.y - (SIDE - 1)).abs();
    score -= w.center * centre / 2;
    Some(score)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn proj<'a>(head: Point, body: &'a [Point], health: i32) -> Projection<'a> {
        Projection {
            head,
            retained: body,
            growth: 0,
            active: true,
            health,
        }
    }

    #[test]
    fn expand_stays_on_the_board() {
        // Every cell, one ring out, may only ever produce cells of the board.
        for k in 0..CELLS {
            let ring = Grid::expand(1u128 << k);
            assert_eq!(ring & !Grid::FULL, 0, "cell {k} exited the board");
            let p = point(k);
            for (dx, dy) in [(1, 0), (-1, 0), (0, 1), (0, -1)] {
                let (x, y) = (p.x + dx, p.y + dy);
                let inside = (0..SIDE).contains(&x) && (0..SIDE).contains(&y);
                let bit = if inside {
                    1u128 << index(Point { x, y })
                } else {
                    0
                };
                assert_eq!(ring & bit, bit, "cell {k} direction {dx},{dy}");
            }
        }
    }

    #[test]
    fn timeline_frees_the_tail_first() {
        let head = Point { x: 5, y: 5 };
        let body = [
            Point { x: 4, y: 5 },
            Point { x: 3, y: 5 },
            Point { x: 2, y: 5 },
        ];
        let other = [Point { x: 0, y: 0 }, Point { x: 0, y: 1 }];
        let a = proj(head, &body, 90);
        let b = proj(Point { x: 0, y: 0 }, &other[1..], 90);
        let mut timeline = Timeline::new();
        timeline.build(&a, &b);
        // Length 4: the head is still held after three moves and free at four,
        // which is the last bucket the timeline stores.
        assert_eq!(timeline.max_len, 4);
        assert_ne!(timeline.blocked(3) & Grid::bit(head), 0);
        assert_eq!(timeline.blocked(4) & Grid::bit(head), 0);
        let tail = Grid::bit(Point { x: 2, y: 5 });
        let before_tail = Grid::bit(Point { x: 3, y: 5 });
        // `blocked(t)` holds the cells still occupied after t moves, so the
        // tail clears at one and the segment before it at two.
        assert_ne!(timeline.blocked(0) & tail, 0);
        assert_eq!(timeline.blocked(1) & tail, 0);
        assert_ne!(timeline.blocked(1) & before_tail, 0);
        assert_eq!(timeline.blocked(2) & before_tail, 0);
    }

    #[test]
    fn open_board_voronoi_splits_the_grid() {
        let a = proj(Point { x: 0, y: 5 }, &[Point { x: 0, y: 4 }], 90);
        let b = proj(
            Point { x: 10, y: 5 },
            &[Point { x: 10, y: 4 }, Point { x: 10, y: 3 }],
            90,
        );
        let mut timeline = Timeline::new();
        timeline.build(&a, &b);
        let vor = voronoi(&timeline, 0, 0, &a, &b);
        // The longer snake takes the tie column; both reach the whole board.
        assert_eq!(
            vor.area[0] + vor.area[1],
            CELLS as i32 - 2,
            "{:?}",
            vor.area
        );
        assert!(vor.area[1] > vor.area[0], "{:?}", vor.area);
    }

    /// The trap term fires on the solo flood, so the flood has to stop at a
    /// wall that never frees: on an open board every cell is reachable, and a
    /// head boxed in by hazards reaches nothing.
    #[test]
    fn the_solo_flood_stops_at_permanent_walls() {
        let timeline = Timeline::new();
        let head = Point { x: 0, y: 0 };
        assert_eq!(
            solo(&timeline, 0, head, 0, CELLS as i32).0,
            CELLS as i32 - 1
        );

        let wall = Grid::bit(Point { x: 1, y: 0 }) | Grid::bit(Point { x: 0, y: 1 });
        assert_eq!(solo(&timeline, wall, head, 0, CELLS as i32).0, 0);
    }

    /// Length is the term Apex wins on, so it has to dominate a single pellet
    /// in the mid-game: 120 per segment against the food term's 10 per step.
    /// The slack term must be free when there is room and must bite when the
    /// region holds less than two body lengths, otherwise it is just a faster
    /// way to lose.
    #[test]
    fn slack_pays_only_for_a_crowded_region() {
        let plain = Weights {
            slack: 0,
            ..Weights::APEX
        };
        let base = Weights {
            slack: 400,
            ..Weights::APEX
        };
        assert_eq!(slack_penalty(&plain, 20, 25), 0, "off means free");
        assert_eq!(slack_penalty(&base, 20, 40), 0, "two lengths is enough");
        assert_eq!(slack_penalty(&base, 20, 60), 0, "more room is not cheaper");
        assert_eq!(slack_penalty(&base, 20, 20), 400 * 20, "no spare room");
        assert_eq!(slack_penalty(&base, 20, 30), 400 * 10, "half the slack");
        assert!(
            slack_penalty(&base, 20, 19) == 0,
            "trapped_me owns that case"
        );

        let board = Board {
            width: SIDE,
            height: SIDE,
            food: vec![],
            hazards: vec![],
            turn: 60,
            snakes: vec![],
        };
        let rival = [Point { x: 9, y: 0 }, Point { x: 10, y: 0 }];
        let them = proj(Point { x: 9, y: 1 }, &rival, 90);
        let short = [Point { x: 5, y: 6 }, Point { x: 5, y: 5 }];
        let open = proj(Point { x: 5, y: 7 }, &short, 90);
        assert_eq!(
            evaluate(&board, &open, &them, 0, &Weights::APEX),
            evaluate(&board, &open, &them, 0, &base),
            "an open board must be untouched"
        );
    }

    #[test]
    fn a_segment_is_worth_more_than_food_distance() {
        let board = Board {
            width: SIDE,
            height: SIDE,
            food: vec![Point { x: 5, y: 6 }],
            hazards: vec![],
            turn: 60,
            snakes: vec![],
        };
        let long = [
            Point { x: 4, y: 5 },
            Point { x: 3, y: 5 },
            Point { x: 2, y: 5 },
        ];
        let rival = [Point { x: 9, y: 1 }, Point { x: 9, y: 0 }];
        let them = proj(Point { x: 9, y: 2 }, &rival, 90);
        let big = proj(Point { x: 5, y: 5 }, &long, 90);
        let score = evaluate(&board, &big, &them, 0, &Weights::APEX).unwrap();
        let shorter = proj(Point { x: 5, y: 5 }, &long[1..], 90);
        let less = evaluate(&board, &shorter, &them, 0, &Weights::APEX).unwrap();
        assert!(score > less + 100, "{score} vs {less}");
    }
}
