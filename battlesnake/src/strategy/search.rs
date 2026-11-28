use std::time::{Duration, Instant};

use super::{
    Board, Direction, Experiment, Outcome, Point, Policy, Projection, Snake, apex, project, space,
};

const TERMINAL: i32 = 100_000;
// Value of one extra surviving ply when a game is decided. With at most 24
// plies the terminal band stays far from `WINDOW_LOW`/`WINDOW_HIGH`.
const LATE: i32 = 1_000;
// Half-width of the aspiration window. Our scores run in the thousands (a
// segment is worth 120, a trapped snake 3000), so this is one real threat.
const WINDOW_SPAN: i32 = 1_500;
// Half-open search window around every score the evaluator can produce.
const WINDOW_LOW: i32 = -TERMINAL - 1;
const WINDOW_HIGH: i32 = TERMINAL + 1;
const NODE_LIMIT: usize = 272; // 16 joint moves + 16×16 for depth two.
// Clock reads per `TICK_STRIDE` ticks. `tick` runs once per joint-move edge —
// sixteen times per node at depth two — and one `Instant::now` costs about as
// much as a leaf's bookkeeping. Reading the clock every stride still stops the
// search within a stride of nodes of the deadline, a few microseconds at the
// measured 6-7 M ticks/s, and the root keeps its own exact check.
const TICK_STRIDE: u32 = 64;

/// Reusable boards and bodies so a node never allocates in steady state.
#[derive(Default)]
struct Scratch {
    pool: Vec<Board>,
}

impl Scratch {
    fn take(&mut self) -> Board {
        self.pool.pop().unwrap_or_else(|| Board {
            width: 0,
            height: 0,
            food: Vec::new(),
            hazards: Vec::new(),
            turn: 0,
            snakes: Vec::new(),
        })
    }

    fn give(&mut self, mut board: Board) {
        board.food.clear();
        board.hazards.clear();
        self.pool.push(board);
    }
}

// Two plies per our-move layer, so eight layers fit the array.
// Deepest iteration any arm may run: a small endgame is worth solving exactly,
// and two single-move layers per depth.
const MAX_DEPTH: u8 = 64;
const PLIES: usize = 2 * MAX_DEPTH as usize + 1;

struct Env {
    budget: Budget,
    scratch: Scratch,
    // The move that last forced a cutoff at this ply, stored as index + 1 so
    // zero means "nothing remembered". Ordering is the only thing it changes.
    killer: [u8; PLIES],
    // Best root move of the last completed iteration, so the next one tries it
    // first. `None` keeps the static order, which is what the default uses.
    root_best: Option<usize>,
    // Root value of a stopped iteration over the moves that did finish, when
    // the window was wide enough for those values to be exact.
    root_partial: Option<(i32, Direction)>,
}

impl Env {
    fn new(budget: Budget) -> Self {
        Self {
            budget,
            scratch: Scratch::default(),
            killer: [0; PLIES],
            root_best: None,
            root_partial: None,
        }
    }

    fn remember(&mut self, ply: usize, index: usize) {
        if self.budget.killers && ply < PLIES {
            self.killer[ply] = index as u8 + 1;
        }
    }

    fn recall(&self, ply: usize) -> Option<usize> {
        self.budget
            .killers
            .then(|| self.killer.get(ply).copied())
            .flatten()
            .filter(|&k| k > 0)
            .map(|k| usize::from(k - 1))
    }
}

#[derive(Clone, Copy)]
struct Budget {
    until: Option<Instant>,
    ordered: bool,
    order_moves: bool,
    killers: bool,
    forced: u8,
    #[cfg(test)]
    exhaustive: bool,
    left: usize,
    eval: Option<Experiment>,
    /// Value a terminal score by how long the game lasted, so the search never
    /// treats "die now" and "die in twelve plies" as the same result.
    defer: bool,
    /// Search each iteration inside a window around the previous score and
    /// retry wide when it fails, and start the root with the previous best move.
    narrow: bool,
    /// Keep what a stopped root iteration proved: the previous best is searched
    /// first, so any later move that scores above it is a genuine improvement.
    partial: bool,
    /// Extend the leaf while the heads are close, chaining up to `forced`
    /// times, instead of waiting for a forced move.
    contact: bool,
    /// Ticks left before the next clock read; zero means "read it now".
    tock: u32,
}

impl Budget {
    fn expired(&self) -> bool {
        self.until.is_some_and(|until| Instant::now() >= until)
    }

    // Tests can ask for the unpruned tree so a pruned result is always checked
    // against the exhaustive one.
    fn prunes(&self) -> bool {
        #[cfg(test)]
        {
            !self.exhaustive
        }
        #[cfg(not(test))]
        {
            true
        }
    }

    fn tick(&mut self) -> Option<()> {
        if self.left == 0 {
            return None;
        }
        if self.tock == 0 {
            if self.expired() {
                return None;
            }
            self.tock = TICK_STRIDE - 1;
        } else {
            self.tock -= 1;
        }
        self.left -= 1;
        Some(())
    }

    /// The coarse form of `expired`, sharing the countdown with `tick`: it only
    /// reads the clock on the tick that `tick` would have read it on and says
    /// "no" otherwise. Below the root that is enough — `tick` runs at least
    /// once per child, so a node that finishes between two reads is at most one
    /// stride closer to the deadline than before, and the root itself keeps the
    /// exact check.
    fn late(&mut self) -> bool {
        if self.tock != 0 {
            return false;
        }
        self.tock = TICK_STRIDE - 1;
        self.expired()
    }
}

#[derive(Clone, Copy)]
pub(super) struct Plan {
    depth: u8,
    timeout_ms: u64,
    nodes: usize,
    budget_cap_ms: u64,
    ordered: bool,
    order_moves: bool,
    killers: bool,
    forced: u8,
    eval: Option<Experiment>,
    defer: bool,
    narrow: bool,
    partial: bool,
    /// Extend the leaf while the heads are within contact distance, not only
    /// when a side is forced. See `Experiment::ApexContact`.
    contact: bool,
}

impl Plan {
    pub(super) fn from_policy(policy: Policy) -> Option<Self> {
        let (depth, timeout_ms, nodes, cap_ms, eval, order_moves) = match policy {
            Policy::Search { depth, timeout_ms } => {
                (depth, timeout_ms, NODE_LIMIT, 100, None, false)
            }
            Policy::Experiment {
                profile,
                timeout_ms,
            } => match profile {
                Experiment::D3 => (3, timeout_ms, 4096, 100, None, false),
                Experiment::D4 | Experiment::D4Ordered => (4, timeout_ms, 4096, 100, None, false),
                Experiment::D4Voronoi => (4, timeout_ms, 4096, 100, Some(profile), false),
                Experiment::FoodVoronoi => (4, timeout_ms, 4096, 100, Some(profile), false),
                Experiment::D5Voronoi => (5, timeout_ms, 24_576, 100, Some(profile), false),
                Experiment::D5FoodVoronoi => (5, timeout_ms, 24_576, 100, Some(profile), false),
                Experiment::DeepVoronoi => (6, timeout_ms, 200_000, 180, Some(profile), false),
                Experiment::DeepFoodVoronoi => (6, timeout_ms, 200_000, 180, Some(profile), false),
                Experiment::MoveOrderVoronoi => (4, timeout_ms, 4096, 100, Some(profile), true),
                Experiment::KillerVoronoi => (4, timeout_ms, 4096, 100, Some(profile), true),
                Experiment::KillerDeepVoronoi => (6, timeout_ms, 200_000, 180, Some(profile), true),
                Experiment::KillerD8Voronoi => (8, timeout_ms, 400_000, 180, Some(profile), true),
                Experiment::KillerD8RawVoronoi => {
                    (8, timeout_ms, 400_000, 180, Some(profile), true)
                }
                Experiment::KillerD8MobVoronoi => {
                    (8, timeout_ms, 400_000, 180, Some(profile), true)
                }
                Experiment::KillerD10Voronoi => (10, timeout_ms, 800_000, 180, Some(profile), true),
                // The depth cap is deliberately far above what the clock allows
                // in the mid-game: a nearly empty board is cheap to solve, and
                // the node cap plus the deadline bound the cost either way.
                Experiment::ApexVoronoi
                | Experiment::ApexLate
                | Experiment::ApexNarrow
                | Experiment::ApexFast
                | Experiment::ApexPress
                | Experiment::ApexContact
                | Experiment::ApexMob => {
                    (MAX_DEPTH, timeout_ms, 1_600_000, 180, Some(profile), true)
                }
                // The same arm with the budget as the only variable: the arena
                // tail prices 180 ms in timeouts, so the panel has to price the
                // cheaper points before either becomes the default.
                Experiment::ApexLate165 => {
                    (MAX_DEPTH, timeout_ms, 1_600_000, 165, Some(profile), true)
                }
                Experiment::ApexLate150 => {
                    (MAX_DEPTH, timeout_ms, 1_600_000, 150, Some(profile), true)
                }
                Experiment::ApexSlack => {
                    (MAX_DEPTH, timeout_ms, 1_600_000, 165, Some(profile), true)
                }
                // Same engine, more of the clock: 180 ms completes ten plies and
                // 250 ms completes eleven on the mid-game fixtures.
                Experiment::ApexTime | Experiment::ApexPartial => {
                    (MAX_DEPTH, timeout_ms, 1_600_000, 250, Some(profile), true)
                }
                Experiment::KillerD10MobVoronoi
                | Experiment::KillerD10TrapVoronoi
                | Experiment::KillerD10GrowVoronoi
                | Experiment::KillerD10RelMobVoronoi
                | Experiment::KillerD10Trap2Voronoi => {
                    (10, timeout_ms, 800_000, 180, Some(profile), true)
                }
                Experiment::DeepSpaceVoronoi
                | Experiment::DeepMobilityVoronoi
                | Experiment::DeepMobForced => (6, timeout_ms, 200_000, 180, Some(profile), true),
                Experiment::MoveOrderFoodVoronoi => {
                    (5, timeout_ms, 24_576, 100, Some(profile), true)
                }
                Experiment::Forced1 => (2, timeout_ms, 4096, 100, None, false),
                Experiment::Escape
                | Experiment::Territory
                | Experiment::Choke
                | Experiment::FoodRace
                | Experiment::FoodExit => (2, timeout_ms, NODE_LIMIT, 100, Some(profile), false),
            },
            _ => return None,
        };
        Some(Self {
            depth,
            timeout_ms,
            nodes,
            budget_cap_ms: cap_ms,
            order_moves,
            killers: matches!(
                policy,
                Policy::Experiment {
                    profile: Experiment::KillerVoronoi
                        | Experiment::KillerDeepVoronoi
                        | Experiment::KillerD8Voronoi
                        | Experiment::KillerD8RawVoronoi
                        | Experiment::DeepSpaceVoronoi
                        | Experiment::DeepMobilityVoronoi
                        | Experiment::DeepMobForced
                        | Experiment::KillerD8MobVoronoi
                        | Experiment::KillerD10Voronoi
                        | Experiment::KillerD10MobVoronoi
                        | Experiment::KillerD10TrapVoronoi
                        | Experiment::KillerD10GrowVoronoi
                        | Experiment::KillerD10RelMobVoronoi
                        | Experiment::KillerD10Trap2Voronoi
                        | Experiment::ApexVoronoi
                        | Experiment::ApexLate
                        | Experiment::ApexLate165
                        | Experiment::ApexLate150
                        | Experiment::ApexSlack
                        | Experiment::ApexMob
                        | Experiment::ApexNarrow
                        | Experiment::ApexFast
                        | Experiment::ApexPress
                        | Experiment::ApexTime
                        | Experiment::ApexPartial
                        | Experiment::ApexContact,
                    ..
                }
            ),
            ordered: matches!(
                policy,
                Policy::Experiment {
                    profile: Experiment::D4Ordered
                        | Experiment::D4Voronoi
                        | Experiment::D5Voronoi
                        | Experiment::FoodVoronoi
                        | Experiment::D5FoodVoronoi
                        | Experiment::DeepVoronoi
                        | Experiment::DeepFoodVoronoi
                        | Experiment::MoveOrderVoronoi
                        | Experiment::MoveOrderFoodVoronoi
                        | Experiment::KillerVoronoi
                        | Experiment::KillerDeepVoronoi
                        | Experiment::KillerD8Voronoi
                        | Experiment::KillerD8RawVoronoi
                        | Experiment::DeepSpaceVoronoi
                        | Experiment::DeepMobilityVoronoi
                        | Experiment::DeepMobForced
                        | Experiment::KillerD8MobVoronoi
                        | Experiment::KillerD10Voronoi
                        | Experiment::KillerD10MobVoronoi
                        | Experiment::KillerD10TrapVoronoi
                        | Experiment::KillerD10GrowVoronoi
                        | Experiment::KillerD10RelMobVoronoi
                        | Experiment::KillerD10Trap2Voronoi
                        | Experiment::ApexVoronoi
                        | Experiment::ApexLate
                        | Experiment::ApexLate165
                        | Experiment::ApexLate150
                        | Experiment::ApexSlack
                        | Experiment::ApexMob
                        | Experiment::ApexNarrow
                        | Experiment::ApexFast
                        | Experiment::ApexPress
                        | Experiment::Forced1
                        | Experiment::ApexTime
                        | Experiment::ApexPartial
                        | Experiment::ApexContact,
                    ..
                }
            ),
            forced: match policy {
                Policy::Experiment {
                    profile: Experiment::Forced1,
                    ..
                } => 1,
                Policy::Experiment {
                    profile:
                        Experiment::DeepMobForced | Experiment::ApexPress | Experiment::ApexContact,
                    ..
                } => 2,
                _ => 0,
            },
            eval,
            defer: matches!(
                policy,
                Policy::Experiment {
                    profile: Experiment::ApexLate
                        | Experiment::ApexLate165
                        | Experiment::ApexLate150
                        | Experiment::ApexSlack
                        | Experiment::ApexFast
                        | Experiment::ApexPress
                        | Experiment::ApexTime
                        | Experiment::ApexPartial
                        | Experiment::ApexContact,
                    ..
                }
            ),
            narrow: matches!(
                policy,
                Policy::Experiment {
                    profile: Experiment::ApexNarrow | Experiment::ApexFast,
                    ..
                }
            ),
            partial: matches!(
                policy,
                Policy::Experiment {
                    profile: Experiment::ApexPartial,
                    ..
                }
            ),
            contact: matches!(
                policy,
                Policy::Experiment {
                    profile: Experiment::ApexContact,
                    ..
                }
            ),
        })
    }
}

pub struct SearchStats {
    pub depth: u8,
    pub nodes: usize,
    pub micros: u128,
    pub stop: &'static str,
}

impl Default for SearchStats {
    fn default() -> Self {
        Self {
            depth: 0,
            nodes: 0,
            micros: 0,
            stop: "not-searched",
        }
    }
}

/// Optional ceiling on the search budget, in milliseconds.
///
/// The per-policy cap is a fixed number tuned for a quiet single core; a host
/// gives each move its own `game.timeout` and never banks unused time, so the
/// cap is the only thing standing between the engine and the deadline. The
/// override exists to measure what a different cap buys before it becomes a
/// policy default: unset means every policy keeps its own number.
fn budget_override() -> Option<u64> {
    static OVERRIDE: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    *OVERRIDE.get_or_init(|| {
        std::env::var("SNAKE_BUDGET_MS")
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
    })
}

/// Optional node cap, so a structural change can be compared on a fixed amount
/// of work instead of a fixed amount of time. With the clock out of the loop
/// the stopping point no longer depends on how fast the build is, which is the
/// only way "the decisions did not change" can be tested across two binaries:
/// a build that is 5% faster finishes more iterations in the same millisecond
/// and legitimately plays differently.
fn nodes_override() -> Option<usize> {
    static OVERRIDE: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    *OVERRIDE.get_or_init(|| {
        std::env::var("SNAKE_NODES")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
    })
}

pub(super) fn select(
    board: &Board,
    snakes: [&Snake; 2],
    damage: i32,
    plan: Plan,
    fallback: Direction,
    stats: &mut SearchStats,
) -> Direction {
    let start = Instant::now();
    let cap = budget_override().unwrap_or(plan.budget_cap_ms);
    let ms = plan.timeout_ms.saturating_sub(20).min(cap);
    let nodes = nodes_override().unwrap_or(plan.nodes);
    if ms == 0 {
        stats.stop = "short-timeout";
        return fallback;
    }
    let result = iterate(
        board,
        snakes,
        damage,
        plan,
        fallback,
        Budget {
            until: Some(start + Duration::from_millis(ms)),
            ordered: plan.ordered,
            order_moves: plan.order_moves,
            killers: plan.killers,
            forced: plan.forced,
            #[cfg(test)]
            exhaustive: false,
            left: nodes,
            eval: plan.eval,
            defer: plan.defer,
            narrow: plan.narrow,
            partial: plan.partial,
            contact: plan.contact,
            tock: 0,
        },
        stats,
    );
    stats.micros = start.elapsed().as_micros();
    result
}

fn iterate(
    board: &Board,
    snakes: [&Snake; 2],
    damage: i32,
    plan: Plan,
    fallback: Direction,
    budget: Budget,
    stats: &mut SearchStats,
) -> Direction {
    let limit = budget.left;
    let narrow = budget.narrow;
    let mut env = Env::new(budget);
    let mut best = fallback;
    let mut reached: Option<i32> = None;
    stats.stop = "complete";
    for depth in 1..=plan.depth {
        // A narrow window around the previous score cuts most of the tree; if it
        // fails the iteration is repeated wide, so the value is never guessed.
        let span = if env.budget.defer {
            WINDOW_SPAN + LATE * i32::from(depth)
        } else {
            WINDOW_SPAN
        };
        let mut window = match reached.filter(|_| narrow) {
            Some(value) => Window::around(value, span),
            None => Window::FULL,
        };
        let mut finished = None;
        env.root_partial = None;
        while let Some((value, direction)) =
            minimax_window(board, snakes, damage, depth, true, &mut env, window)
        {
            let failed = narrow
                && window.alpha > WINDOW_LOW
                && (value <= window.alpha || value >= window.beta);
            if failed {
                window = Window::FULL;
                continue;
            }
            finished = Some((value, direction));
            break;
        }
        match finished {
            Some((value, direction)) => {
                best = direction;
                reached = Some(value);
                env.root_best = Direction::ALL.iter().position(|d| *d == direction);
                stats.depth = depth;
            }
            None => {
                stats.stop = if env.budget.expired() {
                    "deadline"
                } else {
                    "nodes"
                };
                // A stopped iteration is not worthless: with a wide window the
                // moves that did finish carry exact values, so their best beats
                // the last completed depth's answer whenever it is higher.
                if let Some((_, direction)) = env.root_partial.take() {
                    best = direction;
                    stats.stop = if stats.stop == "deadline" {
                        "deadline-partial"
                    } else {
                        "nodes-partial"
                    };
                }
                break;
            }
        }
    }
    stats.nodes = limit - env.budget.left;
    best
}

// Only the minimizer's reply order changes. Equal outcomes keep direction order.
fn replies(row: [Outcome; 4], ordered: bool) -> [usize; 4] {
    let mut order = [0, 1, 2, 3];
    if ordered {
        for i in 1..order.len() {
            let mut j = i;
            while j > 0 && row[order[j]] < row[order[j - 1]] {
                order.swap(j, j - 1);
                j -= 1;
            }
        }
    }
    order
}

// Best guaranteed outcome first: with alpha cutoffs the strongest row is tried
// before the weak ones, so later rows are abandoned earlier.
fn moves(worst: &[Outcome; 4], ordered: bool) -> [usize; 4] {
    let mut order = [0, 1, 2, 3];
    if ordered {
        for i in 1..order.len() {
            let mut j = i;
            while j > 0 && worst[order[j]] > worst[order[j - 1]] {
                order.swap(j, j - 1);
                j -= 1;
            }
        }
    }
    order
}

// Ordering only: the remembered move is tried first, the rest keep their order.
fn first(remembered: Option<usize>, mut order: [usize; 4]) -> [usize; 4] {
    if let Some(k) = remembered
        && let Some(pos) = order.iter().position(|&j| j == k)
    {
        order[..=pos].rotate_right(1);
    }
    order
}

// The unpruned-window entry point is what the tests call; production always
// goes through `minimax_window` with the window the iteration chose.
#[cfg(test)]
fn minimax(
    board: &Board,
    snakes: [&Snake; 2],
    damage: i32,
    depth: u8,
    root: bool,
    env: &mut Env,
) -> Option<(i32, Direction)> {
    minimax_window(board, snakes, damage, depth, root, env, Window::FULL)
}

fn minimax_window(
    board: &Board,
    [ours, theirs]: [&Snake; 2],
    damage: i32,
    depth: u8,
    root: bool,
    env: &mut Env,
    window: Window,
) -> Option<(i32, Direction)> {
    let frame = Frame {
        board,
        damage,
        depth,
        top: depth,
    };
    search_root(frame, [ours, theirs], root, env, window.alpha, window.beta)
}

// The fail-soft bounds of one node, bundled so the entry point keeps to the
// argument limit.
#[derive(Clone, Copy)]
struct Window {
    alpha: i32,
    beta: i32,
}

impl Window {
    const FULL: Window = Window {
        alpha: WINDOW_LOW,
        beta: WINDOW_HIGH,
    };

    /// A window around the previous score. With ply-weighted terminals the
    /// score legitimately moves by `LATE` per ply between iterations, so the
    /// span has to cover that or every iteration fails and pays twice.
    fn around(value: i32, span: i32) -> Self {
        Self {
            alpha: value - span,
            beta: value + span,
        }
    }
}

// Everything a node inherits from its parent except the window itself.
#[derive(Clone, Copy)]
struct Frame<'a> {
    board: &'a Board,
    damage: i32,
    depth: u8,
    // Layers left when the search started, so `top - depth` is the ply.
    top: u8,
}

impl Frame<'_> {
    fn ply(&self, replies: bool) -> usize {
        let level = usize::from(self.top - self.depth);
        2 * level + usize::from(replies)
    }
}

fn search_root(
    frame: Frame<'_>,
    [ours, theirs]: [&Snake; 2],
    root: bool,
    env: &mut Env,
    alpha: i32,
    beta: i32,
) -> Option<(i32, Direction)> {
    let a = Direction::ALL.map(|d| project(frame.board, ours, d, frame.damage));
    let b = Direction::ALL.map(|d| project(frame.board, theirs, d, frame.damage));
    let rows = outcomes(frame.board, &a, &b);
    search_rows(frame, [&a, &b], root, env, rows, alpha, beta)
}

/// One projection reduced to what a collision test needs. The body is a bit
/// set instead of a slice, because the sixteen tests below are the hottest
/// inner loop in the search: they used to scan both bodies linearly, four
/// times per pair, which cost more than the leaf evaluation itself.
#[derive(Clone, Copy)]
struct Occupancy {
    body: u128,
    head: u128,
    len: usize,
    active: bool,
}

impl Occupancy {
    /// `None` when the board does not fit in one `u128`; the caller then keeps
    /// the slice-based predicate. A head off the board is always a loss and
    /// needs no mask, which is also the only way an index could go negative.
    fn of(board: &Board, p: &Projection<'_>) -> Option<Self> {
        let cells = u64::from(board.width.max(0) as u32) * u64::from(board.height.max(0) as u32);
        if cells == 0 || cells > 128 || !board.contains(p.head) {
            return None;
        }
        let width = board.width as u32;
        let index = |q: Point| 1u128 << ((q.y as u32 * width) + q.x as u32);
        let mut body = 0u128;
        for &q in p.retained {
            body |= index(q);
        }
        // Feeding duplicates the tail, and a one-segment snake that eats has no
        // retained segment, so its own head is the whole body.
        if p.retained.is_empty() && p.growth > 0 {
            body |= index(p.head);
        }
        Some(Self {
            body,
            head: index(p.head),
            len: p.len(),
            active: p.active,
        })
    }

    fn survives(self, other: Self) -> bool {
        self.active
            && self.body & self.head == 0
            && (!other.active
                || (other.body & self.head == 0
                    && (self.head != other.head || self.len > other.len)))
    }
}

fn outcome_of(ours: &Projection<'_>, theirs: &Projection<'_>) -> Outcome {
    match (ours.survives(theirs), theirs.survives(ours)) {
        (true, false) => Outcome::Win,
        (true, true) => Outcome::Ongoing,
        (false, false) => Outcome::Draw,
        (false, true) => Outcome::Loss,
    }
}

fn outcomes(board: &Board, a: &[Projection<'_>; 4], b: &[Projection<'_>; 4]) -> [[Outcome; 4]; 4] {
    let mine: [Option<Occupancy>; 4] = std::array::from_fn(|i| Occupancy::of(board, &a[i]));
    let theirs: [Option<Occupancy>; 4] = std::array::from_fn(|j| Occupancy::of(board, &b[j]));
    let rank = |pair: (bool, bool)| match pair {
        (true, false) => Outcome::Win,
        (true, true) => Outcome::Ongoing,
        (false, false) => Outcome::Draw,
        (false, true) => Outcome::Loss,
    };
    std::array::from_fn(|i| {
        std::array::from_fn(|j| match (mine[i], theirs[j]) {
            (Some(mine), Some(theirs)) => rank((mine.survives(theirs), theirs.survives(mine))),
            _ => outcome_of(&a[i], &b[j]),
        })
    })
}

/// Grid distance between two heads, the measure the contact extension uses.
fn manhattan(a: Point, b: Point) -> i32 {
    (a.x - b.x).abs() + (a.y - b.y).abs()
}

fn constrained(rows: &[[Outcome; 4]; 4]) -> bool {
    rows.iter()
        .filter(|r| r.iter().all(|&o| o != Outcome::Loss))
        .count()
        <= 1
        || (0..4)
            .filter(|&j| rows.iter().all(|r| r[j] != Outcome::Win))
            .count()
            <= 1
}

// Our layer: maximise over our four moves of the opponent's best answer.
fn search_rows(
    frame: Frame<'_>,
    [a, b]: [&[Projection<'_>; 4]; 2],
    root: bool,
    env: &mut Env,
    rows: [[Outcome; 4]; 4],
    mut alpha: i32,
    beta: i32,
) -> Option<(i32, Direction)> {
    let worst = rows.map(|row| row.into_iter().min().expect("four replies"));
    let guard = worst.into_iter().max().expect("four moves");
    let ply = frame.ply(false);
    let mut best = (WINDOW_LOW, Direction::Up);
    // A stopped iteration can still be used when the values it produced are
    // exact, and a value is exact only inside a full window: with a narrow
    // window a failed move reports a bound, not its score.
    let partial = root && env.budget.partial && alpha == WINDOW_LOW && beta == WINDOW_HIGH;
    let mut done = false;
    // The root keeps its static order: reordering it would only change which
    // of two equally valued moves is reported, not the value itself. The
    // partial rule needs the previous best first, so anything that beats it
    // after the stop is an improvement rather than a tie.
    let remembered = if root {
        (env.budget.narrow || env.budget.partial)
            .then_some(env.root_best)
            .flatten()
    } else {
        env.recall(ply)
    };
    // A move whose best outcome is worse than the best row cannot be worth a
    // node: `Outcome::Loss` is a proven immediate death and every row above it
    // survives at least one ply. Only the all-losing case keeps every move, so
    // the deepest death is still compared. Same rule as Apex's `safe_moves`.
    for i in first(remembered, moves(&worst, env.budget.order_moves)) {
        let direction = Direction::ALL[i];
        // Below the root a row with a proven death in it cannot be the best:
        // every other row survives this ply, and surviving already scores above
        // a terminal loss. Only `Outcome::Loss` may be dropped, because a
        // one-ply outcome is not a lower bound on the value further down. The
        // root keeps its frozen rule so the default's tie-breaks do not move.
        let skip = if root {
            worst[i] != guard
        } else {
            worst[i] == Outcome::Loss && guard != Outcome::Loss
        };
        if skip {
            continue;
        }
        let mut value = match search_replies(frame, &a[i], b, env, rows[i], alpha, beta) {
            Some(value) => value,
            None => {
                if partial && done {
                    env.root_partial = Some(best);
                }
                return None;
            }
        };
        value = value.max(WINDOW_LOW);
        done = true;
        if value > best.0 {
            best = (value, direction);
        }
        // Fail-soft: a row that already beats the window makes the rest moot,
        // and the bound it reports is enough for our callers.
        if env.budget.prunes() && best.0 >= beta {
            env.remember(ply, i);
            break;
        }
        alpha = alpha.max(best.0);
    }
    // Below the root the clock is read once per stride, so a node that finishes
    // between two reads can be one stride late; only the root decides whether an
    // iteration counts as finished, so only the root has to be exact.
    let late = if root {
        env.budget.expired()
    } else {
        env.budget.late()
    };
    if late {
        // Every value in `best` came from a finished move, so it is still a
        // lower bound on this depth and beats the shallower answer.
        if partial && done {
            env.root_partial = Some(best);
        }
        return None;
    }
    Some(best)
}

// Their layer: minimise over their four replies. The window handed to each
// child is what lets a deep node stop without finishing its own subtree.
fn search_replies(
    frame: Frame<'_>,
    a: &Projection<'_>,
    b: &[Projection<'_>; 4],
    env: &mut Env,
    row: [Outcome; 4],
    alpha: i32,
    mut beta: i32,
) -> Option<i32> {
    let mut value = WINDOW_HIGH;
    let ply = frame.ply(true);
    for j in first(env.recall(ply), replies(row, env.budget.ordered)) {
        let result = row[j];
        env.budget.tick()?;
        // `ply` counts the single layers played so far, so a later result is
        // worth up to `LATE` per layer less (win) or more (loss).
        let keep = if env.budget.defer {
            LATE * ply as i32
        } else {
            0
        };
        let score = match result {
            Outcome::Win => TERMINAL - keep,
            Outcome::Draw => 0,
            Outcome::Loss => -TERMINAL + keep,
            Outcome::Ongoing if frame.depth > 1 => {
                let next = successor(frame.board, a, &b[j], &mut env.scratch);
                let child = Frame {
                    board: &next,
                    damage: frame.damage,
                    depth: frame.depth - 1,
                    top: frame.top,
                };
                let value = search_root(
                    child,
                    [&next.snakes[0], &next.snakes[1]],
                    false,
                    env,
                    alpha,
                    beta,
                );
                env.scratch.give(next);
                value?.0
            }
            Outcome::Ongoing => leaf(frame, [a, &b[j]], env)?,
        };
        value = value.min(score);
        // No remaining reply can make this row better than the incumbent.
        if env.budget.prunes() && value <= alpha {
            env.remember(ply, j);
            break;
        }
        beta = beta.min(value);
    }
    Some(value)
}

fn leaf(frame: Frame<'_>, [a, b]: [&Projection<'_>; 2], env: &mut Env) -> Option<i32> {
    let damage = frame.damage;
    let extra = env.budget.forced;
    if extra > 0 {
        // Contact: a head within two cells means the position is not quiet, and
        // the static score cannot see a head-on, a trap or a one-cell gap. Those
        // decide the game exactly where the horizon falls, so the leaf becomes a
        // node again — one ply per extension, chained while `extra` lasts, two
        // extensions per line. The forced-move probe below never chains.
        // Narrow variant: only where the head race is actually losable, i.e. we
        // are not longer than the rival. See the reopening condition in
        // `2026-11-27-shapeshifter-quiescence-stability.md`.
        let near = env.budget.contact && manhattan(a.head, b.head) <= 2 && a.len() <= b.len();
        let next = successor(frame.board, a, b, &mut env.scratch);
        let a = Direction::ALL.map(|d| project(&next, &next.snakes[0], d, damage));
        let b = Direction::ALL.map(|d| project(&next, &next.snakes[1], d, damage));
        let rows = outcomes(&next, &a, &b);
        // Probe for quiescence: extend where either player has at most one
        // guaranteed non-loss move, or wherever the heads are in contact.
        if near || constrained(&rows) {
            let (depth, next_extra) = if env.budget.contact {
                (1, extra - 1)
            } else {
                (extra, 0)
            };
            env.budget.forced = next_extra;
            // The probe shares the leaf's ply, so its killers do not shadow a
            // real layer.
            let probe = Frame {
                board: &next,
                damage,
                depth,
                top: frame.top + depth,
            };
            let extended = search_rows(probe, [&a, &b], false, env, rows, WINDOW_LOW, WINDOW_HIGH);
            env.budget.forced = extra;
            return extended.map(|(score, _)| score);
        }
    }
    let board = frame.board;
    // The Apex arm replaces the whole leaf: its voronoi already reports the
    // food distances the classic leaf would compute separately.
    if matches!(
        env.budget.eval,
        Some(
            Experiment::ApexVoronoi
                | Experiment::ApexLate
                | Experiment::ApexLate165
                | Experiment::ApexLate150
                | Experiment::ApexSlack
                | Experiment::ApexMob
                | Experiment::ApexNarrow
                | Experiment::ApexFast
                | Experiment::ApexPress
                | Experiment::ApexTime
                | Experiment::ApexPartial
                | Experiment::ApexContact
        )
    ) {
        let weights = match env.budget.eval {
            Some(Experiment::ApexSlack) => apex::Weights::SLACK,
            Some(Experiment::ApexMob) => apex::Weights::MOB,
            _ => apex::Weights::active(),
        };
        if let Some(score) = apex::evaluate(board, a, b, damage, &weights) {
            return Some(score);
        }
    }
    let food = space::food_distances(board, [a, b], env.budget.eval);
    let base = evaluate_with_food(board, a, b, damage, food);
    Some(
        base + env
            .budget
            .eval
            .map_or(0, |mode| space::bonus(board, a, b, damage, mode)),
    )
}

fn successor(
    board: &Board,
    a: &Projection<'_>,
    b: &Projection<'_>,
    scratch: &mut Scratch,
) -> Board {
    fn materialize(snake: &mut Snake, p: &Projection<'_>) {
        snake.health = p.health;
        snake.body.clear();
        snake.body.push(p.head);
        snake.body.extend_from_slice(p.retained);
        snake
            .body
            .resize(p.len(), *snake.body.last().expect("head"));
    }
    let mut next = scratch.take();
    next.width = board.width;
    next.height = board.height;
    next.food.clear();
    next.food.extend(
        board
            .food
            .iter()
            .copied()
            .filter(|p| *p != a.head && *p != b.head),
    );
    next.hazards.clear();
    next.hazards.extend_from_slice(&board.hazards);
    if next.snakes.len() != 2 {
        next.snakes.clear();
        for _ in 0..2 {
            next.snakes.push(Snake {
                id: String::new(),
                health: 0,
                body: Vec::new(),
            });
        }
    }
    for (snake, p) in next.snakes.iter_mut().zip([a, b]) {
        materialize(snake, p);
    }
    next
}

fn evaluate_with_food(
    board: &Board,
    a: &Projection<'_>,
    b: &Projection<'_>,
    damage: i32,
    food_override: Option<[Option<i32>; 2]>,
) -> i32 {
    if let Some(masks) = space::leaf_masks(board, a, b, damage) {
        // The 11x11 profile uses the bit flood fill: one mask expansion per
        // layer instead of a per-cell queue.
        let score = |snake: &Projection<'_>, side: usize| {
            let (nearest, room, exits) = space::local_space(&masks, snake.head);
            let length = snake.len().min(128) as i32;
            let food = match food_override.map_or(nearest, |distances| distances[side]) {
                Some(d) if d <= snake.health => (25 - 2 * d).max(0),
                _ if snake.health <= 20 => -2 * (21 - snake.health),
                _ => 0,
            };
            42 * length + snake.health / 2 + food + room.min(32) / 2
                - 5 * (length + 2 - room).max(0)
                - 12 * (2 - exits).max(0)
        };
        return score(a, 0) - score(b, 1);
    }
    evaluate_with_food_array(board, a, b, damage, food_override)
}

// The array flood fill serves boards the 11x11 layout does not cover and stays
// as the readable reference the bit version is tested against.
fn evaluate_with_food_array(
    board: &Board,
    a: &Projection<'_>,
    b: &Projection<'_>,
    damage: i32,
    food_override: Option<[Option<i32>; 2]>,
) -> i32 {
    // Bounded local flood fills. Food on a hazard is a target, not a transit tile.
    // The search does not model replenishment, so no known food is not a loss.
    const BODY: u8 = 1;
    const FOOD: u8 = 2;
    const HAZARD: u8 = 4;
    const SMALL_CELLS: usize = 121; // 11x11, the competitive profile
    let needed = (board.width * board.height) as usize;
    let mut small = [0u8; SMALL_CELLS];
    let mut large = Vec::new();
    let cells: &mut [u8] = if needed <= SMALL_CELLS {
        &mut small[..needed]
    } else {
        large.resize(needed, 0);
        &mut large
    };
    let idx = |p: Point| (p.y * board.width + p.x) as usize;
    for &p in a
        .retained
        .iter()
        .chain(b.retained)
        .chain([&a.head, &b.head])
    {
        cells[idx(p)] = BODY;
    }
    for &p in &board.food {
        if board.contains(p) && p != a.head && p != b.head {
            cells[idx(p)] |= FOOD;
        }
    }
    if damage > 0 {
        for &p in &board.hazards {
            if board.contains(p) {
                cells[idx(p)] |= HAZARD;
            }
        }
    }
    let mut score = |snake: &Projection<'_>, visited: u8, side: usize| {
        let mut queue = Vec::with_capacity(cells.len().min(160));
        queue.push((snake.head, 0_i32));
        let mut cursor = 0;
        let mut nearest = None;
        let mut exits = 0;
        while cursor < queue.len() && cursor < 128 {
            let (p, d) = queue[cursor];
            cursor += 1;
            for dir in Direction::ALL {
                let n = dir.step(p);
                if !board.contains(n) {
                    continue;
                }
                let flags = &mut cells[idx(n)];
                if *flags & (BODY | visited) != 0 {
                    continue;
                }
                *flags |= visited;
                if *flags & FOOD != 0 {
                    nearest.get_or_insert(d + 1);
                }
                if *flags & HAZARD == 0 {
                    queue.push((n, d + 1));
                    exits += i32::from(d == 0);
                } else if *flags & FOOD != 0 {
                    exits += i32::from(d == 0);
                }
            }
        }
        let length = snake.len().min(128) as i32;
        let room = cursor as i32;
        let food = match food_override.map_or(nearest, |distances| distances[side]) {
            Some(d) if d <= snake.health => (25 - 2 * d).max(0),
            _ if snake.health <= 20 => -2 * (21 - snake.health),
            _ => 0,
        };
        42 * length + snake.health / 2 + food + room.min(32) / 2
            - 5 * (length + 2 - room).max(0)
            - 12 * (2 - exits).max(0)
    };
    score(a, 8, 0) - score(b, 16, 1)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::Value;

    /// The bit-set collision test must agree with the slice-based predicate on
    /// every pair: it is an optimisation for decisions that must not move.
    #[test]
    fn occupancy_masks_reproduce_the_slice_predicate() {
        let mut state = 0x2545_f491_4f6c_dd1du64;
        let mut next = |bound: u64| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state % bound
        };
        // 11x11 keeps the mask path, 13x11 pushes past 128 cells and must fall
        // back, and a 1-long snake exercises the tail-duplication branch.
        for (width, height) in [(11, 11), (13, 11), (7, 5)] {
            for _ in 0..200 {
                let cell = |k: u64| Point {
                    x: (k % u64::from(width as u32)) as i32,
                    y: (k / u64::from(width as u32)) as i32,
                };
                let bodies: [Vec<Point>; 2] = std::array::from_fn(|_| {
                    let len = 1 + next(4) as usize;
                    (0..len as u64)
                        .map(|_| cell(next((width * height) as u64)))
                        .collect()
                });
                let board = Board {
                    width,
                    height,
                    food: (0..next(3))
                        .map(|_| cell(next((width * height) as u64)))
                        .collect(),
                    hazards: vec![],
                    turn: 0,
                    snakes: (0..2)
                        .map(|i| Snake {
                            id: i.to_string(),
                            health: 1 + next(100) as i32,
                            body: bodies[i].clone(),
                        })
                        .collect(),
                };
                let a: [Projection<'_>; 4] = std::array::from_fn(|k| {
                    project(&board, &board.snakes[0], Direction::ALL[k], 14)
                });
                let b: [Projection<'_>; 4] = std::array::from_fn(|k| {
                    project(&board, &board.snakes[1], Direction::ALL[k], 14)
                });
                let fast = outcomes(&board, &a, &b);
                for i in 0..4 {
                    for j in 0..4 {
                        assert_eq!(fast[i][j], outcome_of(&a[i], &b[j]), "{width}x{height}");
                    }
                }
            }
        }
    }

    // The contact extension is the only arm that spends work on where the
    // heads are rather than on what the score says: with the heads two cells
    // apart the leaf has to become a node again, and with them far apart it has
    // to stay a leaf. A wiring mistake would show up as identical node counts.
    #[test]
    fn contact_extension_spends_nodes_only_near_heads() {
        let points =
            |xy: &[(i32, i32)]| xy.iter().map(|&(x, y)| Point { x, y }).collect::<Vec<_>>();
        let board = |gap: i32| Board {
            width: 11,
            height: 11,
            food: vec![],
            hazards: vec![],
            turn: 0,
            snakes: vec![
                Snake {
                    id: "a".into(),
                    health: 90,
                    body: points(&[(3, 5), (2, 5), (1, 5)]),
                },
                Snake {
                    id: "b".into(),
                    health: 90,
                    body: points(&[(3 + gap, 5), (4 + gap, 5), (5 + gap, 5)]),
                },
            ],
        };
        let spent = |gap: i32| {
            let b = board(gap);
            let mut env = Env::new(Budget {
                until: None,
                ordered: false,
                order_moves: false,
                killers: false,
                forced: 2,
                exhaustive: false,
                left: 1 << 18,
                eval: Some(Experiment::ApexLate),
                defer: true,
                narrow: false,
                partial: false,
                contact: true,
                tock: 0,
            });
            let before = env.budget.left;
            minimax(&b, [&b.snakes[0], &b.snakes[1]], 0, 1, true, &mut env).unwrap();
            before - env.budget.left
        };
        assert!(
            spent(2) > spent(6),
            "contact {} should outspend quiet {}",
            spent(2),
            spent(6)
        );
    }

    #[test]
    fn food_terms_distinguish_a_won_race_from_a_dead_end() {
        let board = |food: &[(i32, i32)], bodies: [&[(i32, i32)]; 2], health: [i32; 2]| {
            let points =
                |xy: &[(i32, i32)]| xy.iter().map(|&(x, y)| Point { x, y }).collect::<Vec<_>>();
            Board {
                width: 11,
                height: 11,
                food: points(food),
                hazards: vec![],
                turn: 0,
                snakes: (0..2)
                    .map(|i| Snake {
                        id: i.to_string(),
                        health: health[i],
                        body: points(bodies[i]),
                    })
                    .collect(),
            }
        };
        let test = |b: Board, race: Option<[Option<i32>; 2]>, exit: Option<[Option<i32>; 2]>| {
            let [a, c] = [0, 1].map(|i| Projection {
                head: b.snakes[i].body[0],
                retained: &b.snakes[i].body[1..],
                health: b.snakes[i].health,
                active: true,
                growth: 0,
            });
            for (profile, expected) in [(Experiment::FoodRace, race), (Experiment::FoodExit, exit)]
            {
                let distances = space::food_distances(&b, [&a, &c], Some(profile));
                let swapped = space::food_distances(&b, [&c, &a], Some(profile));
                assert_eq!(distances, expected);
                assert_eq!(swapped, expected.map(|[a, b]| [b, a]));
                assert_eq!(
                    evaluate_with_food(&b, &a, &c, 14, distances),
                    -evaluate_with_food(&b, &c, &a, 14, swapped)
                );
            }
        };
        let far = &[(4, 0), (5, 0), (6, 0)];
        let ours = &[(1, 1), (0, 1), (0, 2)];
        test(
            board(&[(0, 0)], [ours, far], [2, 10]),
            Some([Some(2), None]),
            Some([None, None]),
        );
        test(
            board(&[(0, 0)], [ours, far], [1, 10]),
            Some([None, Some(4)]),
            Some([None, None]),
        );
        test(
            board(&[(1, 2)], [ours, far], [1, 10]),
            Some([Some(1), None]),
            Some([Some(1), None]),
        );
        test(board(&[(1, 1), (4, 0)], [ours, far], [2, 10]), None, None);
        let a = &[(3, 5), (2, 5), (1, 5)];
        let c = &[(7, 5), (8, 5), (9, 5), (10, 5)];
        test(
            board(&[(5, 5)], [a, &c[..3]], [2, 2]),
            Some([None, None]),
            Some([None, None]),
        );
        test(
            board(&[(5, 5)], [a, c], [2, 2]),
            Some([None, Some(2)]),
            Some([None, None]),
        );
        test(
            board(&[(5, 5)], [a, c], [2, 1]),
            Some([Some(2), None]),
            Some([None, None]),
        );
    }

    // The bit flood fill replaced the per-cell queue; the two have to agree on
    // every leaf term, including food on hazards and zero damage.
    #[test]
    fn leaf_bits_match_the_array_flood_fill() {
        struct Rng(u64);
        impl Rng {
            fn below(&mut self, limit: u64) -> u64 {
                self.0 ^= self.0 << 13;
                self.0 ^= self.0 >> 7;
                self.0 ^= self.0 << 17;
                self.0 % limit.max(1)
            }
        }
        let mut rng = Rng(0x2545_f491_4f6c_dd1d);
        let point = |value: u64| Point {
            x: (value % 11) as i32,
            y: (value / 11) as i32,
        };
        for _ in 0..300 {
            let damage = if rng.below(2) == 0 { 0 } else { 14 };
            let food: Vec<Point> = (0..rng.below(4)).map(|_| point(rng.below(121))).collect();
            let hazards: Vec<Point> = (0..rng.below(5)).map(|_| point(rng.below(121))).collect();
            let mut bodies = Vec::new();
            let mut healths = Vec::new();
            for _ in 0..2 {
                let mut body = vec![point(rng.below(121))];
                for _ in 1..1 + rng.below(7) {
                    let last = *body.last().unwrap();
                    let step = Direction::ALL[rng.below(4) as usize].step(last);
                    body.push(Point {
                        x: step.x.clamp(0, 10),
                        y: step.y.clamp(0, 10),
                    });
                }
                healths.push(1 + rng.below(100) as i32);
                bodies.push(body);
            }
            let board = Board {
                width: 11,
                height: 11,
                food: food.clone(),
                hazards: hazards.clone(),
                turn: 0,
                snakes: bodies
                    .iter()
                    .enumerate()
                    .map(|(i, body)| Snake {
                        id: i.to_string(),
                        health: healths[i],
                        body: body.clone(),
                    })
                    .collect(),
            };
            let [a, b] = [0, 1].map(|i| Projection {
                head: bodies[i][0],
                retained: &bodies[i][1..],
                growth: 0,
                active: true,
                health: healths[i],
            });
            for override_food in [None, Some([Some(3), Some(7)]), Some([None, Some(1)])] {
                assert_eq!(
                    evaluate_with_food(&board, &a, &b, damage, override_food),
                    evaluate_with_food_array(&board, &a, &b, damage, override_food),
                    "case {food:?} {hazards:?} damage {damage} bodies {bodies:?}"
                );
            }
        }
    }

    #[test]
    fn takes_safe_food_from_replay() {
        let positions: Value =
            serde_json::from_str(include_str!("../../tests/fixtures/m3-replays.json")).unwrap();
        let b: Board = serde_json::from_value(positions["food"].clone()).unwrap();
        let pick = |policy| super::super::choose_move(&b, "candidate", 14, policy);
        use super::super::Policy;
        assert_eq!(pick(Policy::Tactical), Some(Direction::Right));
        for depth in [1, 2] {
            assert_eq!(
                pick(Policy::Search {
                    depth,
                    timeout_ms: 500
                }),
                Some(Direction::Left)
            );
        }
        assert_eq!(
            pick(Policy::Search {
                depth: 2,
                timeout_ms: 1
            }),
            pick(Policy::Tactical)
        );
    }

    #[test]
    fn all_unsafe_rows_preserve_tactical_fallback() {
        let b: Board = serde_json::from_str(r#"{"width":5,"height":5,"food":[],"hazards":[],"snakes":[{"id":"a","health":100,"body":[{"x":0,"y":4},{"x":1,"y":4},{"x":2,"y":4}]},{"id":"b","health":100,"body":[{"x":0,"y":1},{"x":0,"y":2},{"x":0,"y":3},{"x":1,"y":3}]}]}"#).unwrap();
        use super::super::{Policy, choose_move};
        assert_eq!(
            choose_move(&b, "a", 14, Policy::Tactical),
            Some(Direction::Down)
        );
        for depth in [1, 2] {
            assert_eq!(
                choose_move(
                    &b,
                    "a",
                    14,
                    Policy::Search {
                        depth,
                        timeout_ms: 500
                    }
                ),
                Some(Direction::Down)
            );
        }
    }

    #[test]
    fn boundary_fork_respects_completed_depth() {
        let frames: Value =
            serde_json::from_str(include_str!("../../tests/fixtures/strong-edge.json")).unwrap();
        for (turn, expected) in [
            ("45", [Direction::Left, Direction::Down, Direction::Down]),
            ("46", [Direction::Left; 3]),
        ] {
            let b: Board = serde_json::from_value(frames[turn].clone()).unwrap();
            let snakes = [&b.snakes[0], &b.snakes[1]];
            for (depth, direction) in (2..=4).zip(expected) {
                let profile = if depth == 3 {
                    Experiment::D3
                } else {
                    Experiment::D4
                };
                let plan = Plan::from_policy(if depth == 2 {
                    Policy::Search {
                        depth,
                        timeout_ms: 500,
                    }
                } else {
                    Policy::Experiment {
                        profile,
                        timeout_ms: 500,
                    }
                })
                .unwrap();
                let mut stats = SearchStats::default();
                let budget = Budget {
                    until: None,
                    ordered: false,
                    order_moves: false,
                    killers: false,
                    forced: 0,
                    exhaustive: false,
                    left: plan.nodes,
                    eval: plan.eval,
                    defer: plan.defer,
                    narrow: plan.narrow,
                    partial: false,
                    contact: plan.contact,
                    tock: 0,
                };
                assert_eq!(
                    iterate(&b, snakes, 14, plan, Direction::Up, budget, &mut stats),
                    direction,
                    "turn {turn}, target depth {depth}"
                );
                assert_eq!(stats.depth, depth, "turn {turn}, stop: {}", stats.stop);
            }
        }
    }

    #[test]
    fn forced_extension_preserves_boundary_exit_and_completed_depth() {
        let frames: Value =
            serde_json::from_str(include_str!("../../tests/fixtures/strong-edge.json")).unwrap();
        let b: Board = serde_json::from_value(frames["45"].clone()).unwrap();
        let snakes = [&b.snakes[0], &b.snakes[1]];
        let plan = Plan::from_policy(Policy::Experiment {
            profile: Experiment::Forced1,
            timeout_ms: 500,
        })
        .unwrap();
        let budget = Budget {
            until: None,
            ordered: plan.ordered,
            order_moves: false,
            killers: false,
            forced: plan.forced,
            exhaustive: false,
            left: plan.nodes,
            eval: plan.eval,
            defer: plan.defer,
            narrow: plan.narrow,
            partial: false,
            contact: false,
            tock: 0,
        };
        let mut stats = SearchStats::default();
        let pick = iterate(&b, snakes, 14, plan, Direction::Left, budget, &mut stats);
        assert_eq!((pick, stats.depth), (Direction::Down, 2));
        let mut count = Env::new(budget);
        let depth_1 = minimax(&b, snakes, 14, 1, true, &mut count).unwrap();
        let mut stats = SearchStats::default();
        let partial = Budget {
            left: budget.left - count.budget.left + 1,
            ..budget
        };
        assert_eq!(
            iterate(&b, snakes, 14, plan, Direction::Left, partial, &mut stats),
            depth_1.1
        );
        assert_eq!((stats.depth, stats.stop), (1, "nodes"));
    }

    #[test]
    fn forced_probe_counts_guaranteed_non_losses_on_both_sides() {
        let mut rows = [[Outcome::Ongoing; 4]; 4];
        assert!(!constrained(&rows));
        for row in &mut rows[..3] {
            row[0] = Outcome::Loss;
        }
        assert!(constrained(&rows));
        let mut rows = [[Outcome::Ongoing; 4]; 4];
        rows[0] = [Outcome::Win, Outcome::Win, Outcome::Win, Outcome::Draw];
        assert!(constrained(&rows));
    }

    #[test]
    fn deep_voronoi_arms_respect_their_node_caps() {
        let m3: Value =
            serde_json::from_str(include_str!("../../tests/fixtures/m3-replays.json")).unwrap();
        for (name, value) in [("food", &m3["food"]), ("trap", &m3["trap"])] {
            let b: Board = serde_json::from_value(value.clone()).unwrap();
            let snakes = [&b.snakes[0], &b.snakes[1]];
            for (profile, cap, depth, budget_cap) in [
                (Experiment::FoodVoronoi, 4096, 4, 100),
                (Experiment::D5Voronoi, 24_576, 5, 100),
                (Experiment::D5FoodVoronoi, 24_576, 5, 100),
                (Experiment::DeepVoronoi, 200_000, 6, 180),
                (Experiment::DeepFoodVoronoi, 200_000, 6, 180),
            ] {
                let plan = Plan::from_policy(Policy::Experiment {
                    profile,
                    timeout_ms: 500,
                })
                .unwrap();
                assert_eq!(
                    (plan.depth, plan.nodes, plan.budget_cap_ms, plan.ordered),
                    (depth, cap, budget_cap, true)
                );
                let mut stats = SearchStats::default();
                let pick = iterate(
                    &b,
                    snakes,
                    14,
                    plan,
                    Direction::Left,
                    Budget {
                        until: None,
                        ordered: plan.ordered,
                        order_moves: false,
                        killers: false,
                        forced: plan.forced,
                        exhaustive: false,
                        left: plan.nodes,
                        eval: plan.eval,
                        defer: plan.defer,
                        narrow: plan.narrow,
                        partial: false,
                        contact: false,
                        tock: 0,
                    },
                    &mut stats,
                );
                assert!(Direction::ALL.contains(&pick), "{name} {profile:?}");
                assert!(stats.nodes <= cap, "{name} {profile:?}");
                assert!(stats.depth >= 4, "{name} {profile:?} depth {}", stats.depth);
            }
        }
    }

    #[test]
    fn the_deadline_is_read_once_per_stride_and_still_arrives() {
        let budget = |until: Instant| Budget {
            until: Some(until),
            ordered: false,
            order_moves: false,
            killers: false,
            forced: 0,
            exhaustive: false,
            left: 1_000_000,
            eval: None,
            defer: false,
            narrow: false,
            partial: false,
            contact: false,
            tock: 0,
        };
        // A budget that is already spent stops on the very first tick, because
        // the first tick is the one that reads the clock: batching can delay a
        // stop by at most one stride, never past the first node of a search.
        let mut expired = budget(Instant::now() - Duration::from_millis(1));
        assert!(expired.tick().is_none());
        // A live deadline is read once and then `TICK_STRIDE` ticks run on the
        // countdown alone; the tick after the countdown runs out reads again.
        let mut live = budget(Instant::now() + Duration::from_secs(60));
        for _ in 0..TICK_STRIDE {
            assert!(live.tick().is_some());
        }
        assert_eq!(
            live.tock, 0,
            "the countdown must be spent on the clock read"
        );
        assert!(!live.late());
        assert_eq!(
            live.tock,
            TICK_STRIDE - 1,
            "`late` must share the countdown"
        );
    }

    #[test]
    fn reply_order_fixed_depth_parity_and_interruption() {
        let m3: Value =
            serde_json::from_str(include_str!("../../tests/fixtures/m3-replays.json")).unwrap();
        let edge: Value =
            serde_json::from_str(include_str!("../../tests/fixtures/strong-edge.json")).unwrap();
        let tie: Value = serde_json::from_str(r#"{"width":5,"height":5,"food":[],"hazards":[],"snakes":[{"id":"a","health":100,"body":[{"x":0,"y":0}]},{"id":"b","health":100,"body":[{"x":4,"y":4}]}]}"#).unwrap();
        let plan = Plan::from_policy(Policy::Experiment {
            profile: Experiment::D4Ordered,
            timeout_ms: 500,
        })
        .unwrap();
        assert_eq!(
            replies(
                [
                    Outcome::Win,
                    Outcome::Ongoing,
                    Outcome::Loss,
                    Outcome::Ongoing
                ],
                true
            ),
            [2, 1, 3, 0]
        );
        let mut savings_observed = false;
        for (name, value) in [
            ("food", &m3["food"]),
            ("trap", &m3["trap"]),
            ("45", &edge["45"]),
            ("46", &edge["46"]),
            ("tie", &tie),
        ] {
            let b: Board = serde_json::from_value(value.clone()).unwrap();
            let snakes = [&b.snakes[0], &b.snakes[1]];
            let budget = |ordered, exhaustive| Budget {
                until: None,
                ordered,
                order_moves: false,
                killers: false,
                forced: 0,
                exhaustive,
                left: 74_560,
                eval: None,
                defer: false,
                narrow: false,
                partial: false,
                contact: false,
                tock: 0,
            };
            for d in 1..=4 {
                let mut natural = Env::new(budget(false, false));
                let mut ordered = Env::new(budget(true, false));
                let mut exhaustive = Env::new(budget(false, true));
                let oracle = minimax(&b, snakes, 14, d, true, &mut exhaustive).unwrap();
                assert_eq!(
                    minimax(&b, snakes, 14, d, true, &mut natural).unwrap(),
                    oracle,
                    "{name} D{d}"
                );
                assert_eq!(
                    minimax(&b, snakes, 14, d, true, &mut ordered).unwrap(),
                    oracle,
                    "{name} D{d}"
                );
                savings_observed |= ordered.budget.left > natural.budget.left;
                if name == "tie" {
                    assert_eq!(oracle.1, Direction::Up);
                }
                for ordered in [false, true] {
                    let limit = budget(ordered, false);
                    let mut exact = SearchStats::default();
                    assert_eq!(
                        iterate(
                            &b,
                            snakes,
                            14,
                            Plan { depth: d, ..plan },
                            Direction::Left,
                            limit,
                            &mut exact
                        ),
                        oracle.1
                    );
                    assert_eq!((exact.depth, exact.stop), (d, "complete"));
                    let previous = if d == 1 {
                        Direction::Left
                    } else {
                        minimax(
                            &b,
                            snakes,
                            14,
                            d - 1,
                            true,
                            &mut Env::new(budget(false, true)),
                        )
                        .unwrap()
                        .1
                    };
                    let mut interrupted = SearchStats::default();
                    assert_eq!(
                        iterate(
                            &b,
                            snakes,
                            14,
                            Plan { depth: d, ..plan },
                            Direction::Left,
                            Budget {
                                left: exact.nodes - 1,
                                ..limit
                            },
                            &mut interrupted
                        ),
                        previous
                    );
                    assert_eq!((interrupted.depth, interrupted.stop), (d - 1, "nodes"));
                }
            }
        }
        assert!(savings_observed);
    }

    // The window is only allowed to skip work, never to change a choice.
    #[test]
    fn alpha_beta_window_returns_the_exhaustive_choice() {
        let mut state = 0x2545_f491_4f6c_dd1du64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let budget = |exhaustive| Budget {
            until: None,
            ordered: false,
            order_moves: false,
            killers: false,
            forced: 0,
            exhaustive,
            left: 1 << 22,
            eval: Some(Experiment::D4Voronoi),
            defer: false,
            narrow: false,
            partial: false,
            contact: false,
            tock: 0,
        };
        for case in 0..48 {
            let side = 5 + (next() % 3) as i32;
            let cell = |k: u64| Point {
                x: (k % side as u64) as i32,
                y: (k % side as u64 / side as u64) as i32,
            };
            let mut snakes = Vec::new();
            for id in ['a', 'b'] {
                let len = 1 + (next() % 3) as usize;
                let mut body = vec![cell(next())];
                for _ in 1..len {
                    let last = *body.last().expect("head");
                    body.push(Point {
                        x: (last.x + 1).min(side - 1),
                        y: last.y,
                    });
                }
                body.dedup();
                snakes.push(Snake {
                    id: id.to_string(),
                    health: 1 + (next() % 40) as i32,
                    body,
                });
            }
            if snakes[0].body[0] == snakes[1].body[0] {
                continue;
            }
            let board = Board {
                width: side,
                height: side,
                food: vec![cell(next())],
                hazards: vec![],
                turn: 0,
                snakes,
            };
            let snakes = [&board.snakes[0], &board.snakes[1]];
            for depth in 1..=3 {
                let mut exact = Env::new(budget(true));
                let mut windowed = Env::new(budget(false));
                let mut killers = Env::new(Budget {
                    killers: true,
                    ..budget(false)
                });
                let oracle = minimax(&board, snakes, 14, depth, true, &mut exact).unwrap();
                assert_eq!(
                    minimax(&board, snakes, 14, depth, true, &mut windowed).unwrap(),
                    oracle,
                    "case {case} D{depth}"
                );
                assert_eq!(
                    minimax(&board, snakes, 14, depth, true, &mut killers).unwrap(),
                    oracle,
                    "case {case} D{depth} killers"
                );
            }
        }
    }

    #[test]
    fn incomplete_depth_preserves_completed_depth() {
        let positions: Value =
            serde_json::from_str(include_str!("../../tests/fixtures/m3-replays.json")).unwrap();
        let b: Board = serde_json::from_value(positions["food"].clone()).unwrap();
        let snakes = [&b.snakes[0], &b.snakes[1]];
        let until = None;
        let budget = Budget {
            until,
            ordered: false,
            order_moves: false,
            killers: false,
            forced: 0,
            exhaustive: false,
            left: 16,
            eval: None,
            defer: false,
            narrow: false,
            partial: false,
            contact: false,
            tock: 0,
        };
        let mut env = Env::new(budget);
        let depth1 = minimax(&b, snakes, 14, 1, true, &mut env).unwrap().1;
        assert_eq!(depth1, Direction::Left);
        let limit = Budget {
            until,
            ordered: false,
            order_moves: false,
            killers: false,
            forced: 0,
            exhaustive: false,
            left: 16 - env.budget.left + 1,
            eval: None,
            defer: false,
            narrow: false,
            partial: false,
            contact: false,
            tock: 0,
        };
        let mut stats = SearchStats::default();
        let plan = Plan::from_policy(Policy::Search {
            depth: 2,
            timeout_ms: 500,
        })
        .unwrap();
        assert_eq!(
            iterate(&b, snakes, 14, plan, Direction::Right, limit, &mut stats),
            depth1
        );
        assert_eq!(
            (stats.depth, stats.nodes, stats.stop),
            (1, limit.left, "nodes")
        );
    }
}

#[cfg(test)]
#[test]
#[ignore = "requires the pinned Go oracle; run sh tools/check_rules_oracle.sh"]
fn rules_oracle() {
    use crate::strategy::outcome;
    use serde_json::{Value, json};
    use std::{
        io::Write,
        process::{Command, Stdio},
    };
    let replay: Value =
        serde_json::from_str(include_str!("../../tests/fixtures/m3-replays.json")).unwrap();
    let p = |x, y| json!({"x":x,"y":y});
    let s = |id, health, body| json!({"id":id,"health":health,"body":body});
    let edge: Value =
        serde_json::from_str(include_str!("../../tests/fixtures/strong-edge.json")).unwrap();
    let mut cases = vec![
        replay["food"].clone(),
        replay["trap"].clone(),
        edge["45"].clone(),
        edge["46"].clone(),
    ];
    for (health, longer, food) in [
        (1, false, true),
        (1, false, false),
        (15, false, false),
        (100, true, true),
    ] {
        let mut tail = vec![p(4, 2), p(5, 2)];
        if longer {
            tail.push(p(5, 2));
        }
        cases.push(json!({"width":7,"height":5,"food":if food {vec![p(3,2)]} else {vec![]},"hazards":[p(3,2)],
            "snakes":[s("a",health,vec![p(2,2),p(1,2)]),s("b",100,tail)]}));
    }
    for tail in [vec![p(2, 2), p(2, 1)], vec![p(2, 2), p(2, 1), p(2, 1)]] {
        cases.push(json!({"width":5,"height":4,"food":[p(2,3)],"hazards":[],
            "snakes":[s("a",100,vec![p(1,1),p(0,1)]),s("b",100,tail)]}));
    }
    let point = |p: &Point| json!({"X":p.x,"Y":p.y});
    let mut inputs = Vec::new();
    let mut expected = Vec::new();
    for input in cases {
        let b: Board = serde_json::from_value(input.clone()).unwrap();
        let mut add = |first: [Direction; 2], second: Option<[Direction; 2]>, state: &Board| {
            let moves = |ds: [Direction; 2]| {
                json!([
                    {"ID": b.snakes[0].id, "Move": ds[0]}, {"ID": b.snakes[1].id, "Move": ds[1]}
                ])
            };
            let ds = second.unwrap_or(first);
            let a = project(state, &state.snakes[0], ds[0], 14);
            let c = project(state, &state.snakes[1], ds[1], 14);
            let next = successor(state, &a, &c, &mut Scratch::default());
            let snakes: Vec<_> = [a.survives(&c), c.survives(&a)].into_iter().enumerate().filter(|(_, live)| *live).map(|(i,_)| {
                let snake = &next.snakes[i];
                json!({"id": b.snakes[i].id, "body": snake.body.iter().map(point).collect::<Vec<_>>(), "health": snake.health})
            }).collect();
            let mut sequence = vec![moves(first)];
            if let Some(ds) = second {
                sequence.push(moves(ds));
            }
            inputs.push(json!({"Board":input,"Moves":sequence}));
            expected.push(
                json!({"snakes":snakes,"food":next.food.iter().map(point).collect::<Vec<_>>()}),
            );
        };
        for da in Direction::ALL {
            for db in Direction::ALL {
                add([da, db], None, &b);
                let a = project(&b, &b.snakes[0], da, 14);
                let c = project(&b, &b.snakes[1], db, 14);
                if outcome(&a, &c) == Outcome::Ongoing {
                    let mut scratch = Scratch::default();
                    let next = successor(&b, &a, &c, &mut scratch);
                    for da2 in Direction::ALL {
                        for db2 in Direction::ALL {
                            add([da, db], Some([da2, db2]), &next);
                        }
                    }
                }
            }
        }
    }
    // Use files instead of pipe buffering both the request and response streams.
    let dir = std::path::PathBuf::from(std::env::var_os("RULES_ORACLE").unwrap());
    let mut file = std::fs::File::create(dir.with_extension("jsonl")).unwrap();
    for row in &inputs {
        writeln!(file, "{row}").unwrap();
    }
    let output = Command::new(&dir)
        .stdin(Stdio::from(
            std::fs::File::open(dir.with_extension("jsonl")).unwrap(),
        ))
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let result = String::from_utf8(output.stdout).unwrap();
    assert_eq!(result.lines().count(), expected.len());
    for (i, line) in result.lines().enumerate() {
        assert_eq!(
            serde_json::from_str::<Value>(line).unwrap(),
            expected[i],
            "case {}",
            inputs[i]
        );
    }
    println!("{} rules-only cases match", expected.len());
}
