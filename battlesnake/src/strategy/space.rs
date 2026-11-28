//! Experimental leaf terms, limited to the Standard Duels board. No term
//! treats estimated access as a proof of survival.
use super::{Board, Direction, Experiment, Point, Projection};

const SIDE: i32 = 11;
const CELLS: usize = (SIDE * SIDE) as usize;
const HORIZON: u8 = 8;
const NEVER: u8 = u8::MAX;
// Territory is capped so it cannot outbid a food pellet forever: at ~4 cells
// per segment this makes the term worth at most about six segments.
const CLAMP_CELLS: i32 = 24;
// Below this many reachable cells space is a real constraint; above it the
// difference is noise and, worse, rewards a short body.
const LIVING_CELLS: i32 = 16;
// Local mobility horizon: long enough to see a corridor, short enough that a
// longer body does not by itself look worse.
const MOBILITY_STEPS: u8 = 6;

fn index(p: Point) -> usize {
    (p.y * SIDE + p.x) as usize
}

fn neighbors(p: Point, board: &Board) -> impl Iterator<Item = Point> {
    Direction::ALL
        .into_iter()
        .map(move |d| d.step(p))
        .filter(|&p| board.contains(p))
}

fn releases(a: &Projection<'_>, b: &Projection<'_>) -> [u8; CELLS] {
    let mut release = [0; CELLS];
    for snake in [a, b] {
        for (i, p) in std::iter::once(&snake.head)
            .chain(snake.retained)
            .enumerate()
        {
            let n = &mut release[index(*p)];
            // A repeated tail square stays blocked until the last copy goes.
            *n = (*n).max((snake.len() - i).min(usize::from(NEVER)) as u8);
        }
    }
    release
}

fn eta(board: &Board, head: Point, blocked: &[u8; CELLS], hazards: &[bool; CELLS]) -> [u8; CELLS] {
    distances(board, head, blocked, hazards, None)
}

fn distances(
    board: &Board,
    head: Point,
    blocked: &[u8; CELLS],
    hazards: &[bool; CELLS],
    stop_at_food: Option<&[bool; CELLS]>,
) -> [u8; CELLS] {
    let mut dist = [NEVER; CELLS];
    let mut queue = [head; CELLS];
    dist[index(head)] = 0;
    let mut len = 1;
    let mut cursor = 0;
    while cursor < len {
        let p = queue[cursor];
        cursor += 1;
        for next in neighbors(p, board) {
            let k = index(next);
            if blocked[k] == 0 && !hazards[k] && dist[k] == NEVER {
                dist[k] = dist[index(p)] + 1;
                if !stop_at_food.is_some_and(|food| food[k]) {
                    queue[len] = next;
                    len += 1;
                }
            }
        }
    }
    dist
}

/// Column and border masks for the row-major 11x11 bit layout.
pub(super) struct Grid;

impl Grid {
    pub(super) const FULL: u128 = (1 << CELLS) - 1;
    const WEST_EDGE: u128 = {
        let mut mask = 0u128;
        let mut y = 0;
        while y < SIDE {
            mask |= 1 << (y * SIDE);
            y += 1;
        }
        mask
    };
    const EAST_EDGE: u128 = Self::WEST_EDGE << (SIDE - 1);

    pub(super) fn bit(p: Point) -> u128 {
        1u128 << index(p)
    }

    /// The four orthogonal neighbours of `mask`, never `mask` itself.
    pub(super) fn expand(mask: u128) -> u128 {
        (((mask << 1) & !Self::WEST_EDGE)
            | ((mask >> 1) & !Self::EAST_EDGE)
            | (mask << SIDE)
            | (mask >> SIDE))
            & Self::FULL
    }

    pub(super) fn mask(cells: impl Iterator<Item = Point>) -> u128 {
        cells.fold(0u128, |acc, p| acc | Self::bit(p))
    }
}

/// Body, hazard and pellet masks for the 11x11 leaf evaluation.
pub(super) struct LeafMasks {
    pub blocked: u128,
    pub hazards: u128,
    pub food: u128,
}

/// Returns `None` for a board the bit layout does not cover, so the caller can
/// fall back to the array flood fill.
pub(super) fn leaf_masks(
    board: &Board,
    a: &Projection<'_>,
    b: &Projection<'_>,
    damage: i32,
) -> Option<LeafMasks> {
    if (board.width, board.height) != (SIDE, SIDE) {
        return None;
    }
    let blocked = Grid::mask(
        a.retained
            .iter()
            .chain(b.retained)
            .chain([&a.head, &b.head])
            .copied(),
    );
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
    Some(LeafMasks {
        blocked,
        hazards,
        food,
    })
}

/// Neighbourhood terms of the leaf evaluation: nearest pellet, reachable
/// passable cells including the head, and exits straight from the head.
///
/// The 11x11 board fits in 121 cells, so the array flood fill's 128-cell guard
/// never binds here and both implementations visit exactly the same cells.
/// `leaf_bits_match_the_array_flood_fill` keeps that claim tested.
pub(super) fn local_space(masks: &LeafMasks, head: Point) -> (Option<i32>, i32, i32) {
    let head_bit = Grid::bit(head);
    let neighbours = Grid::expand(head_bit) & !masks.blocked;
    let exits = (neighbours & !masks.hazards).count_ones() as i32
        + (neighbours & masks.hazards & masks.food).count_ones() as i32;
    let mut seen = masks.blocked | head_bit;
    let mut frontier = head_bit;
    let mut nearest = None;
    let mut room = 1;
    let mut step = 1;
    loop {
        let candidates = Grid::expand(frontier) & !seen;
        if candidates == 0 {
            break;
        }
        if nearest.is_none() && candidates & masks.food != 0 {
            nearest = Some(step);
        }
        seen |= candidates;
        let passable = candidates & !masks.hazards;
        if passable == 0 {
            break;
        }
        room += passable.count_ones() as i32;
        frontier = passable;
        step += 1;
    }
    (nearest, room, exits)
}

fn bits(mut mask: u128, mut f: impl FnMut(usize)) {
    while mask != 0 {
        let k = mask.trailing_zeros() as usize;
        mask &= mask - 1;
        f(k);
    }
}

/// Health-capped breadth-first expansion over bit masks.
///
/// Produces exactly the distance array of [`health_eta`]: passable cells are
/// expanded while `t < health`, and food is recorded on the last health point
/// without being expanded. Bodies are entry-blocked, hazards are traversable
/// only as a final food tile.
fn health_eta_bits(
    blocked: u128,
    hazards: u128,
    food: u128,
    head: Point,
    health: i32,
) -> [u8; CELLS] {
    let mut dist = [NEVER; CELLS];
    // The head is seeded at distance zero, so it must also count as seen:
    // otherwise a second path would overwrite it with a non-zero distance.
    let head_bit = Grid::bit(head);
    let mut seen = blocked | head_bit;
    let mut frontier = head_bit;
    dist[index(head)] = 0;
    let mut t = 1u8;
    while frontier != 0 && i32::from(t) <= health {
        let candidates = Grid::expand(frontier) & !seen;
        let passable = if i32::from(t) < health {
            candidates & !hazards
        } else {
            0
        };
        let reached = passable | (candidates & food);
        bits(reached, |k| dist[k] = t);
        seen |= reached;
        frontier = passable;
        t += 1;
    }
    dist
}

/// Cells reachable from the head within `steps` moves, hazards excluded.
///
/// Local by design: growth leaves local mobility almost unchanged, while a
/// corridor or a wall cuts it, so this can be scored without taxing eating.
// Release-aware expansion: a body cell becomes enterable once its segment
// moves away, so a long snake is not credited with the space its own tail is
// about to free.
const RELEASE_BUCKETS: usize = 24;

/// Release-time buckets for a `releases` array: `buckets[r]` holds the body
/// cells that free after `r` of our own moves, `far` those that free later than
/// the table, and `occupied` every cell a body sits on. A release of 0 means
/// free ground, so `occupied` is exactly the set of nonzero entries.
fn release_buckets(release: &[u8; CELLS]) -> ([u128; RELEASE_BUCKETS], u128, u128) {
    let mut buckets = [0u128; RELEASE_BUCKETS];
    let mut far = 0u128;
    let mut occupied = 0u128;
    for (k, &r) in release.iter().enumerate() {
        if r == 0 {
            continue;
        }
        let bit = 1u128 << k;
        occupied |= bit;
        match usize::from(r) {
            r if r < RELEASE_BUCKETS => buckets[r] |= bit,
            _ => far |= bit,
        }
    }
    (buckets, far, occupied)
}

/// Cells reachable when the body releases as the tail moves, counted including
/// the head. `limit` caps the walk at that many of our own moves.
fn release_walk(release: &[u8; CELLS], hazards: u128, head: Point, limit: usize) -> i32 {
    let (buckets, far, occupied) = release_buckets(release);
    let mut available = Grid::FULL & !occupied;
    let mut seen = hazards | Grid::bit(head);
    let mut frontier = Grid::bit(head);
    let mut count = 1;
    for step in 1..=limit {
        available |= buckets.get(step).copied().unwrap_or(0);
        if step == RELEASE_BUCKETS {
            available |= far;
        }
        let reached = Grid::expand(frontier) & !seen & available;
        if reached == 0 {
            break;
        }
        seen |= reached;
        frontier = reached;
        count += reached.count_ones() as i32;
    }
    count
}

/// Mobility through cells whose segment has moved away by the time we arrive.
fn mobility_release(release: &[u8; CELLS], hazards: u128, head: Point, steps: u8) -> i32 {
    release_walk(release, hazards, head, usize::from(steps)) - 1
}

/// Reachable area with body release times, so a snake keeps the ground its
/// tail is about to free. Bodies longer than the bucket table are unmasked at
/// the last bucket, which is optimistic but never adds cells outside the board.
fn area_release(release: &[u8; CELLS], hazards: u128, head: Point) -> i32 {
    release_walk(release, hazards, head, CELLS)
}

fn area_bits(blocked: u128, hazards: u128, head: Point) -> i32 {
    let mut seen = blocked | Grid::bit(head);
    let mut frontier = Grid::bit(head);
    let mut area = 1;
    loop {
        let reached = Grid::expand(frontier) & !seen & !hazards;
        if reached == 0 {
            return area;
        }
        seen |= reached;
        area += reached.count_ones() as i32;
        frontier = reached;
    }
}

fn mobility_bits(blocked: u128, hazards: u128, head: Point, steps: u8) -> i32 {
    let mut seen = blocked | Grid::bit(head);
    let mut frontier = Grid::bit(head);
    let mut count = 0;
    for _ in 0..steps {
        let reached = Grid::expand(frontier) & !seen & !hazards;
        if reached == 0 {
            break;
        }
        seen |= reached;
        frontier = reached;
        count += reached.count_ones() as i32;
    }
    count
}

fn claim(a: u8, b: u8, length_cmp: std::cmp::Ordering) -> i32 {
    use std::cmp::Ordering::{Equal, Greater, Less};
    match a.cmp(&b) {
        Less => 1,
        Greater => -1,
        Equal if a != NEVER => match length_cmp {
            Greater => 1,
            Less => -1,
            Equal => 0,
        },
        Equal => 0,
    }
}

// Earliest arrival on the frozen post-move body map. Standard dry tiles
// cost one health. Food is claimable on the final health point (including
// hazard food), but we don't model refueling or crossing damaging tiles in
// this heuristic. At short health this deliberately estimates local access,
// not future survival. Tiles eaten on the projected move are blocked heads.
//
// Kept as the readable reference that [`health_eta_bits`] is tested against;
// the leaf terms themselves use the bit version.
#[cfg(test)]
fn health_eta(
    board: &Board,
    snake: &Projection<'_>,
    blocked: &[u8; CELLS],
    hazards: &[bool; CELLS],
    food: &[bool; CELLS],
) -> [u8; CELLS] {
    let mut dist = [NEVER; CELLS];
    let mut queue = [snake.head; CELLS];
    dist[index(snake.head)] = 0;
    let mut end = 1;
    let mut cursor = 0;
    while cursor < end {
        let p = queue[cursor];
        cursor += 1;
        let t = dist[index(p)] + 1;
        for next in neighbors(p, board) {
            let k = index(next);
            if blocked[k] != 0 || dist[k] != NEVER {
                continue;
            }
            if !hazards[k] && i32::from(t) < snake.health {
                dist[k] = t;
                queue[end] = next;
                end += 1;
            } else if food[k] && i32::from(t) <= snake.health {
                dist[k] = t;
            }
        }
    }
    dist
}

fn escape(
    board: &Board,
    head: Point,
    health: i32,
    release: &[u8; CELLS],
    hazards: &[bool; CELLS],
) -> i32 {
    let horizon = HORIZON.min((health - 1).max(0) as u8);
    if horizon == 0 {
        return 0;
    }
    let mut best = 0;
    let mut options = 0;
    for first in neighbors(head, board) {
        if release[index(first)] > 1 || hazards[index(first)] {
            continue;
        }
        let mut seen = [false; CELLS];
        seen[index(head)] = true;
        seen[index(first)] = true;
        let mut queue = [(first, 1); CELLS];
        let mut cursor = 0;
        let mut len = 1;
        let mut depth = 1;
        while cursor < len {
            let (p, t) = queue[cursor];
            cursor += 1;
            depth = t;
            if t == horizon {
                break;
            }
            for next in neighbors(p, board) {
                let k = index(next);
                if !seen[k] && !hazards[k] && release[k] <= t + 1 {
                    seen[k] = true;
                    queue[len] = (next, t + 1);
                    len += 1;
                }
            }
        }
        best = best.max(depth);
        options += i32::from(depth >= horizon.min(4));
    }
    // No waiting/revisits (including immediate reversal). Future heads and
    // growth are ignored, so even a high score is not a tactical guarantee.
    8 * i32::from(best) + 6 * options
}

// A small pocket and a one-turn head/neck threat, not a claim of forced loss.
fn threatened(
    board: &Board,
    snakes: [&Projection<'_>; 2],
    distances: [&[u8; CELLS]; 2],
    release: &[u8; CELLS],
) -> bool {
    let [ours, theirs] = snakes;
    let [a, b] = distances;
    let food_near = |dist: &[u8; CELLS], turns| {
        board
            .food
            .iter()
            .any(|&p| board.contains(p) && dist[index(p)] <= turns)
    };
    let empty_hazards = [false; CELLS];
    let pocket_limit = 6;
    for k in 0..CELLS {
        let t = a[k];
        let r = b[k];
        if !(1..=4).contains(&t) || r == 0 || ours.health <= i32::from(t) {
            continue;
        }
        let clash = r == t && theirs.len() >= ours.len();
        let neck = r.checked_add(1) == Some(t) && theirs.len() >= 2;
        if !(clash || neck) || theirs.health <= i32::from(t) || food_near(a, t) || food_near(b, t) {
            continue;
        }
        let gate = Point {
            x: k as i32 % SIDE,
            y: k as i32 / SIDE,
        };
        let mut open = release.map(|n| u8::from(n > t + 1));
        open[index(ours.head)] = 1;
        let optimistic = eta(board, ours.head, &open, &empty_hazards);
        if optimistic[k] < t {
            continue;
        }
        open[k] = 1;
        let pocket = eta(board, ours.head, &open, &empty_hazards);
        if pocket.iter().filter(|&&d| d != NEVER).count() > pocket_limit {
            continue;
        }
        for exit in
            neighbors(gate, board).filter(|&p| release[index(p)] == 0 && pocket[index(p)] == NEVER)
        {
            if neck && !neighbors(gate, board).any(|p| p != exit && b[index(p)] == r - 1) {
                continue;
            }
            // Use the optimistic graph only to dismiss pockets, not to invent
            // an opponent path. Count the far-side room on the frozen board.
            // Block the gate for this count so the small pocket is not counted.
            let mut frozen = *release;
            frozen[k] = 1;
            if eta(board, exit, &frozen, &empty_hazards)
                .iter()
                .filter(|&&d| d != NEVER)
                .count()
                > pocket_limit
            {
                return true;
            }
        }
    }
    false
}

// Replace only the food component of the leaf score. Frozen paths stop at the
// first meal: no inferred tail releases, future spawn, or multi-meal routes.
pub(super) fn food_distances(
    board: &Board,
    snakes: [&Projection<'_>; 2],
    mode: Option<Experiment>,
) -> Option<[Option<i32>; 2]> {
    let require_exit = match mode {
        Some(
            Experiment::FoodRace
            | Experiment::FoodVoronoi
            | Experiment::D5FoodVoronoi
            | Experiment::DeepFoodVoronoi
            | Experiment::MoveOrderFoodVoronoi,
        ) => false,
        Some(Experiment::FoodExit) => true,
        _ => return None,
    };
    if (board.width, board.height) != (SIDE, SIDE) || !board.hazards.is_empty() {
        return None;
    }
    let mut food = [false; CELLS];
    let pellets = board
        .food
        .iter()
        .copied()
        .filter(|&p| board.contains(p) && snakes.iter().all(|snake| snake.head != p));
    for p in pellets.clone() {
        food[index(p)] = true;
    }
    if !food.contains(&true) {
        return None;
    }
    let release = releases(snakes[0], snakes[1]);
    let dist = snakes.map(|s| distances(board, s.head, &release, &[false; CELLS], Some(&food)));
    // The rival may eat en route to an interception; use unrestricted frozen ETA.
    let intercept =
        require_exit.then(|| snakes.map(|s| eta(board, s.head, &release, &[false; CELLS])));
    let health_eta = |side: usize, k: usize| {
        let t = dist[side][k];
        if t != NEVER && t != 0 && i32::from(t) <= snakes[side].health {
            t
        } else {
            NEVER
        }
    };
    let mut best = [None; 2];
    for p in pellets {
        let k = index(p);
        let a = health_eta(0, k);
        let b = health_eta(1, k);
        let side = match claim(a, b, snakes[0].len().cmp(&snakes[1].len())) {
            1 => 0,
            -1 => 1,
            _ => continue,
        };
        let t = [a, b][side];
        // An unoccupied neighbor farther away than the pellet cannot be an
        // earlier step (including the neck) on any shortest approach. Refusing
        // closer neighbors and future tail exits deliberately makes this strict.
        // This is one continuation step, not a survival proof. Exit rejection
        // discounts the claimant; it does not award the pellet to their rival.
        if let Some(intercept) = &intercept
            && !neighbors(p, board).any(|next| {
                let n = index(next);
                release[n] == 0 && dist[side][n] > t && intercept[1 - side][n] > t + 1
            })
        {
            continue;
        }
        best[side] = Some(best[side].map_or(i32::from(t), |old: i32| old.min(i32::from(t))));
    }
    Some(best)
}

pub(super) fn bonus(
    board: &Board,
    a: &Projection<'_>,
    b: &Projection<'_>,
    damage: i32,
    mode: Experiment,
) -> i32 {
    if (board.width, board.height) != (SIDE, SIDE)
        || matches!(mode, Experiment::FoodRace | Experiment::FoodExit)
    {
        return 0;
    }
    let mut hazards = [false; CELLS];
    if damage > 0 {
        for &p in &board.hazards {
            if board.contains(p) {
                hazards[index(p)] = true;
            }
        }
    }
    let release = releases(a, b);
    match mode {
        Experiment::Escape => {
            escape(board, a.head, a.health, &release, &hazards)
                - escape(board, b.head, b.health, &release, &hazards)
        }
        Experiment::Choke if board.hazards.is_empty() => {
            let ours = eta(board, a.head, &release, &hazards);
            let theirs = eta(board, b.head, &release, &hazards);
            32 * (i32::from(threatened(board, [b, a], [&theirs, &ours], &release))
                - i32::from(threatened(board, [a, b], [&ours, &theirs], &release)))
        }
        Experiment::D4Voronoi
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
        | Experiment::KillerD10Trap2Voronoi => {
            let blocked = Grid::mask(release_cells(&release));
            let hazard_bits = Grid::mask(
                board
                    .hazards
                    .iter()
                    .copied()
                    .filter(|p| board.contains(*p))
                    .filter(|_| damage > 0),
            );
            // Each sub-arm pays only for the masks it reads: the mobility arms
            // skip both 121-cell ETAs, and space/territory share one pass.
            match mode {
                // Space only matters when it is scarce: both sides above the
                // threshold score nothing, so eating is not taxed by the
                // smaller reachable area a longer body implies.
                Experiment::DeepMobilityVoronoi
                | Experiment::DeepMobForced
                | Experiment::KillerD8MobVoronoi
                | Experiment::KillerD10MobVoronoi => {
                    let [ours, theirs] =
                        [a, b].map(|s| mobility_bits(blocked, hazard_bits, s.head, MOBILITY_STEPS));
                    4 * (ours - theirs)
                }
                // Trapped detection gives the search a horizon longer than its
                // depth: a pocket smaller than the body is lost whatever the
                // next ten plies say, and the same fact about the rival is
                // worth keeping the pressure on.
                Experiment::KillerD10TrapVoronoi => {
                    let [ours, theirs] =
                        [a, b].map(|s| mobility_bits(blocked, hazard_bits, s.head, MOBILITY_STEPS));
                    let area = |snake: &Projection<'_>| area_bits(blocked, hazard_bits, snake.head);
                    let (our_area, their_area) = (area(a), area(b));
                    let (ours_len, theirs_len) = (a.len() as i32, b.len() as i32);
                    let mut value = 4 * (ours - theirs);
                    if our_area < ours_len {
                        value -= 3000 + 20 * (ours_len - our_area);
                    }
                    if their_area < theirs_len {
                        value += 350;
                    }
                    value
                }
                // Growth economy: Apex pays 120 for a segment against our 42,
                // so on a long game we end five to ten segments behind. This
                // arm raises the marginal value of a segment to ~122 while
                // keeping the mobility signal that made joint-k10-mob survive.
                Experiment::KillerD10GrowVoronoi => {
                    let [ours, theirs] =
                        [a, b].map(|s| mobility_bits(blocked, hazard_bits, s.head, MOBILITY_STEPS));
                    4 * (ours - theirs) + 80 * (a.len() as i32 - b.len() as i32)
                }
                // Release-aware mobility: a body cell stops blocking once its
                // segment has moved on, so a corridor behind our own tail is
                // space we own, not a wall. Same weight as the plain arm, so
                // the only difference measured is the release model.
                Experiment::KillerD10RelMobVoronoi => {
                    let [ours, theirs] =
                        [a, b].map(|s| mobility_bits(blocked, hazard_bits, s.head, MOBILITY_STEPS));
                    let [rel_ours, rel_theirs] = [a, b]
                        .map(|s| mobility_release(&release, hazard_bits, s.head, MOBILITY_STEPS));
                    4 * (ours - theirs) + 4 * (rel_ours - rel_theirs)
                }
                // Trapped detection with a release-aware area: the plain bit
                // flood counts our own tail as a wall, which makes a snake with
                // a long tail look trapped. Deficit penalties are scaled down
                // from 20 to 12 (us) and given to the rival at 8, so the term
                // no longer dominates the base evaluation once triggered.
                Experiment::KillerD10Trap2Voronoi => {
                    let [ours, theirs] =
                        [a, b].map(|s| mobility_bits(blocked, hazard_bits, s.head, MOBILITY_STEPS));
                    let (our_area, their_area) = (
                        area_release(&release, hazard_bits, a.head),
                        area_release(&release, hazard_bits, b.head),
                    );
                    let (ours_len, theirs_len) = (a.len() as i32, b.len() as i32);
                    let mut value = 4 * (ours - theirs);
                    if our_area < ours_len {
                        value -= 3000 + 12 * (ours_len - our_area);
                    }
                    if their_area < theirs_len {
                        value += 350 + 8 * (theirs_len - their_area);
                    }
                    value
                }
                Experiment::DeepSpaceVoronoi => {
                    let food_bits =
                        Grid::mask(board.food.iter().copied().filter(|p| board.contains(*p)));
                    let [ours, theirs] = [a, b].map(|s| {
                        health_eta_bits(blocked, hazard_bits, food_bits, s.head, s.health)
                    });
                    let count =
                        |dist: [u8; CELLS]| dist.into_iter().filter(|&d| d != NEVER).count() as i32;
                    let living = |cells: i32| cells.min(LIVING_CELLS);
                    10 * (living(count(ours)) - living(count(theirs)))
                }
                // ~4 cells match one segment in the base eval. Terminal search
                // still dominates; the frozen ETA alone isn't a survival proof.
                _ => {
                    let food_bits =
                        Grid::mask(board.food.iter().copied().filter(|p| board.contains(*p)));
                    let [ours, theirs] = [a, b].map(|s| {
                        health_eta_bits(blocked, hazard_bits, food_bits, s.head, s.health)
                    });
                    let margin = territory_margin([ours, theirs], &release, a.len().cmp(&b.len()));
                    // Beyond a couple of dozen cells the space race is already
                    // decided, and here an unbounded term outbids eating a pellet
                    // by an order of magnitude, which starves the snake. Only the
                    // arms that exist to test that claim are clamped: every arm
                    // that predates the experiment keeps its frozen behaviour.
                    if matches!(
                        mode,
                        Experiment::KillerD8Voronoi | Experiment::KillerD10Voronoi
                    ) {
                        10 * margin.clamp(-CLAMP_CELLS, CLAMP_CELLS)
                    } else {
                        10 * margin
                    }
                }
            }
        }
        Experiment::Territory => {
            let ours = eta(board, a.head, &release, &hazards);
            let theirs = eta(board, b.head, &release, &hazards);
            2 * territory_margin([ours, theirs], &release, a.len().cmp(&b.len()))
        }
        _ => 0,
    }
}

fn release_cells(release: &[u8; CELLS]) -> impl Iterator<Item = Point> + '_ {
    release
        .iter()
        .enumerate()
        .filter(|&(_, n)| *n != 0)
        .map(|(k, _)| Point {
            x: k as i32 % SIDE,
            y: k as i32 / SIDE,
        })
}

fn territory_margin(
    [ours, theirs]: [[u8; CELLS]; 2],
    release: &[u8; CELLS],
    length_cmp: std::cmp::Ordering,
) -> i32 {
    ours.into_iter()
        .zip(theirs)
        .enumerate()
        .filter(|&(k, _)| release[k] == 0)
        .map(|(_, (x, y))| claim(x, y, length_cmp))
        .sum()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cmp::Ordering::{Equal, Greater, Less};

    /// The release-aware walk has to collapse to the plain one when the body
    /// never frees inside the walk window, otherwise the two arms differ for
    /// the wrong reason.
    #[test]
    fn release_walk_collapses_to_the_plain_walk() {
        let mut state = 0x2545_f491_4f6c_dd1du64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        for case in 0..300 {
            let mut body = 0u128;
            let mut hazards = 0u128;
            for k in 0..CELLS {
                if next() % 5 == 0 {
                    body |= 1u128 << k;
                } else if next() % 13 == 0 {
                    hazards |= 1u128 << k;
                }
            }
            let head = Point {
                x: (next() % SIDE as u64) as i32,
                y: (next() % SIDE as u64) as i32,
            };
            body &= !Grid::bit(head);
            hazards &= !Grid::bit(head);
            // A body that outlives every step of the walk still blocks, which
            // is what the plain bit walk assumes for the whole horizon.
            let frozen: [u8; CELLS] =
                std::array::from_fn(|k| if body & (1u128 << k) != 0 { NEVER } else { 0 });
            for steps in [1u8, 3, MOBILITY_STEPS, 12] {
                assert_eq!(
                    mobility_bits(body, hazards, head, steps),
                    mobility_release(&frozen, hazards, head, steps),
                    "case {case} steps {steps}"
                );
            }
            let free = [0u8; CELLS];
            assert_eq!(
                area_bits(0, hazards, head),
                area_release(&free, hazards, head),
                "case {case}"
            );
        }
    }

    /// Ground behind the tail is space we own, so a snake whose body frees as
    /// it moves has to see more room than the frozen body implies.
    #[test]
    fn release_walk_opens_ground_behind_the_tail() {
        let mut release = [0u8; CELLS];
        for x in 0..SIDE {
            release[index(Point { x, y: 5 })] = (1 + x) as u8;
        }
        let head = Point { x: 0, y: 5 };
        release[index(head)] = 0;
        let frozen = Grid::mask((0..SIDE).map(|x| Point { x, y: 5 }));
        let blocked_mobility = mobility_bits(frozen, 0, head, 6);
        assert!(mobility_release(&release, 0, head, 6) > blocked_mobility);
        assert!(area_release(&release, 0, head) > area_bits(frozen, 0, head));
    }

    #[test]
    fn bit_expansion_reproduces_the_array_eta_exactly() {
        // Deterministic xorshift over boards of every shape the mask must handle.
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        for case in 0..200 {
            let mut release = [0u8; CELLS];
            let mut hazards = [false; CELLS];
            let mut food = [false; CELLS];
            for k in 0..CELLS {
                if next() % 7 == 0 {
                    release[k] = 1 + (next() % 4) as u8;
                } else if next() % 9 == 0 {
                    hazards[k] = true;
                } else if next() % 11 == 0 {
                    food[k] = true;
                }
            }
            let head = Point {
                x: (next() % SIDE as u64) as i32,
                y: (next() % SIDE as u64) as i32,
            };
            release[index(head)] = 0;
            let board = Board {
                width: SIDE,
                height: SIDE,
                turn: 0,
                food: food
                    .iter()
                    .enumerate()
                    .filter(|(_, f)| **f)
                    .map(|(k, _)| Point {
                        x: k as i32 % SIDE,
                        y: k as i32 / SIDE,
                    })
                    .collect(),
                hazards: hazards
                    .iter()
                    .enumerate()
                    .filter(|(_, h)| **h)
                    .map(|(k, _)| Point {
                        x: k as i32 % SIDE,
                        y: k as i32 / SIDE,
                    })
                    .collect(),
                snakes: Vec::new(),
            };
            let health = 1 + (next() % 100) as i32;
            let blocked = Grid::mask(release_cells(&release));
            let hazard_bits = Grid::mask(board.hazards.iter().copied());
            let food_bits = Grid::mask(board.food.iter().copied());
            let reference = Projection {
                head,
                retained: &[],
                growth: 0,
                active: true,
                health,
            };
            assert_eq!(
                health_eta_bits(blocked, hazard_bits, food_bits, head, health),
                health_eta(&board, &reference, &release, &hazards, &food),
                "case {case}"
            );
        }
    }

    // Every arm that carries a positional term must actually reach it. A new
    // arm missing from `bonus` silently evaluates as a different strategy.
    #[test]
    fn every_positional_arm_changes_the_score() {
        let board = Board {
            width: SIDE,
            height: SIDE,
            food: vec![Point { x: 9, y: 9 }],
            hazards: vec![],
            turn: 0,
            snakes: vec![],
        };
        // Two shapes: a short-health side (moves the area terms) and a corner
        // side (moves the mobility term). An arm has to react to at least one.
        let pairs = [
            (
                Projection {
                    head: Point { x: 1, y: 1 },
                    retained: &[Point { x: 0, y: 1 }, Point { x: 0, y: 0 }],
                    growth: 0,
                    active: true,
                    health: 3,
                },
                Projection {
                    head: Point { x: 9, y: 1 },
                    retained: &[Point { x: 10, y: 1 }, Point { x: 10, y: 0 }],
                    growth: 0,
                    active: true,
                    health: 90,
                },
            ),
            (
                Projection {
                    head: Point { x: 1, y: 9 },
                    retained: &[Point { x: 0, y: 9 }, Point { x: 0, y: 10 }],
                    growth: 0,
                    active: true,
                    health: 90,
                },
                Projection {
                    head: Point { x: 5, y: 5 },
                    retained: &[Point { x: 5, y: 6 }, Point { x: 5, y: 7 }],
                    growth: 0,
                    active: true,
                    health: 90,
                },
            ),
        ];
        for mode in [
            Experiment::D4Voronoi,
            Experiment::D5Voronoi,
            Experiment::FoodVoronoi,
            Experiment::D5FoodVoronoi,
            Experiment::DeepVoronoi,
            Experiment::DeepFoodVoronoi,
            Experiment::MoveOrderVoronoi,
            Experiment::MoveOrderFoodVoronoi,
            Experiment::KillerVoronoi,
            Experiment::KillerDeepVoronoi,
            Experiment::KillerD8Voronoi,
            Experiment::KillerD8RawVoronoi,
            Experiment::KillerD8MobVoronoi,
            Experiment::KillerD10Voronoi,
            Experiment::KillerD10MobVoronoi,
            Experiment::KillerD10TrapVoronoi,
            Experiment::KillerD10GrowVoronoi,
            Experiment::KillerD10RelMobVoronoi,
            Experiment::KillerD10Trap2Voronoi,
            Experiment::DeepSpaceVoronoi,
            Experiment::DeepMobilityVoronoi,
            Experiment::DeepMobForced,
        ] {
            let scores: Vec<i32> = pairs
                .iter()
                .map(|(a, b)| bonus(&board, a, b, 14, mode))
                .collect();
            assert!(
                scores.iter().any(|score| *score != 0),
                "{mode:?} scored nothing on either board, so it is not wired into the leaf: {scores:?}"
            );
        }
    }

    /// A pellet one step away has to beat turning away from it. The territory
    /// margin alone failed this: growth shrinks the reachable area, so an
    /// unbounded margin paid more for staying short than for eating.
    #[test]
    fn eating_beats_turning_away_on_the_shaped_terms() {
        let board = Board {
            width: SIDE,
            height: SIDE,
            food: vec![Point { x: 6, y: 5 }],
            hazards: vec![],
            turn: 0,
            snakes: vec![],
        };
        let us = Projection {
            head: Point { x: 5, y: 5 },
            retained: &[Point { x: 4, y: 5 }, Point { x: 3, y: 5 }],
            growth: 0,
            active: true,
            health: 50,
        };
        let them = Projection {
            head: Point { x: 1, y: 1 },
            retained: &[Point { x: 0, y: 1 }, Point { x: 0, y: 0 }],
            growth: 0,
            active: true,
            health: 90,
        };
        let eat = Direction::Right.step(us.head);
        let eating = Projection {
            head: eat,
            growth: 1,
            health: 100,
            ..us
        };
        let away = Direction::Down.step(us.head);
        let turning = Projection {
            head: away,
            health: us.health - 1,
            ..us
        };
        assert_eq!(eating.len(), us.len() + 1);
        for mode in [
            Experiment::KillerD8Voronoi,
            Experiment::DeepSpaceVoronoi,
            Experiment::DeepMobilityVoronoi,
        ] {
            let eat_score = bonus(&board, &eating, &them, 14, mode);
            let away_score = bonus(&board, &turning, &them, 14, mode);
            assert!(
                eat_score + 42 >= away_score,
                "{mode:?} still discourages eating: {eat_score} vs {away_score}"
            );
        }
    }

    #[test]
    fn territory_breaks_only_reachable_eta_ties_by_length() {
        assert_eq!(claim(1, 1, Equal), 0);
        assert_eq!(claim(1, 1, Greater), 1);
        assert_eq!(claim(1, 1, Less), -1);
        assert_eq!(claim(1, 2, Less), 1);
        assert_eq!(claim(2, 1, Greater), -1);
        assert_eq!(claim(NEVER, NEVER, Greater), 0);
    }

    #[test]
    fn voronoi_caps_eta_by_health_and_allows_last_point_food() {
        let board = Board {
            width: SIDE,
            height: SIDE,
            food: vec![],
            hazards: vec![],
            turn: 0,
            snakes: vec![],
        };
        let mut a = Projection {
            head: Point { x: 0, y: 0 },
            retained: &[],
            active: true,
            health: 2,
            growth: 0,
        };
        let b = Projection {
            head: Point { x: 10, y: 10 },
            health: 100,
            ..a
        };
        let release = releases(&a, &b);
        let mut food = [false; CELLS];
        let mut hazards = [false; CELLS];
        let straight = index(Point { x: 2, y: 0 });
        let pellet = index(Point { x: 1, y: 1 });
        food[pellet] = true;
        hazards[pellet] = true;
        let distances = health_eta(&board, &a, &release, &hazards, &food);
        assert_eq!(distances[index(Point { x: 1, y: 0 })], 1);
        assert_eq!(distances[straight], NEVER);
        assert_eq!(distances[pellet], 2);
        a.health = 3;
        assert_eq!(
            health_eta(&board, &a, &release, &hazards, &food)[straight],
            2
        );
        let score = bonus(&board, &a, &b, 14, Experiment::D4Voronoi);
        assert!(score < 0);
        assert_eq!(score, -bonus(&board, &b, &a, 14, Experiment::D4Voronoi));
        a.health = b.health;
        assert_eq!(bonus(&board, &a, &b, 14, Experiment::D4Voronoi), 0);
        a.growth = 1;
        // All eleven equidistant cells now belong to A; 10 points each.
        assert_eq!(bonus(&board, &a, &b, 14, Experiment::D4Voronoi), 110);
    }

    #[test]
    fn choke_only_penalizes_the_contested_pocket_without_a_tail_bypass() {
        let board = Board {
            width: 11,
            height: 11,
            food: vec![],
            hazards: vec![],
            turn: 0,
            snakes: vec![],
        };
        let points =
            |xy: &[(i32, i32)]| xy.iter().map(|&(x, y)| Point { x, y }).collect::<Vec<_>>();
        let a = points(&[
            (0, 0),
            (0, 1),
            (1, 1),
            (2, 1),
            (3, 1),
            (3, 2),
            (3, 3),
            (2, 3),
            (1, 3),
            (0, 3),
            (0, 4),
        ]);
        let b = points(&[(6, 1), (6, 2), (6, 3), (6, 4), (6, 5)]);
        let test = |bodies: [&[Point]; 2], expected: [bool; 2]| {
            let [a, b] = bodies.map(|body| Projection {
                head: body[0],
                retained: &body[1..],
                active: true,
                health: 90,
                growth: 0,
            });
            let release = releases(&a, &b);
            let dist = [&a, &b].map(|s| eta(&board, s.head, &release, &[false; CELLS]));
            assert_eq!(
                [
                    threatened(&board, [&a, &b], [&dist[0], &dist[1]], &release),
                    threatened(&board, [&b, &a], [&dist[1], &dist[0]], &release)
                ],
                expected
            );
            let score = 32 * (i32::from(expected[1]) - i32::from(expected[0]));
            assert_eq!(bonus(&board, &a, &b, 14, Experiment::Choke), score);
            assert_eq!(bonus(&board, &b, &a, 14, Experiment::Choke), -score);
        };
        test([&a, &b], [true, false]);
        test([&a[..5], &b], [false, false]);
        test(
            [
                &points(&[(4, 5), (4, 4), (4, 3), (4, 2), (4, 1)]),
                &points(&[(6, 5), (6, 4), (6, 3), (6, 2), (6, 1)]),
            ],
            [false, false],
        );
    }

    #[test]
    fn growth_keeps_tail_blocked_an_extra_turn() {
        let tail = Point { x: 1, y: 1 };
        let mut a = Projection {
            head: Point { x: 1, y: 2 },
            retained: &[tail],
            growth: 0,
            active: true,
            health: 100,
        };
        let b = Projection {
            head: Point { x: 8, y: 8 },
            retained: &[],
            growth: 0,
            active: true,
            health: 100,
        };
        assert_eq!(releases(&a, &b)[index(tail)], 1);
        a.growth = 1;
        assert_eq!(releases(&a, &b)[index(tail)], 2);
        a.growth = 0;
        let duplicated = [tail, tail];
        a.retained = &duplicated;
        assert_eq!(releases(&a, &b)[index(tail)], 2);
    }
}
