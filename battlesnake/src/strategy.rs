mod positional;
mod royale;
pub use royale::{MULTI_ADAPTER, RoyaleSettings, choose_royale_move};
mod apex;
mod space;
pub use search::SearchStats;
mod search;

use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq)]
pub struct Point {
    pub x: i32,
    pub y: i32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Direction {
    Up,
    Right,
    Down,
    Left,
}

impl Direction {
    const ALL: [Self; 4] = [Self::Up, Self::Right, Self::Down, Self::Left];

    fn step(self, p: Point) -> Point {
        let (dx, dy) = match self {
            Self::Up => (0, 1),
            Self::Right => (1, 0),
            Self::Down => (0, -1),
            Self::Left => (-1, 0),
        };
        Point {
            x: p.x + dx,
            y: p.y + dy,
        }
    }
}

#[derive(Deserialize)]
pub struct Snake {
    pub id: String,
    pub health: i32,
    pub body: Vec<Point>,
}

#[derive(Deserialize)]
pub struct Board {
    pub width: i32,
    pub height: i32,
    pub food: Vec<Point>,
    pub hazards: Vec<Point>,
    pub snakes: Vec<Snake>,
    /// Turn number, filled in by the request handler. Zero on fixture boards,
    /// which is why no evaluation term may depend on it for geometry.
    #[serde(default)]
    pub turn: u32,
}

impl Board {
    fn contains(&self, Point { x, y }: Point) -> bool {
        (0..self.width).contains(&x) && (0..self.height).contains(&y)
    }
}

struct Projection<'a> {
    head: Point,
    retained: &'a [Point],
    growth: usize,
    active: bool,
    health: i32,
}

impl Projection<'_> {
    fn body_contains(&self, p: Point) -> bool {
        // Moving removes one old tail segment. Feeding duplicates the new tail;
        // its occupancy is already in retained, except for a one-segment snake.
        self.retained.contains(&p)
            || (self.retained.is_empty() && self.growth > 0 && self.head == p)
    }

    fn len(&self) -> usize {
        1 + self.retained.len() + self.growth
    }

    fn survives(&self, other: &Self) -> bool {
        self.active
            && !self.body_contains(self.head)
            && (!other.active
                || (!other.body_contains(self.head)
                    && (self.head != other.head || self.len() > other.len())))
    }
}

fn project<'a>(
    board: &Board,
    snake: &'a Snake,
    direction: Direction,
    damage: i32,
) -> Projection<'a> {
    let head = direction.step(snake.body[0]);
    let growth = board.food.iter().filter(|&&p| p == head).count();
    let mut health = snake.health - 1;
    if growth > 0 {
        health = 100; // Eating also skips hazard damage in Standard.
    } else {
        for _ in board.hazards.iter().filter(|&&p| p == head) {
            health = (health - damage).clamp(0, 100);
            if health == 0 {
                break;
            }
        }
    }
    Projection {
        head,
        retained: &snake.body[..snake.body.len() - 1],
        growth,
        active: health > 0 && board.contains(head),
        health,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Outcome {
    Loss,
    Draw,
    Ongoing,
    Win,
}

fn outcome(ours: &Projection<'_>, theirs: &Projection<'_>) -> Outcome {
    // Each collision check uses the same snapshot, before collision eliminations.
    match (ours.survives(theirs), theirs.survives(ours)) {
        (true, false) => Outcome::Win,
        (true, true) => Outcome::Ongoing,
        (false, false) => Outcome::Draw,
        (false, true) => Outcome::Loss,
    }
}

#[derive(Clone, Copy)]
pub enum Policy {
    Tactical,
    Positional,
    Search {
        depth: u8,
        timeout_ms: u64,
    },
    Experiment {
        profile: Experiment,
        timeout_ms: u64,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Experiment {
    D3,
    D4,
    D4Ordered,
    D4Voronoi,
    D5Voronoi,
    FoodVoronoi,
    D5FoodVoronoi,
    DeepVoronoi,
    DeepFoodVoronoi,
    MoveOrderVoronoi,
    MoveOrderFoodVoronoi,
    KillerVoronoi,
    KillerDeepVoronoi,
    KillerD8Voronoi,
    KillerD8RawVoronoi,
    DeepSpaceVoronoi,
    DeepMobilityVoronoi,
    DeepMobForced,
    KillerD8MobVoronoi,
    KillerD10Voronoi,
    KillerD10MobVoronoi,
    KillerD10TrapVoronoi,
    KillerD10GrowVoronoi,
    KillerD10RelMobVoronoi,
    KillerD10Trap2Voronoi,
    /// Apex's evaluation on our bitboards: release-time voronoi for both sides,
    /// growth at 120 per segment, opening growth decay, hunger and centre.
    ApexVoronoi,
    /// The same evaluation at a smaller search budget, so the budget itself can
    /// be priced by a panel instead of argued about.
    ApexLate165,
    /// `ApexLate165` with an even smaller budget; see `arena-findings.md`.
    ApexLate150,
    /// `ApexLate165` plus the graduated self-crowding term (`Weights::SLACK`).
    ApexSlack,
    /// `ApexLate` plus the head-mobility term (`Weights::MOB`): the only
    /// feature the pocket study separated before a trapped death.
    ApexMob,
    /// The same evaluation with ply-weighted terminal scores: a proven loss
    /// twelve moves away must beat one that arrives now.
    ApexLate,
    /// The same evaluation behind an aspiration window and best-first root
    /// ordering, so the clock buys another ply instead of a wider tree.
    ApexNarrow,
    /// Everything the two arms above add, together: ply-weighted terminals
    /// plus the aspiration window and best-first root.
    ApexFast,
    /// `ApexLate` with the forced-move extension: a turn with a single
    /// non-losing move is not a decision, so corridors are followed to their end
    /// without spending the depth budget. Nearly all our remaining losses are
    /// corridor traps, which is where this extension lives.
    ApexPress,
    /// `ApexLate` with a 250 ms cap instead of 180: the engine measured a full
    /// extra ply at that budget, and the arena never banks unused time, so a
    /// lower cap is a permanent handicap rather than a safety margin.
    ApexTime,
    /// `ApexTime` plus Apex's partial-iteration rule: when the clock stops a
    /// root iteration, a move that beat the first-searched one is still a
    /// genuine improvement and is kept instead of the whole iteration.
    ApexPartial,
    /// `ApexLate` plus the contact extension: while the two heads are within
    /// Manhattan distance 2 the leaf is not a leaf, because a head-on, a trapped
    /// reply or a one-cell gap decides the game exactly there and the static
    /// score cannot see it. Two extensions per line, chained. Rejected as a
    /// default — the declared panel priced it at -10.9 points against
    /// `joint-apex-late` at 180 ms, because the extension spends the main
    /// line's ply in the sharpest phase; kept selectable so the measurement is
    /// reproducible. See `docs/learning/ideas/2026-11-27-shapeshifter-quiescence-stability.md`.
    ApexContact,
    Forced1,
    Choke,
    FoodRace,
    FoodExit,
    Escape,
    Territory,
}

fn valid_position(board: &Board, damage: i32) -> bool {
    (1..=64).contains(&board.width)
        && (1..=64).contains(&board.height)
        && (-100..=i16::MAX as i32).contains(&damage)
        && board.snakes.iter().all(|snake| {
            (1..=100).contains(&snake.health)
                && !snake.body.is_empty()
                && snake.body.iter().all(|&point| board.contains(point))
        })
}

/// Whether the step is fatal no matter how the rival answers.
///
/// A wall, our own body and the cells the rival cannot vacate all kill us on
/// the spot; the rival's tail and the rival's head are not in that set, because
/// the tail moves away and the head cell is only fatal if the rival stays and is
/// at least as long.
fn instant_death(
    board: &Board,
    ours: &Snake,
    theirs: &Snake,
    direction: Direction,
    damage: i32,
) -> bool {
    let next = project(board, ours, direction, damage);
    let rival_held = &theirs.body[..theirs.body.len().saturating_sub(1)];
    !(next.active && !next.body_contains(next.head) && !rival_held.contains(&next.head))
}

#[cfg(test)]
pub fn choose_move(board: &Board, you_id: &str, damage: i32, policy: Policy) -> Option<Direction> {
    choose_move_with_stats(board, you_id, damage, policy, &mut SearchStats::default())
}

pub fn choose_move_with_stats(
    board: &Board,
    you_id: &str,
    damage: i32,
    policy: Policy,
    stats: &mut SearchStats,
) -> Option<Direction> {
    if !valid_position(board, damage) {
        return None;
    }
    let (ours, theirs) = match board.snakes.as_slice() {
        // The local CLI can ask the surviving snake for one more move before
        // the game-over stage runs. Treat it as an already resolved duel.
        [only] if only.id == you_id => {
            return Some(
                Direction::ALL
                    .into_iter()
                    .find(|&d| {
                        let next = project(board, only, d, damage);
                        next.active && !next.body_contains(next.head)
                    })
                    .unwrap_or(Direction::Up),
            );
        }
        [a, b] if a.id != b.id && a.id == you_id => (a, b),
        [a, b] if a.id != b.id && b.id == you_id => (b, a),
        _ => return None,
    };
    let replies = Direction::ALL.map(|d| project(board, theirs, d, damage));
    let mut best = None;
    let mut tied = Vec::with_capacity(4);
    for direction in Direction::ALL {
        let next = project(board, ours, direction, damage);
        let results = replies.each_ref().map(|reply| outcome(&next, reply));
        // Survival is the last component, so it decides exact ties only: when
        // all four moves lose at one ply the guard used to keep the first
        // direction in enum order, which was sometimes a wall or our own neck
        // (`tools/legality_audit.py` found 5 such answers in 10 514 archived
        // positions). A single legal move now beats an instant death without
        // touching any other decision.
        let escape = !instant_death(board, ours, theirs, direction, damage);
        let score = (
            results.into_iter().min().unwrap_or(Outcome::Loss),
            results.iter().filter(|&&o| o != Outcome::Loss).count(),
            results.iter().filter(|&&o| o >= Outcome::Ongoing).count(),
            results.iter().filter(|&&o| o == Outcome::Win).count(),
            escape,
        );
        if best.is_none_or(|(_, previous)| score > previous) {
            best = Some((direction, score));
            tied.clear();
        }
        if best.is_some_and(|(_, best_score)| score == best_score) {
            tied.push(direction);
        }
    }
    let (mut direction, score) = best?;
    if let Some(plan) = search::Plan::from_policy(policy) {
        if score.0 == Outcome::Loss {
            stats.stop = "root-guard";
            return Some(direction);
        }
        return Some(search::select(
            board,
            [ours, theirs],
            damage,
            plan,
            direction,
            stats,
        ));
    }
    if matches!(policy, Policy::Positional) && score.0 == Outcome::Ongoing && tied.len() > 1 {
        let mut evaluator = positional::Evaluator::new(board, damage);
        let mut best_value = i32::MIN;
        for candidate in tied {
            let ours = project(board, ours, candidate, damage);
            let value = replies
                .iter()
                .filter(|theirs| outcome(&ours, theirs) == Outcome::Ongoing)
                .map(|theirs| evaluator.score(&ours, theirs))
                .min()
                .unwrap_or(i32::MIN);
            if value > best_value {
                best_value = value;
                direction = candidate;
            }
        }
    }
    Some(direction)
}

#[cfg(test)]
mod tests {
    use super::{Direction::*, Outcome::*, *};

    fn snake(id: &str, health: i32, body: &[(i32, i32)]) -> Snake {
        Snake {
            id: id.into(),
            health,
            body: body.iter().map(|&(x, y)| Point { x, y }).collect(),
        }
    }

    fn board(a: Snake, b: Snake) -> Board {
        Board {
            width: 11,
            height: 11,
            food: vec![],
            hazards: vec![],
            turn: 0,
            snakes: vec![a, b],
        }
    }

    fn fatal(b: &Board, direction: Direction) -> bool {
        instant_death(b, &b.snakes[0], &b.snakes[1], direction, 14)
    }

    #[test]
    fn instant_death_separates_contact_from_consequence() {
        // Head at (3, 5) with the neck at (3, 4) below it: "down" is our own
        // body and "up" is empty. The rival at (9, 9) is nowhere near.
        let b = board(
            snake("ours", 90, &[(3, 5), (3, 4), (4, 4)]),
            snake("theirs", 90, &[(9, 9), (10, 9)]),
        );
        assert!(fatal(&b, Down));
        assert!(!fatal(&b, Up));
        assert!(!fatal(&b, Right));
    }

    #[test]
    fn instant_death_counts_the_rival_body_but_not_its_tail_or_head() {
        // Rival body runs along y = 6, head at (4, 6), tail at (6, 6).
        let b = board(
            snake("ours", 90, &[(5, 5), (4, 5), (3, 5)]),
            snake("theirs", 90, &[(4, 6), (5, 6), (6, 6)]),
        );
        // Up lands on the rival's middle segment; down is empty.
        assert!(fatal(&b, Up));
        assert!(!fatal(&b, Down));
        // Right lands on the rival's tail, which frees this turn.
        let tail = board(
            snake("ours", 90, &[(6, 5), (5, 5), (4, 5)]),
            snake("theirs", 90, &[(4, 6), (5, 6), (6, 6)]),
        );
        assert!(!fatal(&tail, Up));
    }

    #[test]
    fn instant_death_is_a_wall_check_against_the_api_axis() {
        // The Battlesnake y axis grows upwards, so (0, 0) is the bottom-left
        // corner and only "down" and "left" leave the board.
        let b = board(
            snake("ours", 90, &[(0, 0), (1, 0), (2, 0)]),
            snake("theirs", 90, &[(9, 9), (10, 9)]),
        );
        assert!(fatal(&b, Down));
        assert!(fatal(&b, Left));
        assert!(!fatal(&b, Up));
    }

    fn pair(b: &Board, a: Direction, d: Direction) -> Outcome {
        outcome(
            &project(b, &b.snakes[0], a, 14),
            &project(b, &b.snakes[1], d, 14),
        )
    }

    #[test]
    fn avoids_wall_and_neck() {
        let b = board(
            snake("a", 100, &[(0, 0), (0, 1), (0, 2)]),
            snake("b", 100, &[(5, 5), (5, 6), (5, 7)]),
        );
        assert_eq!(choose_move(&b, "a", 14, Policy::Positional), Some(Right));
    }

    #[test]
    fn feeding_duplicates_new_tail_not_old_tail() {
        let mut b = board(
            snake("a", 100, &[(2, 3), (2, 2), (1, 2)]),
            snake("b", 100, &[(4, 2), (4, 3), (3, 3)]),
        );
        assert!(pair(&b, Right, Down) == Ongoing);
        b.food.push(Point { x: 4, y: 1 });
        assert!(pair(&b, Right, Down) == Ongoing);
        b.snakes[1].body.push(Point { x: 3, y: 3 });
        assert!(pair(&b, Right, Down) == Loss);
    }

    #[test]
    fn equal_heads_draw_and_longer_wins() {
        let mut b = board(
            snake("a", 100, &[(2, 2), (1, 2), (0, 2)]),
            snake("b", 100, &[(4, 2), (5, 2), (6, 2)]),
        );
        assert!(pair(&b, Right, Left) == Draw);
        b.food.push(Point { x: 3, y: 2 });
        assert!(pair(&b, Right, Left) == Draw);
        b.snakes[0].body.push(Point { x: 0, y: 1 });
        assert!(pair(&b, Right, Left) == Win);
    }

    #[test]
    fn early_death_removes_opponent_but_collision_death_does_not() {
        let mut b = board(
            snake("a", 100, &[(2, 3), (2, 4), (1, 4)]),
            snake("b", 100, &[(3, 3), (3, 2), (4, 2)]),
        );
        assert!(pair(&b, Right, Down) == Draw);
        b.snakes[1].health = 1;
        assert!(pair(&b, Right, Down) == Win);
    }

    #[test]
    fn food_saves_at_one_health_even_in_hazard() {
        let mut b = board(
            snake("a", 1, &[(0, 0), (0, 1), (0, 2)]),
            snake("b", 100, &[(5, 5), (5, 6), (5, 7)]),
        );
        let p = Point { x: 1, y: 0 };
        b.hazards.push(p);
        assert!(pair(&b, Right, Right) == Loss);
        b.food.push(p);
        assert_eq!(choose_move(&b, "a", 14, Policy::Positional), Some(Right));
        b.snakes.swap(0, 1);
        assert_eq!(choose_move(&b, "a", 14, Policy::Positional), Some(Right));
    }

    #[test]
    fn position_never_overrides_tactical_survival() {
        let b = Board {
            width: 7,
            height: 8,
            food: vec![],
            hazards: vec![],
            turn: 0,
            snakes: vec![
                snake(
                    "a",
                    100,
                    &[
                        (2, 1),
                        (2, 0),
                        (3, 0),
                        (3, 1),
                        (3, 2),
                        (2, 2),
                        (1, 2),
                        (0, 2),
                        (0, 3),
                    ],
                ),
                snake("b", 100, &[(6, 6), (6, 7), (5, 7)]),
            ],
        };
        // Left is the only safe move because Up hits the enclosing body.
        for policy in [Policy::Tactical, Policy::Positional] {
            assert_eq!(choose_move(&b, "a", 14, policy), Some(Left));
        }
    }

    #[test]
    fn forced_loss_still_has_deterministic_direction() {
        let b = board(
            snake("a", 1, &[(0, 0), (0, 1), (0, 2)]),
            snake("b", 100, &[(5, 5), (5, 6), (5, 7)]),
        );
        assert_eq!(choose_move(&b, "a", 14, Policy::Positional), Some(Up));
    }

    /// Training run for the profile-guided release build, not an assertion.
    /// `-Cprofile-generate` only pays off if the collector sees real play, and
    /// the archived arena positions are exactly that distribution:
    /// `cargo test --release --lib -- --ignored pgo_training --nocapture`
    /// under `RUSTFLAGS=-Cprofile-generate=…` writes the profile that
    /// `-Cprofile-use` then folds into the search. Ignored because it needs the
    /// replay archive, which is not part of the repository.
    #[test]
    #[ignore]
    fn pgo_training() {
        fn frames(folder: &std::path::Path, out: &mut Vec<std::path::PathBuf>) {
            let Ok(entries) = std::fs::read_dir(folder) else {
                return;
            };
            for entry in entries.flatten() {
                let path = entry.path();
                if path.is_dir() {
                    frames(&path, out);
                } else if path
                    .extension()
                    .is_some_and(|extension| extension == "jsonl")
                {
                    out.push(path);
                }
            }
        }
        let mut paths = Vec::new();
        frames(std::path::Path::new("artifacts"), &mut paths);
        paths.sort();
        let policy = Policy::Experiment {
            profile: Experiment::ApexLate,
            timeout_ms: 180,
        };
        let mut replayed = 0;
        let mut stats = SearchStats::default();
        for path in &paths {
            let Ok(text) = std::fs::read_to_string(path) else {
                continue;
            };
            for line in text.lines().step_by(3) {
                let Ok(frame) = serde_json::from_str::<serde_json::Value>(line) else {
                    continue;
                };
                if frame.get("board").is_none() {
                    continue;
                }
                let Some(you) = frame.pointer("/you/id").and_then(|id| id.as_str()) else {
                    continue;
                };
                let Ok(board) = serde_json::from_value::<Board>(frame["board"].clone()) else {
                    continue;
                };
                if board.snakes.len() != 2 {
                    continue;
                }
                choose_move_with_stats(&board, you, 0, policy, &mut stats);
                replayed += 1;
            }
        }
        println!("trained on {replayed} archived positions");
    }
}
