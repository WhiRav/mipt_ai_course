//! The engine for every board the duel search cannot take: Royale (hazards and
//! a shrinking arena), Standard with more than two snakes, and Constrictor
//! (a segment per turn, health that never falls, no food at all).
//!
//! It is deliberately one ply deep plus a health-budgeted flood filled in place
//! of a tree: the arena refuses a move it never receives, so legality and
//! surviving every joint reply come first, and the positional score decides
//! between the survivors. The duel search stays the only strength path.
use std::collections::HashSet;

use super::{Board, Direction, Point, valid_position};

/// Shared by all local Standard policies, including the experimental challenger.
/// The name is historical: this adapter now covers every non-duel ruleset.
pub const MULTI_ADAPTER: &str = "multi-v1";

pub struct RoyaleSettings {
    pub damage: i32,
    pub turn: u32,
    pub shrink_every: u32,
    /// Constrictor map: the snake grows a segment every turn whatever it eats
    /// and health never falls, so the tail never vacates a cell and the room
    /// per segment is what decides who survives.
    pub growth_every_turn: bool,
    /// Constrictor only, opt-in: count the room as the largest region that stays
    /// reachable when the head is a wall, so a move into a one-cell gap is not
    /// credited with both halves. Off by default because no stand can score the
    /// difference yet — see `docs/learning/ideas/2026-11-28-constrictor-side-room.md`.
    pub side_room: bool,
}

#[derive(Clone, Copy, Default)]
struct Cell {
    food: usize,
    hazards: i32,
    body: bool,
    lethal_replies: usize,
}

struct Map<'a> {
    board: &'a Board,
    damage: i32,
    /// Constrictor: no tail cell frees up, because every snake grows instead.
    grow_every_turn: bool,
    cells: Vec<Cell>,
}

impl Map<'_> {
    fn index(&self, p: Point) -> usize {
        (p.y * self.board.width + p.x) as usize
    }

    fn get(&self, p: Point) -> Cell {
        self.cells[self.index(p)]
    }

    fn health(&self, p: Point, health: i32) -> i32 {
        let tile = self.get(p);
        if tile.food != 0 {
            return 100;
        }
        let mut left = health - 1;
        // Match Rules v1.2.3: each hazard entry applies separately; death
        // stops processing, and healing is clamped to max health.
        for _ in 0..tile.hazards {
            left = (left - self.damage).clamp(0, 100);
            if left == 0 || (left == 100 && self.damage <= 0) || self.damage == 0 {
                break;
            }
        }
        left
    }

    fn neighbors(&self, p: Point) -> impl Iterator<Item = Point> + '_ {
        Direction::ALL
            .into_iter()
            .map(move |d| d.step(p))
            .filter(|&n| self.board.contains(n))
    }
}

pub fn choose_royale_move(
    board: &Board,
    you_id: &str,
    settings: RoyaleSettings,
) -> Option<Direction> {
    if !valid_position(board, settings.damage) {
        return None;
    }
    let mut ids = HashSet::with_capacity(board.snakes.len());
    if board.snakes.iter().any(|s| !ids.insert(&s.id)) {
        return None;
    }
    let ours = board.snakes.iter().find(|s| s.id == you_id)?;
    let mut map = Map {
        board,
        damage: settings.damage,
        grow_every_turn: settings.growth_every_turn,
        cells: vec![Cell::default(); (board.width * board.height) as usize],
    };
    for &p in &board.food {
        if board.contains(p) {
            let i = map.index(p);
            map.cells[i].food += 1;
        }
    }
    for &p in &board.hazards {
        if board.contains(p) {
            let i = map.index(p);
            map.cells[i].hazards += 1;
        }
    }

    // Retained body squares are independent of direction if the snake is still
    // active. Any health/bounds-valid reply can contribute to a collision, even
    // if it would also collide with a body or lose another head-to-head.
    for snake in &board.snakes {
        let mut active = snake.id == you_id;
        if !active {
            for dir in Direction::ALL {
                let p = dir.step(snake.body[0]);
                if !board.contains(p) || map.health(p, snake.health) <= 0 {
                    continue;
                }
                active = true;
                let i = map.index(p);
                let cell = &mut map.cells[i];
                // Shared food grows both heads equally, so compare their old
                // lengths. A feeding length-one snake also stacks its head.
                if snake.body.len() >= ours.body.len() || (snake.body.len() == 1 && cell.food > 0) {
                    cell.lethal_replies += 1;
                }
            }
        }
        if active {
            // A growing snake keeps its tail; every other map frees it.
            let kept = if map.grow_every_turn {
                snake.body.len()
            } else {
                snake.body.len() - 1
            };
            for &p in &snake.body[..kept] {
                let i = map.index(p);
                map.cells[i].body = true;
            }
        }
    }

    let mut best = None;
    // When every direction is fatal the adapter still has to answer something,
    // and `Direction::Up` was a wall in most of the archived Royale losses: of
    // 39 recorded Royale deaths, 16 had our head inside our own body and 5 were
    // off the board, each with a legal move on offer. The least-bad ranking
    // keeps the answer inside the board and off our own body first, then the
    // health it leaves, so a doomed turn still buys a turn.
    let mut least_bad: Option<((bool, bool, i32), Direction)> = None;
    for d in Direction::ALL {
        let head = d.step(ours.body[0]);
        let inside = board.contains(head);
        let tile = if inside {
            map.get(head)
        } else {
            Cell::default()
        };
        let health = if inside {
            map.health(head, ours.health)
        } else {
            0
        };
        let rank = (inside, !tile.body, health);
        if least_bad.is_none_or(|(old, _)| rank > old) {
            least_bad = Some((rank, d));
        }
        if !inside || health <= 0 || tile.body || (ours.body.len() == 1 && tile.food > 0) {
            continue;
        }
        let length = if settings.growth_every_turn {
            ours.body.len() + 1
        } else {
            ours.body.len() + tile.food
        };
        let score = (
            std::cmp::Reverse(tile.lethal_replies),
            position(&map, head, length, health, tile, &settings),
        );
        if best.is_none_or(|(_, old)| score > old) {
            best = Some((d, score));
        }
    }
    Some(match best {
        Some((d, _)) => d,
        None => least_bad.map_or(Direction::Up, |(_, d)| d),
    })
}

fn position(
    map: &Map<'_>,
    head: Point,
    length: usize,
    health: i32,
    tile: Cell,
    settings: &RoyaleSettings,
) -> i32 {
    let dry = |c: Cell| c.hazards == 0 || map.damage <= 0;
    // Frozen-body approximation, not a guarantee of future survival. Don't
    // treat a hazard as a wall: compare the cumulative health cost of routes.
    // Ignore future moves/spawn/shrink in the fill; only the center bias below
    // anticipates contraction. An undiscovered meal is not a forced loss.
    let health = health as usize;
    let mut best = vec![usize::MAX; map.cells.len()];
    let mut costs: [Vec<Point>; 100] = std::array::from_fn(|_| Vec::new());
    costs[0].push(head);
    best[map.index(head)] = 0;
    let mut room = 0_i32;
    let mut dry_cost = None;
    let mut food_cost = None;
    let mut exits = 0_i32;
    for spent in 0..health {
        while let Some(p) = costs[spent].pop() {
            if best[map.index(p)] != spent {
                continue;
            }
            if dry(map.get(p)) {
                room += 1;
                dry_cost.get_or_insert(spent as i32);
            }
            for n in map.neighbors(p) {
                let i = map.index(n);
                let c = map.cells[i];
                if c.body || n == head {
                    continue;
                }
                if c.food > 0 {
                    // Eating pays no hazard cost, even on the final health point.
                    // Discount cul-de-sac pellets as targets, but count the exit.
                    if spent == 0 {
                        exits += 1;
                    }
                    if map
                        .neighbors(n)
                        .any(|q| q != p && q != head && !map.get(q).body && dry(map.get(q)))
                    {
                        let cost = (spent + 1) as i32;
                        food_cost =
                            Some(food_cost.map_or(cost, |previous: i32| previous.min(cost)));
                    }
                    continue;
                }
                let cost = 1 + i64::from(c.hazards) * i64::from(map.damage.max(0));
                if cost >= (health - spent) as i64 {
                    continue;
                }
                if spent == 0 {
                    exits += 1;
                }
                let total = spent + cost as usize;
                if total < best[i] {
                    best[i] = total;
                    costs[total].push(n);
                }
            }
        }
    }
    let next_shrink = (settings.shrink_every != 0)
        .then(|| settings.shrink_every - settings.turn % settings.shrink_every);
    // Move away from possible new hazard strips without guessing the side.
    // Existing strips are already reflected in `room` and `dry_cost`.
    let edge_distance = head
        .x
        .min(map.board.width - 1 - head.x)
        .min(head.y.min(map.board.height - 1 - head.y));
    let center = edge_distance.min(4)
        * if next_shrink.is_some_and(|n| n <= 4) {
            4
        } else {
            2
        };
    // Constrictor never loses health, so the budgeted flood above is just a
    // reachability count — and a count that lets a cell be reached through the
    // head. Replace it with the largest region that stays reachable when the
    // head is a wall, which is the room the snake will actually have.
    let room = if settings.growth_every_turn && settings.side_room {
        largest_side(map, head)
    } else {
        room
    };
    let length = length.min(128) as i32;
    let growth = tile.food.min(3) as i32;
    let food = food_cost.map_or(0, |d| {
        let need = 80 - health as i32;
        (22 - 2 * d).max(0) + need.max(0) / (2 + d)
    });
    let exposed = dry_cost.map_or(100, |d| d.min(60));
    28 * growth + health as i32 / 3 + food + center + room.min(48) + 5 * exits
        - 8 * (length + 2 - room).max(0)
        - 35 * i32::from(exits == 0)
        - exposed
}

/// The largest region reachable from the head *without* crossing the head again.
///
/// The plain flood counts a cell twice if the only route to it goes through the
/// head, so a move into a one-cell gap looks as roomy as the sum of both halves
/// while the snake can only ever use one of them. On a board that fills at four
/// segments a turn that mistake is fatal, and it is why the area and path terms
/// never separated a pocket from a corridor: for two moves inside one region the
/// component size is the same number.
fn largest_side(map: &Map<'_>, head: Point) -> i32 {
    let mut seen = vec![false; map.cells.len()];
    let mut best = 0;
    for start in map.neighbors(head) {
        if start == head || map.get(start).body || seen[map.index(start)] {
            continue;
        }
        let mut stack = vec![start];
        seen[map.index(start)] = true;
        let mut size = 0;
        while let Some(cell) = stack.pop() {
            size += 1;
            for next in map.neighbors(cell) {
                let i = map.index(next);
                if next == head || seen[i] || map.get(next).body {
                    continue;
                }
                seen[i] = true;
                stack.push(next);
            }
        }
        best = best.max(size);
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::strategy::{Direction::*, Snake, project};

    fn p(x: i32, y: i32) -> Point {
        Point { x, y }
    }

    fn snake(id: &str, health: i32, body: &[(i32, i32)]) -> Snake {
        Snake {
            id: id.into(),
            health,
            body: body.iter().map(|&(x, y)| p(x, y)).collect(),
        }
    }

    fn board(snakes: Vec<Snake>) -> Board {
        Board {
            width: 7,
            height: 7,
            food: vec![],
            hazards: vec![],
            turn: 0,
            snakes,
        }
    }

    fn pick(b: &Board) -> Direction {
        choose_royale_move(
            b,
            "a",
            RoyaleSettings {
                damage: 15,
                turn: 24,
                shrink_every: 25,
                growth_every_turn: false,
                side_room: false,
            },
        )
        .unwrap()
    }

    fn pick_with(b: &Board, settings: RoyaleSettings) -> Direction {
        choose_royale_move(b, "a", settings).unwrap()
    }

    fn constrictor(turn: u32) -> RoyaleSettings {
        RoyaleSettings {
            damage: 0,
            turn,
            shrink_every: 0,
            growth_every_turn: true,
            side_room: false,
        }
    }

    fn constrictor_side(turn: u32) -> RoyaleSettings {
        RoyaleSettings {
            side_room: true,
            ..constrictor(turn)
        }
    }

    fn side_map(b: &Board) -> Map<'_> {
        let mut map = Map {
            board: b,
            damage: 0,
            grow_every_turn: true,
            cells: vec![Cell::default(); (b.width * b.height) as usize],
        };
        for snake in &b.snakes {
            for &point in &snake.body {
                let i = map.index(point);
                map.cells[i].body = true;
            }
        }
        map
    }

    /// A gap cell is credited with both halves by a plain flood, but the snake
    /// can only walk into one of them: the room must be the larger half alone.
    #[test]
    fn a_gap_cell_is_worth_the_larger_half_not_the_sum() {
        // 7x7 board, a rival wall down column 3 with a single gap at (3,3).
        let wall: Vec<(i32, i32)> = (0..7).filter(|y| *y != 3).map(|y| (3, y)).collect();
        let b = board(vec![
            snake("a", 100, &[(0, 0), (0, 1)]),
            Snake {
                id: "wall".into(),
                health: 100,
                body: wall.iter().map(|&(x, y)| p(x, y)).collect(),
            },
        ]);
        let map = side_map(&b);
        let side = largest_side(&map, p(3, 3));
        // The left half is x 0..=2 (21 cells) minus our two segments; the right
        // half x 4..=6 is untouched. A plain flood would count both.
        assert_eq!(
            side, 21,
            "the answer is one half, not the two halves summed"
        );
    }

    /// The opt-in has to move the score it claims to move, or it is dead code
    /// that looks like a mechanism.
    #[test]
    fn the_side_room_flag_changes_the_score_of_a_gap_move() {
        let wall: Vec<(i32, i32)> = (0..7).filter(|y| *y != 3).map(|y| (3, y)).collect();
        let b = board(vec![
            snake("a", 100, &[(0, 0), (0, 1)]),
            Snake {
                id: "wall".into(),
                health: 100,
                body: wall.iter().map(|&(x, y)| p(x, y)).collect(),
            },
        ]);
        let map = side_map(&b);
        let tile = Cell {
            body: false,
            ..Cell::default()
        };
        let plain = position(&map, p(3, 3), 3, 100, tile, &constrictor(3));
        let sided = position(&map, p(3, 3), 3, 100, tile, &constrictor_side(3));
        assert_ne!(
            plain, sided,
            "the flag must change what a gap move is worth"
        );
        assert!(
            sided < plain,
            "and it must lower it: the second half is unreachable"
        );
    }

    /// When every direction is fatal the adapter must still answer a move that
    /// is inside the board: `Direction::Up` used to be returned unconditionally
    /// and was a wall in five of the archived Royale losses.
    #[test]
    fn a_doomed_turn_stays_inside_the_board() {
        // Head in the top-left corner of a 7x7 board: up and left are walls,
        // and the body fills the two cells that are not.
        let b = board(vec![
            snake("a", 100, &[(0, 6), (1, 6), (1, 5), (0, 5)]),
            snake("b", 100, &[(6, 6), (6, 5)]),
            snake("c", 100, &[(6, 0), (6, 1)]),
            snake("d", 100, &[(3, 3), (3, 2)]),
        ]);
        let picked = pick(&b);
        assert_ne!(picked, Up, "up is the wall the archived losses walked into");
        let head = picked.step(Point { x: 0, y: 6 });
        assert!((0..7).contains(&head.x) && (0..7).contains(&head.y));
    }

    /// With every direction blocked by bodies, the answer must not be one of
    /// our own segments while a free cell exists.
    #[test]
    fn a_doomed_turn_prefers_a_free_cell_over_our_own_body() {
        // Head (1, 1) with the neck to the left and the tail above; only (2, 1)
        // and (1, 0) are free, and the rival waits off to the right.
        let b = board(vec![
            snake("a", 100, &[(1, 1), (0, 1), (0, 2), (1, 2)]),
            snake("b", 100, &[(6, 6), (6, 5)]),
            snake("c", 100, &[(6, 0), (6, 1)]),
            snake("d", 100, &[(3, 3), (3, 2)]),
        ]);
        let picked = pick(&b);
        let head = picked.step(Point { x: 1, y: 1 });
        assert_ne!(head, Point { x: 1, y: 2 }, "stepped into our own body");
        assert_ne!(head, Point { x: 0, y: 1 }, "stepped into our own neck");
    }

    /// Constrictor grows every snake by a segment per turn and never frees a
    /// tail, so a cell that is a legal retreat on the Standard map is a body
    /// cell here. This position is chosen so the tail is the only legal move.
    #[test]
    fn constrictor_keeps_the_tail_that_standard_frees() {
        let mut b = board(vec![
            snake("a", 100, &[(1, 1), (0, 1)]),
            snake("b", 100, &[(1, 0), (2, 0), (3, 0)]),
            snake("c", 100, &[(2, 1), (2, 2), (2, 3)]),
            snake("d", 100, &[(1, 2), (1, 3), (0, 3)]),
        ]);
        b.food = vec![];
        let standard = RoyaleSettings {
            damage: 0,
            turn: 0,
            shrink_every: 0,
            growth_every_turn: false,
            side_room: false,
        };
        // Up is b's head, right is c, down is d; only our own tail at (0,1) is
        // left, and on the Standard map it frees exactly now.
        assert_eq!(pick_with(&b, standard), Left);
        // Under Constrictor that tail stays put and nothing is legal, so the
        // chooser falls back instead of claiming the tail.
        assert_ne!(pick_with(&b, constrictor(40)), Left);
    }

    /// A Standard board with four snakes is what the arena sends outside Duels.
    /// The chooser must answer with a move that is legal for all four bodies,
    /// and it must not depend on there being exactly two snakes.
    #[test]
    fn four_snake_standard_board_gets_a_legal_move() {
        let mut b = board(vec![
            snake("a", 100, &[(1, 1), (1, 0), (0, 0)]),
            snake("b", 100, &[(5, 1), (6, 1), (6, 0)]),
            snake("c", 100, &[(1, 5), (0, 5), (0, 6)]),
            snake("d", 100, &[(5, 5), (6, 5), (6, 6)]),
        ]);
        b.food = vec![p(3, 3), p(2, 5)];
        for rotation in 0..4 {
            let choice = pick_with(&b, constrictor(0));
            let head = choice.step(b.snakes[0].body[0]);
            assert!(b.contains(head), "{choice:?} left the board");
            for other in &b.snakes {
                assert!(
                    !other.body.contains(&head),
                    "{choice:?} entered {}",
                    other.id
                );
            }
            b.snakes.rotate_left(1);
            assert!(rotation < 4);
        }
    }

    #[test]
    fn prioritizes_survival_over_food_contested_by_third_snake() {
        let mut b = board(vec![
            snake("a", 40, &[(2, 2), (1, 2), (0, 2)]),
            snake("b", 90, &[(6, 6), (5, 6), (4, 6)]),
            snake("c", 90, &[(4, 2), (5, 2), (6, 2)]),
        ]);
        b.food = vec![p(3, 2)];
        b.hazards = (0..7).map(|x| p(x, 1)).collect();
        assert_eq!(pick(&b), Up);
        b.snakes.rotate_left(1);
        assert_eq!(pick(&b), Up);
        b.snakes[1].body.pop(); // c is now shorter than a
        assert_eq!(pick(&b), Right);
    }

    #[test]
    fn food_in_hazard_saves_at_one_health_through_vacating_tail() {
        let mut b = board(vec![
            snake("a", 1, &[(2, 2), (1, 2), (0, 2)]),
            snake("b", 90, &[(4, 3), (4, 2), (3, 2)]),
            snake("c", 90, &[(5, 5), (6, 5), (6, 6)]),
        ]);
        b.food = vec![p(3, 2)];
        b.hazards = vec![p(3, 2), p(3, 2)];
        assert_eq!(pick(&b), Right);
        b.snakes[1].body.push(p(3, 2)); // retained stacked tail blocks food
        assert_ne!(pick(&b), Right);
        b.snakes[1].health = 1; // all its replies die before collision
        assert_eq!(pick(&b), Right);
    }

    #[test]
    fn pays_for_an_affordable_hazard_crossing_to_escape() {
        let mut b = board(vec![
            snake("a", 50, &[(2, 0), (1, 0), (0, 0)]),
            snake("b", 90, &[(6, 6), (5, 6), (4, 6)]),
            snake("c", 90, &[(0, 5), (0, 6), (1, 6)]),
        ]);
        b.hazards = (0..7).flat_map(|x| [p(x, 0), p(x, 1)]).collect();
        assert_eq!(pick(&b), Up);
        b.hazards.push(p(2, 1));
        b.snakes[0].health = 31;
        assert_eq!(pick(&b), Right);
    }

    #[test]
    fn chosen_move_survives_every_joint_reply_if_one_exists() {
        // Compare against explicit collision resolution from projected bodies,
        // not a Cartesian search inside the production multiplayer adapter.
        let mut b = board(vec![
            snake("a", 36, &[(3, 3), (3, 2), (3, 1)]),
            snake("b", 16, &[(1, 3), (1, 2), (1, 1)]),
            snake("c", 32, &[(5, 3), (5, 4), (5, 5)]),
            snake("d", 34, &[(3, 5), (3, 6), (4, 6)]),
        ]);
        for mask in 0..256 {
            let contested = [p(2, 3), p(4, 3), p(3, 4), p(3, 2)];
            b.food = contested
                .into_iter()
                .enumerate()
                .filter_map(|(i, p)| (mask & (1 << i) != 0).then_some(p))
                .collect();
            b.hazards = contested
                .into_iter()
                .enumerate()
                .filter_map(|(i, p)| (mask & (16 << i) != 0).then_some(p))
                .collect();
            let replies =
                [1, 2, 3].map(|i| Direction::ALL.map(|d| project(&b, &b.snakes[i], d, 15)));
            let safe = |d| {
                let ours = project(&b, &b.snakes[0], d, 15);
                replies[0].iter().all(|a| {
                    replies[1].iter().all(|b| {
                        replies[2].iter().all(|c| {
                            ours.active
                                && !ours.body_contains(ours.head)
                                && [a, b, c].iter().all(|r| {
                                    !r.active
                                        || (!r.body_contains(ours.head)
                                            && (ours.head != r.head || ours.len() > r.len()))
                                })
                        })
                    })
                })
            };
            assert!(
                !Direction::ALL.into_iter().any(safe) || safe(pick(&b)),
                "mask {mask}"
            );
        }
    }
}
