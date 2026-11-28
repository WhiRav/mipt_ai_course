use super::{Board, Direction, Point, Projection};

const FOOD: u8 = 1;
const HAZARD: u8 = 2;
const OCCUPIED: u8 = 4;
const VISITED: u8 = 8;

pub(super) struct Evaluator<'a> {
    board: &'a Board,
    terrain: Vec<u8>,
    cells: Vec<u8>,
    queue: Vec<(Point, i32)>,
}

impl<'a> Evaluator<'a> {
    pub(super) fn new(board: &'a Board, damage: i32) -> Self {
        let size = (board.width * board.height) as usize;
        let mut terrain = vec![0; size];
        for &food in &board.food {
            if board.contains(food) {
                terrain[index(board, food)] |= FOOD;
            }
        }
        if damage > 0 {
            for &hazard in &board.hazards {
                if board.contains(hazard) {
                    terrain[index(board, hazard)] |= HAZARD;
                }
            }
        }
        Self {
            board,
            terrain,
            cells: vec![0; size],
            queue: Vec::with_capacity(size),
        }
    }

    pub(super) fn score(&mut self, ours: &Projection<'_>, theirs: &Projection<'_>) -> i32 {
        self.cells.copy_from_slice(&self.terrain);
        self.queue.clear();
        for &point in ours
            .retained
            .iter()
            .chain(theirs.retained)
            .chain([&theirs.head])
        {
            self.cells[index(self.board, point)] |= OCCUPIED;
        }
        for head in [ours.head, theirs.head] {
            self.cells[index(self.board, head)] &= !FOOD;
        }
        self.cells[index(self.board, ours.head)] |= VISITED;
        self.queue.push((ours.head, 0));
        let mut exits = 0;
        let mut nearest_food = i32::MAX;
        let mut cursor = 0;
        while let Some(&(cell, distance)) = self.queue.get(cursor) {
            cursor += 1;
            for direction in Direction::ALL {
                let next = direction.step(cell);
                if !self.board.contains(next) {
                    continue;
                }
                let flags = &mut self.cells[index(self.board, next)];
                if *flags & (VISITED | OCCUPIED) != 0 {
                    continue;
                }
                *flags |= VISITED;
                if *flags & FOOD != 0 {
                    nearest_food = nearest_food.min(distance + 1);
                }
                // Treat a damaging hazard as an obstacle, except food can be a destination.
                if *flags & HAZARD == 0 {
                    exits += i32::from(distance == 0);
                    self.queue.push((next, distance + 1));
                } else if *flags & FOOD != 0 {
                    exits += i32::from(distance == 0);
                }
            }
        }
        let area = self.queue.len().min(64) as i32;
        let trap = match exits {
            0 => 64,
            1 => 16,
            _ => 0,
        };
        let food = if ours.health > 24 {
            0
        } else if nearest_food <= ours.health {
            2 * (25 - nearest_food)
        } else {
            -48
        };
        let length = (ours.len() as i32 - theirs.len() as i32).clamp(-8, 8);
        4 * area - trap + ours.health.min(32) + food + 2 * length
    }
}

fn index(board: &Board, point: Point) -> usize {
    (point.y * board.width + point.x) as usize
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::strategy::{Snake, project};

    #[test]
    fn reachable_food_beats_food_behind_body_wall() {
        let p = |x, y| Point { x, y };
        let ours = Snake {
            id: "a".into(),
            health: 10,
            body: vec![p(2, 2), p(2, 1), p(2, 0)],
        };
        let theirs = Snake {
            id: "b".into(),
            health: 100,
            body: vec![p(4, 3), p(4, 2), p(4, 1), p(4, 0), p(5, 0)],
        };
        let mut board = Board {
            width: 7,
            height: 5,
            food: vec![p(5, 2)],
            hazards: vec![],
            turn: 0,
            snakes: vec![],
        };
        let a = project(&board, &ours, Direction::Right, 14);
        let b = project(&board, &theirs, Direction::Up, 14);
        let blocked = Evaluator::new(&board, 14).score(&a, &b);
        board.food = vec![p(3, 3)];
        let reachable = Evaluator::new(&board, 14).score(&a, &b);
        assert_eq!(reachable - blocked, 96);
    }
}
