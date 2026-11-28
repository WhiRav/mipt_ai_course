mod strategy;

use std::{
    collections::HashMap,
    env,
    error::Error,
    net::SocketAddr,
    sync::{LazyLock, Mutex},
};

use axum::{
    Json, Router,
    extract::{DefaultBodyLimit, State},
    http::{HeaderMap, HeaderValue, StatusCode},
    routing::{get, post},
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use strategy::{
    Board, Direction, Experiment, MULTI_ADAPTER, Policy, RoyaleSettings, SearchStats,
    choose_move_with_stats, choose_royale_move,
};

#[derive(Deserialize)]
struct MoveRequest {
    turn: u32,
    game: Game,
    board: Board,
    you: You,
}

#[derive(Deserialize)]
struct Game {
    ruleset: Ruleset,
    /// The arena names the board separately from the ruleset, and the two do not
    /// agree: a Royale game arrives as `ruleset.name = "standard"` with
    /// `map = "royale"`, measured on the rejects this host dumped 2026-11-27.
    /// Routing on the ruleset name alone would hand a shrinking, hazard-strewn
    /// board to the duel search.
    #[serde(default)]
    map: String,
    #[serde(default)]
    timeout: Option<u64>,
}

#[derive(Deserialize)]
struct Ruleset {
    name: String,
    #[serde(default)]
    settings: Settings,
}

#[derive(Default, Deserialize)]
#[serde(rename_all = "camelCase")]
struct Settings {
    #[serde(default)]
    hazard_damage_per_turn: i32,
    #[serde(default)]
    royale: RoyaleRules,
}

#[derive(Default, Deserialize)]
#[serde(rename_all = "camelCase")]
struct RoyaleRules {
    #[serde(default)]
    shrink_every_n_turns: u32,
}

#[derive(Deserialize)]
struct You {
    id: String,
    /// The arena's own round-trip measurement for our previous move: a string
    /// in the rules API, a number in some harnesses, absent in fixtures.
    #[serde(default, deserialize_with = "arena_latency")]
    latency: Option<u64>,
}

fn arena_latency<'de, D>(deserializer: D) -> Result<Option<u64>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    Ok(
        Option::<Value>::deserialize(deserializer)?.and_then(|value| match value {
            Value::String(text) => text.parse().ok(),
            Value::Number(number) => number.as_u64(),
            _ => None,
        }),
    )
}

/// Our own compute time of the last move, per game. The arena reports the round
/// trip, so the difference is network plus host overhead: exactly the part that
/// has to come out of the deadline before the search may spend it.
static LAST_COMPUTE_MS: LazyLock<Mutex<HashMap<String, u64>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));

const MIN_MARGIN_MS: u64 = 120;
const OVERHEAD_SLACK_MS: u64 = 60;

fn move_margin(game_id: &str, latency: Option<u64>) -> u64 {
    let compute = LAST_COMPUTE_MS
        .lock()
        .ok()
        .and_then(|known| known.get(game_id).copied());
    match (latency, compute) {
        (Some(latency), Some(compute)) => {
            MIN_MARGIN_MS.max(latency.saturating_sub(compute) + OVERHEAD_SLACK_MS)
        }
        _ => MIN_MARGIN_MS,
    }
}

fn note_compute(game_id: &str, micros: u128) {
    let ms = u64::try_from(micros / 1000).unwrap_or(u64::MAX);
    if let Ok(mut known) = LAST_COMPUTE_MS.lock() {
        if known.len() >= 32 && !known.contains_key(game_id) {
            known.clear();
        }
        known.insert(game_id.to_owned(), ms);
    }
}

#[derive(Serialize)]
struct MoveResponse {
    r#move: Direction,
}

#[derive(Clone, Copy)]
struct AppState {
    policy: Policy,
    diagnostics: bool,
}

type ErrorResponse = (StatusCode, Json<Value>);

/// The arena reads a 422 on `/move` as a broken snake and settles the game, so
/// every refusal here costs a game. The reply says nothing about *why*, and the
/// two causes — a payload that does not parse and a position this engine cannot
/// play — are indistinguishable afterwards, so keep the payload itself. Files
/// are capped so a matchmaking loop cannot fill the disk.
fn note_reject(body: &[u8], reason: &str) {
    eprintln!("move rejected: {reason}");
    let directory = std::path::Path::new("/var/lib/snake");
    if std::fs::create_dir_all(directory).is_err() {
        return;
    }
    let kept = std::fs::read_dir(directory)
        .map(|entries| entries.flatten().count())
        .unwrap_or(0);
    if kept >= 20 {
        return;
    }
    let stamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|since| since.as_millis())
        .unwrap_or(0);
    let _ = std::fs::write(directory.join(format!("reject-{stamp}.json")), body);
}

/// Which engine answers this board. The duel search is the only strength path
/// and it takes exactly one shape: two snakes on a Standard board, which is
/// what Duels sends. Everything else — Standard with three or four snakes,
/// Royale with its hazards and shrinking arena, Constrictor with its mandatory
/// growth — goes to the multi-snake adapter, because a 422 settles the game and
/// a legal move never does.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Mode {
    Duel,
    Multi,
}

fn mode_of(ruleset: &str, map: &str, snakes: usize) -> Mode {
    let standard_board = map.is_empty() || map.eq_ignore_ascii_case("standard");
    if ruleset.eq_ignore_ascii_case("standard") && standard_board && snakes <= 2 {
        Mode::Duel
    } else {
        Mode::Multi
    }
}

/// `/start` and `/end` carry nothing the bot needs, so the payload is not
/// parsed at all: a 422 here would make the arena think the bot is broken for
/// a request that cannot affect play. The body is answered with `{}`.
async fn lifecycle() -> Json<Value> {
    Json(json!({}))
}

async fn select_move(
    State(AppState {
        policy,
        diagnostics,
    }): State<AppState>,
    body: axum::body::Bytes,
) -> Result<(HeaderMap, Json<MoveResponse>), ErrorResponse> {
    let mut request: MoveRequest = match serde_json::from_slice(&body) {
        Ok(request) => request,
        Err(error) => {
            note_reject(&body, &format!("unparsable payload: {error}"));
            return Err((
                StatusCode::UNPROCESSABLE_ENTITY,
                Json(json!({"error": "invalid request body"})),
            ));
        }
    };
    request.board.turn = request.turn;
    let ruleset = request.game.ruleset;
    let timeout = request.game.timeout.unwrap_or(500);
    let you_id = request.you.id.clone();
    let margin = move_margin(&you_id, request.you.latency);
    // Never hand the search less than half the allowance, even if a host
    // reports an overhead that eats the whole budget.
    let timeout_ms = timeout.saturating_sub(margin).max(timeout / 2);
    let policy = match policy {
        Policy::Search { depth, .. } => Policy::Search { depth, timeout_ms },
        Policy::Experiment { profile, .. } => Policy::Experiment {
            profile,
            timeout_ms,
        },
        other => other,
    };
    let damage = ruleset.settings.hazard_damage_per_turn;
    let multi_rules = RoyaleSettings {
        damage,
        turn: request.turn,
        shrink_every: ruleset.settings.royale.shrink_every_n_turns,
        // Constrictor has no food at all: a segment per turn and health that
        // never falls are the whole difference that matters to the adapter.
        growth_every_turn: ruleset.name.eq_ignore_ascii_case("constrictor"),
        // Opt-in: the room a move really leaves, not the room a flood sees when
        // it may cross the head twice. Read once, like every other flag here.
        side_room: side_room(),
    };
    let mode = mode_of(&ruleset.name, &request.game.map, request.board.snakes.len());
    let ruleset_name = ruleset.name.clone();
    let refusal = format!(
        "no legal move: ruleset={} turn={} size={}x{} snakes={:?} you={}",
        ruleset.name,
        request.turn,
        request.board.width,
        request.board.height,
        request
            .board
            .snakes
            .iter()
            .map(|snake| (snake.id.as_str(), snake.health, snake.body.len()))
            .collect::<Vec<_>>(),
        you_id,
    );
    // The search never awaits, so it must not run on a runtime worker: a worker
    // busy for 180 ms cannot accept the next connection, and concurrent moves
    // then answer one full budget apart. The blocking pool is what makes the
    // requests overlap; measured, that is the difference between 542 ms and
    // 183 ms on three simultaneous moves.
    let searched_id = you_id.clone();
    let (direction, stats) = tokio::task::spawn_blocking(move || {
        let mut stats = SearchStats::default();
        let direction = match mode {
            Mode::Duel => {
                choose_move_with_stats(&request.board, &searched_id, damage, policy, &mut stats)
            }
            Mode::Multi => {
                stats.stop = MULTI_ADAPTER;
                choose_royale_move(&request.board, &searched_id, multi_rules)
            }
        };
        (direction, stats)
    })
    .await
    .map_err(|_| {
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({"error": "search failed"})),
        )
    })?;
    let direction = direction.ok_or_else(|| {
        note_reject(&body, &refusal);
        let reason = match mode {
            Mode::Duel => "expected a valid Standard duel position".to_owned(),
            Mode::Multi => format!("expected a valid {ruleset_name} position"),
        };
        (
            StatusCode::UNPROCESSABLE_ENTITY,
            Json(json!({"error": reason})),
        )
    })?;
    note_compute(&you_id, stats.micros);
    let mut headers = HeaderMap::new();
    if diagnostics {
        let value = format!(
            "{},{},{},{}",
            stats.depth, stats.nodes, stats.micros, stats.stop
        );
        headers.insert(
            "x-snake-search",
            HeaderValue::from_str(&value).expect("ASCII diagnostics"),
        );
    }
    Ok((headers, Json(MoveResponse { r#move: direction })))
}

fn app(state: AppState, policy_name: &'static str) -> Router {
    // The manifest version steps a minor number per release, while the crate
    // version is only its floor. SNAKE_VERSION carries the packaged label into
    // the unit, so `GET /` reports the same version the manifest names and a
    // deploy can be verified by asking the bot, not by trusting the file.
    let version = env::var("SNAKE_VERSION").unwrap_or_else(|_| env!("CARGO_PKG_VERSION").into());
    let label = std::sync::Arc::new(format!("{version}-{policy_name}"));
    Router::new()
        .route(
            "/",
            get(move || {
                let label = label.clone();
                async move {
                    Json(json!({"apiversion":"1", "author":"", "version": label.as_str()}))
                }
            }),
        )
        .route("/start", post(lifecycle))
        .route("/move", post(select_move))
        .route("/end", post(lifecycle))
        .layer(DefaultBodyLimit::max(256 * 1024))
        .with_state(state)
}

/// `SNAKE_CONSTRICTOR_SIDE=1` turns on the Constrictor room fix.
///
/// Off by default: it changes the answer on 4.75% of 400 archived Constrictor
/// positions, and no stand available here can score whether that is better, so
/// it stays an experiment rather than a default.
fn side_room() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| std::env::var("SNAKE_CONSTRICTOR_SIDE").is_ok_and(|value| value != "0"))
}

fn main() -> Result<(), Box<dyn Error>> {
    let address: SocketAddr = env::var("SNAKE_BIND")
        .unwrap_or_else(|_| "127.0.0.1:8080".into())
        .parse()?;
    let experiment = |profile, name| {
        (
            Policy::Experiment {
                profile,
                timeout_ms: 500,
            },
            name,
        )
    };
    let (policy, policy_name) =
        match env::var("SNAKE_POLICY").as_deref().unwrap_or("joint-apex-late") {
        "m1" => (Policy::Tactical, "m1"),
        "pos-v1" => (Policy::Positional, "pos-v1"),
        "eval-v2" => (
            Policy::Search {
                depth: 1,
                timeout_ms: 500,
            },
            "eval-v2",
        ),
        "joint-v1" => (
            Policy::Search {
                depth: 2,
                timeout_ms: 500,
            },
            "joint-v1",
        ),
        "joint-forced-1" => experiment(Experiment::Forced1, "joint-forced-1"),
        "joint-d3" => experiment(Experiment::D3, "joint-d3"),
        "joint-d4-ordered" => experiment(Experiment::D4Ordered, "joint-d4-ordered"),
        "joint-d4-voronoi" => experiment(Experiment::D4Voronoi, "joint-d4-voronoi"),
        "joint-d5-voronoi" => experiment(Experiment::D5Voronoi, "joint-d5-voronoi"),
        "joint-food-voronoi" => experiment(Experiment::FoodVoronoi, "joint-food-voronoi"),
        "joint-d5-food-voronoi" => experiment(Experiment::D5FoodVoronoi, "joint-d5-food-voronoi"),
        "joint-deep-voronoi" => experiment(Experiment::DeepVoronoi, "joint-deep-voronoi"),
        "joint-deep-food-voronoi" => experiment(Experiment::DeepFoodVoronoi, "joint-deep-food-voronoi"),
        "joint-mo-voronoi" => experiment(Experiment::MoveOrderVoronoi, "joint-mo-voronoi"),
        "joint-mo-food-voronoi" => experiment(Experiment::MoveOrderFoodVoronoi, "joint-mo-food-voronoi"),
        "joint-k-voronoi" => experiment(Experiment::KillerVoronoi, "joint-k-voronoi"),
        "joint-k-deep-voronoi" => experiment(Experiment::KillerDeepVoronoi, "joint-k-deep-voronoi"),
        "joint-k8-voronoi" => experiment(Experiment::KillerD8Voronoi, "joint-k8-voronoi"),
        "joint-k8-raw" => experiment(Experiment::KillerD8RawVoronoi, "joint-k8-raw"),
        "joint-deep-space" => experiment(Experiment::DeepSpaceVoronoi, "joint-deep-space"),
        "joint-deep-mob" => experiment(Experiment::DeepMobilityVoronoi, "joint-deep-mob"),
        "joint-deep-mob-f" => experiment(Experiment::DeepMobForced, "joint-deep-mob-f"),
        "joint-k8-mob" => experiment(Experiment::KillerD8MobVoronoi, "joint-k8-mob"),
        "joint-k10-voronoi" => experiment(Experiment::KillerD10Voronoi, "joint-k10-voronoi"),
        "joint-k10-mob" => experiment(Experiment::KillerD10MobVoronoi, "joint-k10-mob"),
        "joint-k10-trap" => experiment(Experiment::KillerD10TrapVoronoi, "joint-k10-trap"),
        "joint-k10-grow" => experiment(Experiment::KillerD10GrowVoronoi, "joint-k10-grow"),
        "joint-k10-relmob" => experiment(Experiment::KillerD10RelMobVoronoi, "joint-k10-relmob"),
        "joint-k10-trap2" => experiment(Experiment::KillerD10Trap2Voronoi, "joint-k10-trap2"),
        "joint-apex" => experiment(Experiment::ApexVoronoi, "joint-apex"),
        "joint-apex-late" => experiment(Experiment::ApexLate, "joint-apex-late"),
        "joint-apex-165" => experiment(Experiment::ApexLate165, "joint-apex-165"),
        "joint-apex-150" => experiment(Experiment::ApexLate150, "joint-apex-150"),
        "joint-apex-slack" => experiment(Experiment::ApexSlack, "joint-apex-slack"),
        "joint-apex-mob" => experiment(Experiment::ApexMob, "joint-apex-mob"),
        "joint-apex-narrow" => experiment(Experiment::ApexNarrow, "joint-apex-narrow"),
        "joint-apex-fast" => experiment(Experiment::ApexFast, "joint-apex-fast"),
        "joint-apex-press" => experiment(Experiment::ApexPress, "joint-apex-press"),
        "joint-apex-time" => experiment(Experiment::ApexTime, "joint-apex-time"),
        "joint-apex-partial" => experiment(Experiment::ApexPartial, "joint-apex-partial"),
        "joint-apex-contact" => experiment(Experiment::ApexContact, "joint-apex-contact"),
        "joint-food-race" => experiment(Experiment::FoodRace, "joint-food-race"),
        "joint-food-exit" => experiment(Experiment::FoodExit, "joint-food-exit"),
        "joint-choke" => experiment(Experiment::Choke, "joint-choke"),
        "joint-d4" => experiment(Experiment::D4, "joint-d4"),
        "joint-escape" => experiment(Experiment::Escape, "joint-escape"),
        "joint-territory" => experiment(Experiment::Territory, "joint-territory"),
        _ => return Err("unknown SNAKE_POLICY (m1, pos-v1, eval-v2, joint-v1, joint-forced-1, joint-d3, joint-d4, joint-d4-ordered, joint-d4-voronoi, joint-d5-voronoi, joint-food-voronoi, joint-d5-food-voronoi, joint-deep-voronoi, joint-deep-food-voronoi, joint-mo-voronoi, joint-mo-food-voronoi, joint-k-voronoi, joint-k-deep-voronoi, joint-k8-voronoi, joint-k8-raw, joint-deep-space, joint-deep-mob, joint-deep-mob-f, joint-k8-mob, joint-k10-voronoi, joint-k10-mob, joint-k10-trap, joint-k10-grow, joint-k10-relmob, joint-k10-trap2, joint-apex, joint-apex-late, joint-apex-165, joint-apex-150, joint-apex-slack, joint-apex-mob, joint-apex-narrow, joint-apex-fast, joint-apex-press, joint-apex-time, joint-apex-partial, joint-apex-contact, joint-choke, joint-food-race, joint-food-exit, joint-escape, joint-territory)".into()),
    };
    // The arena runs several games at once and sends their moves together. The
    // search never awaits, so on a single-threaded runtime the second game's
    // move waits for the first game's full budget: measured, three concurrent
    // requests answer in 182, 362 and 542 ms, and everything past 500 ms is
    // recorded as a timeout. `move_margin` protects one move from network jitter
    // and cannot see a queue, so the queue has to go instead.
    let workers: usize = env::var("SNAKE_WORKERS")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(8)
        .max(1);
    tokio::runtime::Builder::new_multi_thread()
        .worker_threads(workers)
        .enable_all()
        .build()?
        .block_on(async {
            let listener = tokio::net::TcpListener::bind(address).await?;
            eprintln!("snake-duels listening on {}", listener.local_addr()?);
            let state = AppState {
                policy,
                diagnostics: env::var("SNAKE_SEARCH_STATS").as_deref() == Ok("1"),
            };
            axum::serve(listener, app(state, policy_name)).await
        })?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Duels is a Standard board with two snakes; that is the only shape the
    /// duel search takes. Everything else has to reach the multi-snake adapter,
    /// because a refusal is recorded as a broken snake and settles the game.
    #[test]
    fn every_mode_reaches_an_engine() {
        assert_eq!(mode_of("standard", "standard", 2), Mode::Duel);
        assert_eq!(mode_of("standard", "", 2), Mode::Duel);
        assert_eq!(mode_of("standard", "standard", 4), Mode::Multi);
        assert_eq!(mode_of("standard", "standard", 6), Mode::Multi);
        assert_eq!(mode_of("royale", "royale", 4), Mode::Multi);
        assert_eq!(mode_of("royale", "royale", 2), Mode::Multi);
        assert_eq!(mode_of("constrictor", "empty", 4), Mode::Multi);
        assert_eq!(mode_of("constrictor", "empty", 2), Mode::Multi);
        assert_eq!(mode_of("squad", "standard", 4), Mode::Multi);
        assert_eq!(mode_of("Standard", "standard", 2), Mode::Duel);
        assert_eq!(mode_of("STANDARD", "standard", 3), Mode::Multi);
        // The arena sends Royale under the standard ruleset name, with the map
        // naming the board. Two snakes there is still not a duel.
        assert_eq!(mode_of("standard", "royale", 2), Mode::Multi);
        assert_eq!(mode_of("standard", "royale", 4), Mode::Multi);
        // One snake left is the CLI asking before the game-over stage runs.
        assert_eq!(mode_of("standard", "standard", 1), Mode::Duel);
    }
}
