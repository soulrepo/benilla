//! `WOW_PROBE_LOOK`: the scripted mouse-turn, which drives the per-frame facing stream a key press
//! cannot.
//!
//! Format: `WOW_PROBE_LOOK="<deg_per_sec>@<start_s>:<duration_s>[;...]"`, e.g. `"90@20:6"` turns
//! the aim 90 degrees/s for 6 s from 20 s in; a negative rate turns the other way. It writes
//! [`Player::face_yaw`] directly, since the look session gates on the OS cursor being inside the
//! viewport; from there it is the path a mouse-turn takes to `MSG_MOVE_SET_FACING`.

use bevy::prelude::*;

use crate::player::Player;
use benilla_world::schedule::WorldStage;

use super::ProbeClock;

/// One scripted turn: `rate` (rad/s) over a window in wall-clock seconds ([`ProbeClock`]); the
/// virtual clock clamps its delta to 250 ms, which would under-rotate across a hitch.
struct Turn {
    rate: f32,
    at: f32,
    until: f32,
}

impl Turn {
    /// The seconds of this turn inside the frame that took `dt` and ends at `now`: a turn's frames
    /// add up to its duration however they fall, so a scripted run keeps its heading.
    fn share(&self, now: f32, dt: f32) -> f32 {
        (now.min(self.until) - (now - dt).max(self.at)).max(0.0)
    }
}

#[derive(Resource)]
pub(crate) struct ProbeLook {
    turns: Vec<Turn>,
}

/// Parses `WOW_PROBE_LOOK`; unparseable entries are skipped with a warning.
pub(crate) fn from_env() -> Option<ProbeLook> {
    let spec = std::env::var("WOW_PROBE_LOOK").ok()?;
    let turns: Vec<Turn> = spec
        .split(';')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .filter_map(|s| {
            let (rate, rest) = s.split_once('@')?;
            let (at, dur) = rest.split_once(':')?;
            match (
                rate.trim().parse::<f32>(),
                at.trim().parse::<f32>(),
                dur.trim().parse::<f32>(),
            ) {
                (Ok(rate), Ok(at), Ok(dur)) => Some(Turn {
                    rate: rate.to_radians(),
                    at,
                    until: at + dur,
                }),
                _ => {
                    warn!("probe-look: unparseable turn {s:?} (want e.g. 90@20:6) — skipped");
                    None
                }
            }
        })
        .collect();
    (!turns.is_empty()).then_some(ProbeLook { turns })
}

/// Rotates the aim for every turn whose window covers this frame, before the controller, so the
/// same frame streams it.
pub(crate) fn drive_probe_look(
    probe: Res<ProbeLook>,
    time: ProbeClock,
    mut player: ResMut<Player>,
    self_player: Query<(), With<crate::net::SelfPlayer>>,
) {
    if self_player.is_empty() {
        return; // in-world only, like the other probes
    }
    let now = time.elapsed_secs();
    let dt = time.delta_secs();
    let turned: f32 = probe.turns.iter().map(|t| t.rate * t.share(now, dt)).sum();
    if turned != 0.0 {
        player.turn_aim(turned);
    }
}

/// Registers `WOW_PROBE_LOOK` before [`crate::player::control`]; inert if the script parses to
/// nothing.
pub(crate) struct ProbeLookPlugin;

impl Plugin for ProbeLookPlugin {
    fn build(&self, app: &mut App) {
        let Some(look) = from_env() else {
            return;
        };
        app.insert_resource(look).add_systems(
            Update,
            drive_probe_look
                .in_set(WorldStage::Input)
                .before(crate::player::PlayerControlSet)
                .in_set(crate::client_state::InWorldGated),
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_turn_adds_up_whatever_the_frames() {
        let turn = Turn {
            rate: 1.0,
            at: 0.5,
            until: 0.8,
        };
        for frame in [0.004, 0.011, 0.07, 0.4] {
            let turned: f32 = (1..)
                .map(|i| i as f32 * frame)
                .take_while(|now| *now < 2.0)
                .map(|now| turn.share(now, frame))
                .sum();
            assert!((turned - 0.3).abs() < 1e-4, "{frame}: {turned}");
        }
    }
}
