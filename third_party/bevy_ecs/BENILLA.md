# benilla's `bevy_ecs` fork — what differs from upstream, and how to check

Upstream: [`bevyengine/bevy`](https://github.com/bevyengine/bevy) (`bevy_ecs`), MIT OR Apache-2.0,
version `0.18.1`, the version the workspace lock resolves to. Wired in through
`[patch.crates-io]` in the workspace root. The crate is copied from the cargo registry as
published (`src/`, `Cargo.toml`, `README.md`, `clippy.toml`, the two licence files), except that
the three `[[example]]` targets are dropped from `Cargo.toml` and `examples/` is not copied. Every
hunk is marked `BENILLA:`.

## Why a fork exists at all

An archetype is one set of components, and Bevy never frees one. A unit gains and loses many
components on its own (a path, a cast, a fade, its parts as they load), so a fight makes new sets
all the time: a 40-man raid makes about 20 a second and holds over 3000 after a minute. Every
query keeps a list of the archetypes it matches, and two things about that list cost more as the
world's archetypes grow; a third is paid once, at launch:

- **Taking in one new archetype walks all the old ones.** `QueryState::update_archetypes` goes
  through every archetype that holds the query's rarest required component and skips those it has
  seen. Every query pays this in each frame that made an archetype: 4 % of the main thread in the
  raid's first minute, and more the longer the session.
- **A system's first run matches every query it holds.** `Query`'s `init_state` fills the list,
  and the first `get_param` brings it up to date again. A net handler that lends the script call
  host holds hundreds of queries and uses few, and is built when the first packet of its kind
  comes: 5 to 46 ms, in the frame that handles the packet.

- **The first run of a schedule tests every pair of its systems, twice.** Update has about a
  thousand systems: 0.55 s before the login screen shows.

## The patch

- **`src/query/state.rs`, `update_archetypes_unsafe_world_cell`:** where fewer archetypes are new
  than hold the rarest required component, the new ones are walked instead. `new_archetype` tests
  each against the whole query either way, so the same archetypes match.
- **`src/system/system_param.rs`, `Query::init_state`:** the state is left unmatched
  (`new_uninitialized`, made `pub(crate)`). Every path from a system's state to a `Query`
  (`get_param`, and the validation of `Single` and `Populated`) goes through
  `query_unchecked_with_ticks`, which updates it first. A state made with `World::query` or
  `QueryState::new` is matched when made, as upstream.

- **`src/schedule/schedule.rs`, `build_schedule`:** the list of ambiguous system pairs is made only
  when `ambiguity_detection` asks for it. Upstream always makes it, and with the default `Ignore`
  nothing reads it: 0.35 s of the first frame here.
- **`src/schedule/executor/multi_threaded.rs`, `init`:** which systems may not run together is
  worked out on several threads (`conflicting_pairs`), the same pairs tested the same way.

## How to check

`diff -r <registry>/bevy_ecs-0.18.1 third_party/bevy_ecs` shows the hunks above, the dropped
`[[example]]` blocks, this file, and the files not copied (`examples/`, `Cargo.lock`,
`Cargo.toml.orig`, `.cargo_vcs_info.json`, `.cargo-ok`).
`fast_bevy::vendored_ecs_tests` in `benilla-world` checks that the lock resolves bevy_ecs to this
path with the hunks present, and that queries match what a fresh one does as archetypes are added.

## When to drop it

When bevy leaves 0.18: read whether `update_archetypes` still walks the seen archetypes, then
delete this directory and the `bevy_ecs` line under `[patch.crates-io]`, or carry the hunks over.
