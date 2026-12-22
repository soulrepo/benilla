//! The group getters' questions at the call, the call host's half of
//! [`benilla_ui::script::GroupCellsQuery`] and its kin: the roster cells and the members' records
//! as of the drain's place ([`crate::ui_unit::views::ViewStores::roster`]), each member found as of
//! there too, each answer derived as the feed derives its snapshot ([`super::feed`]). The reference
//! reads the party slots, the leader cell, the loot cells and the raid rows when the getter runs
//! (`GetNumPartyMembers` `0x4e86d0`, `GetRaidRosterInfo` `0x4bb560`), so a listener reads its own
//! packet's roster.

use bevy::ecs::change_detection::Tick;
use bevy::ecs::system::{SystemChangeTick, SystemParam};
use bevy::prelude::*;

use benilla_ui::script::{
    group_token, GroupCells, GroupCellsQuery, GroupRow, GroupRows, GroupRowsQuery,
    MemberOrPetQuery, MemberQuery, Membership, RaidMemberInfo, RaidRowQuery, RosterName,
    RosterNames, RosterNamesQuery, RosterTokenMatch, RowQuery, UnitBase, UnitTokensOfQuery,
};

use super::feed::{loot_read, raid_row_at, RaidSelf, RowReads};
use super::GroupState;
use crate::names::NameCache;
use crate::net::{Guid, GuidIndex, ObjectStore, SelfPlayer};
use crate::ui_unit::views::ViewStores;

/// Per-system-run cached snapshot of `(player, pet, party[4], raid[40])` for O(1) zero-allocation
/// `unit_tokens_of` resolution, invalidated automatically on any ECS system run boundary,
/// `GroupState` mutation, or `UnitViews` rewind/apply step.
pub(crate) struct RosterTokenCache {
    run_tick: Option<Tick>,
    views_gen: u64,
    group_changed: Option<Tick>,
    me: u64,
    me_pet: u64,
    party: [(u64, u64); 4],
    raid: [(u64, u64); 40],
    raid_len: usize,
}

impl Default for RosterTokenCache {
    fn default() -> Self {
        Self {
            run_tick: None,
            views_gen: 0,
            group_changed: None,
            me: 0,
            me_pet: 0,
            party: [(0, 0); 4],
            raid: [(0, 0); 40],
            raid_len: 0,
        }
    }
}

/// What the group getters read as they run.
#[derive(SystemParam)]
pub(crate) struct RosterLive<'w, 's> {
    group: Option<Res<'w, GroupState>>,
    stores: ViewStores<'w, 's>,
    index: Option<Res<'w, GuidIndex>>,
    me: Query<'w, 's, (Entity, &'static Guid), With<SelfPlayer>>,
    names: Option<Res<'w, NameCache>>,
    tables: crate::ui_unit::NameTables<'w>,
    areas: Option<Res<'w, crate::area::AreaTableRes>>,
    here: benilla_world::world_point::AreaUnderfoot<'w>,
    ticks: SystemChangeTick,
    token_cache: Local<'s, RosterTokenCache>,
}

impl RosterLive<'_, '_> {
    /// The object the manager holds under `guid`, as of here (`0x468460`).
    fn held(&self, guid: u64) -> Option<&ObjectStore> {
        let entity = self.index.as_deref().and_then(|i| i.0.get(&guid).copied());
        self.stores.at(guid, entity)
    }

    /// Our guid while the object manager holds our object, as of here (`0x468550`), else 0.
    fn own(&self) -> Option<(u64, &ObjectStore)> {
        let (entity, guid) = self.me.iter().next()?;
        Some((guid.0, self.stores.at(guid.0, Some(entity))?))
    }

    /// The cells: `None` in a harness without the roster.
    fn cells(&self) -> Option<GroupCells> {
        let group = self.group.as_deref()?;
        let cells = self.stores.roster(group);
        let own = self.own().map(|(guid, _)| guid);
        let mut party = [0; 4];
        for (slot, m) in party.iter_mut().zip(cells.party_slots()) {
            *slot = m.guid;
        }
        let (method, master_looter, loot_threshold) = loot_read(cells, own);
        Some(GroupCells {
            party,
            raid_count: cells.raid_rows().count() as u32,
            leader_index: cells.leader_index,
            leader_guid: cells.leader,
            own_guid: own.unwrap_or(0),
            loot_method: method.to_string(),
            master_looter,
            loot_threshold,
        })
    }

    /// The raid row at 0-based `index`.
    fn raid_row(&self, index: usize) -> Option<Option<RaidMemberInfo>> {
        let group = self.group.as_deref()?;
        let areas = self.areas.as_deref();
        let me = self.own().map(|(guid, store)| RaidSelf {
            guid,
            level: store.0.unit_level().unwrap_or(0),
            area: self.here.area(),
            dead: store.0.unit_is_dead(),
            class: store.0.unit_class(),
        });
        let zone_name = |area: u32| {
            let areas = areas?;
            // A member's wire zone is already a zone; our own area is the finest leaf, so walk it
            // up. `top_zone` leaves a zone as it is, so one resolver serves both.
            areas
                .0
                .name(areas.0.top_zone(area).unwrap_or(area))
                .map(str::to_string)
        };
        let held = |guid: u64| self.held(guid);
        let reads = RowReads {
            cells: self.stores.roster(group),
            records: self.stores.records(&group.stats),
            me: me.as_ref(),
            held: &held,
            names: self.names.as_deref()?,
            unit_names: self.tables.get(),
            zone_name: &zone_name,
        };
        Some(raid_row_at(&reads, index))
    }

    /// Where `guid` stands: the active player's guid or a party slot's (`0x4e7f70`), a raid row's
    /// (`0x4baee0`) with its rank.
    fn member(&self, guid: u64) -> Option<Membership> {
        let group = self.group.as_deref()?;
        let cells = self.stores.roster(group);
        let own = self.own().map_or(0, |(guid, _)| guid);
        // The stored row's rank (`[row+0xc]`).
        let rank = (guid != 0)
            .then(|| cells.raid.iter().find(|r| r.guid == guid).map(|r| r.rank))
            .flatten();
        Some(Membership {
            party: guid != 0 && (guid == own || cells.party_slots().any(|m| m.guid == guid)),
            raid: rank.is_some(),
            rank,
        })
    }

    /// `0x4e8fa0` (party slots) or `0x4bafd0` (raid rows): `guid` is a row's member, or the pet of
    /// one, which a held member's descriptor names (charm, else summon), else its record while the
    /// record reads online. A zero guid is nobody, and the party's slots hold no player.
    fn member_or_pet(&self, guid: u64, raid: bool) -> Option<bool> {
        let group = self.group.as_deref()?;
        let cells = self.stores.roster(group);
        let records = self.stores.records(&group.stats);
        let rows: Vec<u64> = if raid {
            cells.raid_rows().collect()
        } else {
            cells.party_slots().map(|m| m.guid).collect()
        };
        Some(
            guid != 0
                && rows.into_iter().any(|member| {
                    member == guid
                        || super::records::pet_guid_in(
                            records,
                            member,
                            self.held(member).map(|s| &s.0),
                            true,
                        ) == Some(guid)
                }),
        )
    }

    /// The party slots and the stored raid rows as the by-name roster passes walk them
    /// (`0x493b22`, `0x493ba7`), each held while the object manager holds a unit under its guid
    /// (`0x493b46`, `0x493bde`).
    fn roster_names(&self) -> Option<RosterNames> {
        let group = self.group.as_deref()?;
        let cells = self.stores.roster(group);
        let entry = |name: &str, guid: u64| RosterName {
            name: name.to_string(),
            guid,
            held: self.held(guid).is_some_and(|s| s.is_unit()),
        };
        Some(RosterNames {
            party: cells
                .party_slots()
                .map(|m| entry(&m.name, m.guid))
                .collect(),
            raid: cells.raid.iter().map(|r| entry(&r.name, r.guid)).collect(),
        })
    }

    /// The group row a token names: its member, and the pet its record names.
    fn row(&self, base: UnitBase) -> Option<GroupRow> {
        let group = self.group.as_deref()?;
        let cells = self.stores.roster(group);
        let records = self.stores.records(&group.stats);
        let nth = |row: u32| usize::try_from(row).ok();
        let pet = |member: u64, online_only: bool| {
            super::records::pet_guid_in(records, member, None, online_only).unwrap_or(0)
        };
        let (member, pet_record) = match base {
            UnitBase::Party(row) | UnitBase::PartyPet(row) => {
                let member = nth(row)
                    .and_then(|row| cells.party_slots().nth(row))
                    .map_or(0, |m| m.guid);
                (member, pet(member, true))
            }
            UnitBase::Raid(row) | UnitBase::RaidPet(row) => {
                let member = nth(row)
                    .and_then(|row| cells.raid_rows().nth(row))
                    .unwrap_or(0);
                (member, pet(member, false))
            }
            _ => return None,
        };
        Some(GroupRow { member, pet_record })
    }

    /// Every party and raid row as [`Self::row`] reads it, as of here — in one O(N) pass rather
    /// than calling `cells.raid_rows().nth(i)` inside `0..40` (O(40²)).
    fn rows(&self) -> Option<GroupRows> {
        let group = self.group.as_deref()?;
        let cells = self.stores.roster(group);
        let records = self.stores.records(&group.stats);
        let pet = |member: u64, online_only: bool| {
            super::records::pet_guid_in(records, member, None, online_only).unwrap_or(0)
        };
        let mut party = [GroupRow::default(); 4];
        for (dst, m) in party.iter_mut().zip(cells.party_slots()) {
            dst.member = m.guid;
            dst.pet_record = pet(m.guid, true);
        }
        let mut raid = Vec::with_capacity(40);
        for member in cells.raid_rows().take(40) {
            raid.push(GroupRow {
                member,
                pet_record: pet(member, false),
            });
        }
        raid.resize(40, GroupRow::default());
        Some(GroupRows { party, raid })
    }

    /// Cached lookup of `guid` against `player`, `pet`, `party[pet]1..4`, and `raid[pet]1..40`.
    fn unit_tokens_of(&mut self, guid: u64) -> Option<RosterTokenMatch> {
        let group_ref = self.group.as_ref()?;
        let this_run = self.ticks.this_run();
        let views_gen = self.stores.token_gen();
        let group_changed = group_ref.last_changed();
        if self.token_cache.run_tick != Some(this_run)
            || self.token_cache.views_gen != views_gen
            || self.token_cache.group_changed != Some(group_changed)
        {
            let group = &**group_ref;
            let cells = self.stores.roster(group);
            let records = self.stores.records(&group.stats);
            let (me, me_pet) = match self.own() {
                Some((g, store)) => (g, store.0.unit_pet_guid().unwrap_or(0)),
                None => (0, 0),
            };
            let mut party = [(0u64, 0u64); 4];
            for (dst, m) in party.iter_mut().zip(cells.party_slots()) {
                let p = if m.guid != 0 {
                    super::records::pet_guid_in(
                        records,
                        m.guid,
                        self.held(m.guid).map(|s| &s.0),
                        true,
                    )
                    .unwrap_or(0)
                } else {
                    0
                };
                *dst = (m.guid, p);
            }
            let mut raid = [(0u64, 0u64); 40];
            let mut raid_len = 0usize;
            for member in cells.raid_rows().take(40) {
                let p = if member != 0 {
                    super::records::pet_guid_in(
                        records,
                        member,
                        self.held(member).map(|s| &s.0),
                        false,
                    )
                    .unwrap_or(0)
                } else {
                    0
                };
                raid[raid_len] = (member, p);
                raid_len += 1;
            }
            let cache = &mut *self.token_cache;
            cache.run_tick = Some(this_run);
            cache.views_gen = views_gen;
            cache.group_changed = Some(group_changed);
            cache.me = me;
            cache.me_pet = me_pet;
            cache.party = party;
            cache.raid = raid;
            cache.raid_len = raid_len;
        }
        let cache = &*self.token_cache;
        if guid == 0 || cache.me == 0 {
            return Some(RosterTokenMatch {
                active_player_present: cache.me != 0,
                ..Default::default()
            });
        }
        let party = cache.party.iter().enumerate().find_map(|(i, &(m, p))| {
            if m == guid {
                group_token(false, false, i)
            } else if m != 0 && p == guid {
                group_token(false, true, i)
            } else {
                None
            }
        });
        let raid = cache.raid[..cache.raid_len]
            .iter()
            .enumerate()
            .find_map(|(i, &(m, p))| {
                if m == guid {
                    group_token(true, false, i)
                } else if m != 0 && p == guid {
                    group_token(true, true, i)
                } else {
                    None
                }
            });
        Some(RosterTokenMatch {
            active_player_present: true,
            me: cache.me == guid,
            me_pet: cache.me_pet == guid,
            party,
            raid,
        })
    }
}

impl crate::script_calls::live::LiveFamily for RosterLive<'_, '_> {
    fn answer(&mut self, ask: &mut benilla_ui::script::live::LiveAsk<'_>) -> bool {
        ask.answer(|q: &UnitTokensOfQuery| self.unit_tokens_of(q.0))
            || ask.answer(|_: &GroupCellsQuery| self.cells())
            || ask.answer(|q: &RaidRowQuery| self.raid_row(q.0))
            || ask.answer(|q: &MemberQuery| self.member(q.0))
            || ask.answer(|q: &RowQuery| self.row(q.0))
            || ask.answer(|_: &GroupRowsQuery| self.rows())
            || ask.answer(|q: &MemberOrPetQuery| self.member_or_pet(q.guid, q.raid))
            || ask.answer(|_: &RosterNamesQuery| self.roster_names())
    }
}
