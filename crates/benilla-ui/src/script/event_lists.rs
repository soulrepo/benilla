//! Each event's listeners in registration order, the list the reference's walk follows (`0x703e50`).

use crate::fast_map::FastHashMap;
use crate::widget::FrameHandle;

/// A registered frame with its script id.
pub(crate) type Listener = (FrameHandle, u32);

/// An event name's place in [`EventLists`], good for the lists' life: a list may empty but is
/// never dropped.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct EventSlot(usize);

#[derive(Clone, Debug, Default)]
pub(crate) struct EventLists {
    slots: FastHashMap<String, EventSlot>,
    lists: Vec<Vec<Listener>>,
}

impl EventLists {
    /// `event`'s slot; `None` while nothing has registered for it.
    pub(crate) fn slot(&self, event: &str) -> Option<EventSlot> {
        self.slots.get(event).copied()
    }

    /// The listeners at `slot`.
    pub(crate) fn at(&self, slot: EventSlot) -> &[Listener] {
        self.lists.get(slot.0).map_or(&[], Vec::as_slice)
    }

    /// `event`'s listeners.
    pub(crate) fn of(&self, event: &str) -> &[Listener] {
        self.slot(event).map_or(&[], |slot| self.at(slot))
    }

    /// Append `listener` to `event`'s list unless its frame is there; whether it was appended.
    pub(crate) fn append(&mut self, event: &str, listener: Listener) -> bool {
        let slot = self.slot(event).unwrap_or_else(|| {
            let slot = EventSlot(self.lists.len());
            self.lists.push(Vec::new());
            self.slots.insert(event.to_string(), slot);
            slot
        });
        let list = &mut self.lists[slot.0];
        if list.iter().any(|&(h, _)| h == listener.0) {
            return false;
        }
        list.push(listener);
        true
    }

    /// Take `h` out of `event`'s list.
    pub(crate) fn remove(&mut self, event: &str, h: FrameHandle) {
        if let Some(slot) = self.slot(event) {
            self.lists[slot.0].retain(|&(x, _)| x != h);
        }
    }

    /// The listener that follows `h` in the list at `slot` and its place; `None` past the tail and
    /// for a frame the list no longer holds. `hint` is where `h` was last seen.
    pub(crate) fn after(
        &self,
        slot: EventSlot,
        h: FrameHandle,
        hint: usize,
    ) -> (Option<Listener>, usize) {
        let list = self.at(slot);
        let pos = if list.get(hint).is_some_and(|&(x, _)| x == h) {
            Some(hint)
        } else {
            list.iter().position(|&(x, _)| x == h)
        };
        match pos {
            Some(p) => (list.get(p + 1).copied(), p + 1),
            None => (None, 0),
        }
    }
}
