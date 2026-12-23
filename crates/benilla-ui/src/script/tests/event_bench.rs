//! What delivering one event to one listener costs around the handler, in the shapes a raid fires.
//!
//! Run: `cargo test --release -p benilla-ui --lib -- --ignored --nocapture event_bench`.

use std::time::Instant;

use super::common::script;
use crate::script::ScriptValue;

/// Deliveries per timed loop.
const N: usize = 400_000;

/// Timed repeats per row; each row reports the fastest.
const ROUNDS: usize = 7;

#[test]
#[ignore = "bench — run explicitly with --release --nocapture"]
fn event_bench() {
    for listeners in [1usize, 5, 40] {
        let mut s = script();
        s.run(&format!(
            r#"
            for i = 1, {listeners} do
                local f = CreateFrame("Frame")
                f:SetScript("OnEvent", function() end)
                f:RegisterEvent("UNIT_HEALTH")
                f:RegisterEvent("CHAT_MSG_SYSTEM")
            end
            "#
        ))
        .expect("fixtures");
        let fires = N / listeners;
        let mut one = f64::INFINITY;
        let mut many = f64::INFINITY;
        for _ in 0..ROUNDS {
            let t = Instant::now();
            for _ in 0..fires {
                s.fire_event_str("UNIT_HEALTH", "raid17");
            }
            one = one.min(t.elapsed().as_secs_f64() * 1e9 / N as f64);
            let t = Instant::now();
            for _ in 0..fires {
                s.fire_event(
                    "CHAT_MSG_SYSTEM",
                    vec![
                        ScriptValue::Int(1),
                        ScriptValue::Int(2),
                        ScriptValue::Int(3),
                    ],
                );
            }
            many = many.min(t.elapsed().as_secs_f64() * 1e9 / N as f64);
        }
        println!(
            "[event] {listeners:>3} listeners  one string {one:7.1} ns  three numbers {many:7.1} ns"
        );
    }
    let mut s = script();
    let mut none = f64::INFINITY;
    for _ in 0..ROUNDS {
        let t = Instant::now();
        for _ in 0..N {
            s.fire_event_str("UNIT_HEALTH", "raid17");
        }
        none = none.min(t.elapsed().as_secs_f64() * 1e9 / N as f64);
    }
    println!("[event] no listener  {none:7.1} ns");
}
