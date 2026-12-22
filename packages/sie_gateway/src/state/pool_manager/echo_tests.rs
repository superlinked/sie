//! A pool request names its machine profiles, and the refusal of an unknown
//! one repeats it. A name over 64 characters is cut to its first 64, counted
//! in characters, so a multibyte name is cut whole.

use super::*;

fn refusal(profile: &str) -> String {
    InvalidMachineProfileError {
        invalid_profiles: vec![profile.to_string(), "other".to_string()],
        valid_profiles: vec!["l4".to_string()],
    }
    .to_string()
}

#[test]
fn a_short_profile_is_repeated_whole() {
    assert_eq!(
        refusal("short_profile"),
        r#"Unknown machine profiles: ["short_profile", "other"]. Valid profiles: ["l4"]"#
    );
}

#[test]
fn a_long_profile_is_cut_at_64_characters() {
    for unit in ["k", "é"] {
        let (long, cut) = (unit.repeat(10_000), unit.repeat(64));
        assert_eq!(
            refusal(&long),
            format!(r#"Unknown machine profiles: ["{cut}", "other"]. Valid profiles: ["l4"]"#),
            "{unit}"
        );
    }
}

/// A pool request also names its backing queue pool. The name passed the
/// pool-name allowlist (at most 128 characters), and is cut for consistency
/// with the other pool names a refusal repeats.
#[test]
fn a_long_queue_pool_is_cut_at_64_characters() {
    let refusal = |queue_pool: &str| {
        UnknownQueuePoolError {
            queue_pool: queue_pool.to_string(),
        }
        .to_string()
    };
    let suffix = "': non-default queue pools must be declared under queueRouting.staticQueuePools";
    assert_eq!(
        refusal("short_pool"),
        format!("Unknown backing queue_pool 'short_pool{suffix}")
    );
    let (long, cut) = ("q".repeat(128), "q".repeat(64));
    assert_eq!(
        refusal(&long),
        format!("Unknown backing queue_pool '{cut}{suffix}")
    );
}
