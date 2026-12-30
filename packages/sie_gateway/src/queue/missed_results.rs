//! Asks the workers' sidecars for results that were lost with a NATS connection.
//!
//! Results are Core NATS messages. What is sent here between the loss of a
//! server and the reconnect is gone, and the workers have already acknowledged
//! the work, so nothing runs it again. The sidecars keep their recent results,
//! and this gateway names the items it still waits for on
//! `results_wanted.{router_id}`.

use std::time::Duration;

use serde::Serialize;

/// When to ask, counted from the reconnect. The later questions reach sidecars
/// that lost their own connection, or that published a result only just before.
pub(super) const ASK_AFTER: [Duration; 5] = [
    Duration::ZERO,
    Duration::from_secs(1),
    Duration::from_secs(3),
    Duration::from_secs(7),
    Duration::from_secs(15),
];

/// Keeps a message far below the server's payload limit, also when every item
/// belongs to another request.
const MAX_ITEMS_PER_MESSAGE: usize = 2048;

/// The payload of `results_wanted.{router_id}`.
#[derive(Serialize)]
struct ResultsWanted<'a> {
    /// The number of items in all messages of this question. Each sidecar sends
    /// its share of what this gateway can read.
    total: usize,
    requests: Vec<RequestItems<'a>>,
}

#[derive(Serialize)]
struct RequestItems<'a> {
    request_id: &'a str,
    items: &'a [u32],
}

/// The messages that ask for `missing`, pairs of a request id and its items.
pub(super) fn questions(
    missing: &[(&str, Vec<u32>)],
) -> Result<Vec<Vec<u8>>, rmp_serde::encode::Error> {
    let mut messages = Vec::new();
    let mut message = ResultsWanted {
        total: missing.iter().map(|(_, items)| items.len()).sum(),
        requests: Vec::new(),
    };
    let mut room = MAX_ITEMS_PER_MESSAGE;
    for (request_id, items) in missing {
        let mut items = items.as_slice();
        while !items.is_empty() {
            let (now, later) = items.split_at(items.len().min(room));
            message.requests.push(RequestItems {
                request_id,
                items: now,
            });
            items = later;
            room -= now.len();
            if room == 0 {
                messages.push(rmp_serde::to_vec_named(&message)?);
                message.requests.clear();
                room = MAX_ITEMS_PER_MESSAGE;
            }
        }
    }
    if !message.requests.is_empty() {
        messages.push(rmp_serde::to_vec_named(&message)?);
    }
    Ok(messages)
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use super::*;

    fn named(message: &[u8]) -> Vec<(String, u32)> {
        let message: serde_json::Value = rmp_serde::from_slice(message).unwrap();
        let mut named = Vec::new();
        for request in message["requests"].as_array().unwrap() {
            for item in request["items"].as_array().unwrap() {
                let request_id = request["request_id"].as_str().unwrap().to_string();
                named.push((request_id, item.as_u64().unwrap() as u32));
            }
        }
        named
    }

    #[test]
    fn a_long_list_is_split_and_complete() {
        let request_ids: Vec<_> = (0..3000).map(|request| format!("{request:036}")).collect();
        let missing: Vec<_> = request_ids
            .iter()
            .map(|request_id| (request_id.as_str(), vec![7]))
            .chain([("batch", (0..5000).collect())])
            .collect();
        let messages = questions(&missing).unwrap();
        assert!(messages.len() > 1);
        let mut all = BTreeSet::new();
        for message in &messages {
            assert!(message.len() < 256 * 1024);
            let total = &rmp_serde::from_slice::<serde_json::Value>(message).unwrap()["total"];
            assert_eq!(*total, 8000);
            let named = named(message);
            assert!(named.len() <= MAX_ITEMS_PER_MESSAGE);
            for item in named {
                assert!(all.insert(item), "an item is named once");
            }
        }
        assert_eq!(all.len(), 8000);
    }

    #[test]
    fn nothing_missing_asks_nothing() {
        assert!(questions(&[]).unwrap().is_empty());
    }
}
