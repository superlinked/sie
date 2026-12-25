//! Starts the sidecar binary for tests that need its probe server.

use std::io::{BufRead, BufReader};
use std::time::Duration;

use tokio::process::{Child, Command};

/// Start the sidecar `command` and wait until its probe server listens. The
/// sidecar picks the port itself and logs it: a port picked here could be taken
/// before the sidecar binds it.
pub async fn spawn_sidecar(mut command: Command) -> (Child, u16) {
    let (logs, writer) = std::io::pipe().expect("log pipe");
    let child = command
        .env("SIE_WORKER_PROBE_PORT", "0")
        .stdout(writer)
        .spawn()
        .expect("spawn sie-server-sidecar");
    // Otherwise the pipe stays open after the sidecar has stopped.
    drop(command);
    let (found, port) = tokio::sync::oneshot::channel();
    // Reads until the sidecar stops, so that it never waits for a full pipe.
    std::thread::spawn(move || {
        let mut found = Some(found);
        for line in BufReader::new(logs).lines().map_while(Result::ok) {
            if let Some(port) = probe_port(&line) {
                if let Some(found) = found.take() {
                    let _ = found.send(port);
                }
            }
            println!("{line}");
        }
    });
    let port = tokio::time::timeout(Duration::from_secs(30), port)
        .await
        .expect("the probe server listens in time")
        .expect("the sidecar stopped before its probe server listened");
    (child, port)
}

fn probe_port(line: &str) -> Option<u16> {
    let log: serde_json::Value = serde_json::from_str(line).ok()?;
    let fields = &log["fields"];
    if fields["message"] != "probe server listening" {
        return None;
    }
    let addr: std::net::SocketAddr = fields["addr"].as_str()?.parse().ok()?;
    Some(addr.port())
}
