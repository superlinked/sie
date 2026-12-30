//! A real `nats-server` for tests that need one.

use std::path::Path;
use std::process::Stdio;
use std::time::Duration;

use tokio::process::{Child, Command};
use tokio::time::{sleep, timeout};

pub fn on_path(program: &str) -> bool {
    std::env::var_os("PATH")
        .is_some_and(|paths| std::env::split_paths(&paths).any(|dir| dir.join(program).is_file()))
}

pub async fn start_nats(dir: &Path) -> (Child, String) {
    let server = Command::new("nats-server")
        .args(["-a", "127.0.0.1", "-p", "-1", "-js", "-sd"])
        .arg(dir)
        .arg("--ports_file_dir")
        .arg(dir)
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .kill_on_drop(true)
        .spawn()
        .expect("spawn nats-server");
    let url = timeout(Duration::from_secs(30), async {
        loop {
            if let Some(url) = nats_url(dir) {
                return url;
            }
            sleep(Duration::from_millis(50)).await;
        }
    })
    .await
    .expect("nats-server listens");
    (server, url)
}

/// From the `*.ports` file that nats-server writes once it listens.
fn nats_url(dir: &Path) -> Option<String> {
    let file = std::fs::read_dir(dir)
        .ok()?
        .filter_map(Result::ok)
        .map(|entry| entry.path())
        .find(|path| path.extension().is_some_and(|ext| ext == "ports"))?;
    let ports: serde_json::Value = serde_json::from_slice(&std::fs::read(file).ok()?).ok()?;
    Some(ports["nats"][0].as_str()?.to_owned())
}
