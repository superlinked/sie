//! The `sie-gateway` command refuses to listen beyond loopback while nobody
//! chose an auth mode.

use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

const REFUSAL: &str = "SIE_AUTH_MODE is unset and the gateway would listen on 0.0.0.0";
const EXIT_TIMEOUT: Duration = Duration::from_secs(30);

fn refusal_of_an_exposed_start(auth_mode: Option<&str>) -> (Option<i32>, String) {
    let mut command = Command::new(env!("CARGO_BIN_EXE_sie-gateway"));
    command
        .args(["serve", "--host", "0.0.0.0", "--port", "0"])
        .env_remove("SIE_AUTH_MODE")
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    if let Some(mode) = auth_mode {
        command.env("SIE_AUTH_MODE", mode);
    }
    let mut gateway = command.spawn().expect("sie-gateway starts");
    let deadline = Instant::now() + EXIT_TIMEOUT;
    while gateway.try_wait().expect("sie-gateway status").is_none() {
        if Instant::now() > deadline {
            gateway.kill().expect("stop sie-gateway");
            break;
        }
        std::thread::sleep(Duration::from_millis(20));
    }
    let output = gateway.wait_with_output().expect("sie-gateway output");
    let log = [output.stdout, output.stderr].concat();
    (
        output.status.code(),
        String::from_utf8_lossy(&log).into_owned(),
    )
}

#[test]
fn an_exposed_gateway_does_not_start_without_an_auth_mode() {
    for auth_mode in [None, Some("")] {
        let (code, log) = refusal_of_an_exposed_start(auth_mode);
        assert_eq!(code, Some(1), "SIE_AUTH_MODE {auth_mode:?}: {log}");
        assert!(log.contains(REFUSAL), "SIE_AUTH_MODE {auth_mode:?}: {log}");
    }
}
