//! The `sie-gateway` binary. The command line and the start-up code live in
//! the library, in `src/run.rs`.

#[tokio::main]
async fn main() {
    sie_gateway::run().await;
}
