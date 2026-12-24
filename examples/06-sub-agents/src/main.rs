mod parent;
mod scenes;
mod stage;

#[tokio::main(flavor = "multi_thread", worker_threads = 2)]
async fn main() -> anyhow::Result<()> {
    scenes::reserved().await?;
    scenes::narrows().await?;
    scenes::report_only().await?;
    scenes::ask_and_steer().await?;
    scenes::cancel_cascades().await?;
    scenes::self_and_subtree().await?;
    println!("\nSub agents behaved as described.");
    Ok(())
}

#[cfg(test)]
mod tests {
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn reserved() {
        super::scenes::reserved().await.unwrap()
    }
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn narrows() {
        super::scenes::narrows().await.unwrap()
    }
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn report_only() {
        super::scenes::report_only().await.unwrap()
    }
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn ask_and_steer() {
        super::scenes::ask_and_steer().await.unwrap()
    }
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn cancel_cascades() {
        super::scenes::cancel_cascades().await.unwrap()
    }
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn self_and_subtree() {
        super::scenes::self_and_subtree().await.unwrap()
    }
}
