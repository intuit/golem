mod agents;
mod scenes;
mod stage;

#[tokio::main(flavor = "multi_thread", worker_threads = 2)]
async fn main() -> anyhow::Result<()> {
    scenes::principal_only().await?;
    scenes::headless().await?;
    scenes::hand_down().await?;
    scenes::governance().await?;
    println!("\nFour agents, one loop: every scene behaved as described.");
    Ok(())
}

#[cfg(test)]
mod tests {
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn principal_only() {
        super::scenes::principal_only().await.unwrap()
    }
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn headless() {
        super::scenes::headless().await.unwrap()
    }
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn hand_down() {
        super::scenes::hand_down().await.unwrap()
    }
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn governance() {
        super::scenes::governance().await.unwrap()
    }
}
