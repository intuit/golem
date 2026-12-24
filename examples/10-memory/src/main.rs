mod scenes;
mod stage;

#[tokio::main(flavor = "multi_thread", worker_threads = 2)]
async fn main() -> anyhow::Result<()> {
    scenes::harvest().await?;
    scenes::recall_once().await?;
    scenes::per_user().await?;
    println!("\nMemory behaved as described.");
    Ok(())
}

#[cfg(test)]
mod tests {
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn harvest() {
        super::scenes::harvest().await.unwrap()
    }
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn recall_once() {
        super::scenes::recall_once().await.unwrap()
    }
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn per_user() {
        super::scenes::per_user().await.unwrap()
    }
}
