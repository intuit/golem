mod scenes;
mod stage;

#[tokio::main(flavor = "multi_thread", worker_threads = 2)]
async fn main() -> anyhow::Result<()> {
    scenes::queued().await?;
    scenes::interrupt().await?;
    scenes::interrupt_withdraws_gate().await?;
    scenes::cancel_drains().await?;
    scenes::resume_owes_withdrawal().await?;
    println!("\nSteering, interrupting, and cancelling behaved as described.");
    Ok(())
}

#[cfg(test)]
mod tests {
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn queued() {
        super::scenes::queued().await.unwrap()
    }
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn interrupt() {
        super::scenes::interrupt().await.unwrap()
    }
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn interrupt_withdraws_gate() {
        super::scenes::interrupt_withdraws_gate().await.unwrap()
    }
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn cancel_drains() {
        super::scenes::cancel_drains().await.unwrap()
    }
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn resume_owes_withdrawal() {
        super::scenes::resume_owes_withdrawal().await.unwrap()
    }
}
