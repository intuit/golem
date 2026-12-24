mod scenes;
mod stage;

#[tokio::main(flavor = "multi_thread", worker_threads = 2)]
async fn main() -> anyhow::Result<()> {
    scenes::one_program().await?;
    scenes::untrusted_then_write().await?;
    scenes::max_calls().await?;
    scenes::no_ambient().await?;
    println!("\nrun_code behaved as described.");
    Ok(())
}

#[cfg(test)]
mod tests;
