#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn one_program() {
    super::scenes::one_program().await.unwrap()
}
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn untrusted_then_write() {
    super::scenes::untrusted_then_write().await.unwrap()
}
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn max_calls() {
    super::scenes::max_calls().await.unwrap()
}
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn no_ambient() {
    super::scenes::no_ambient().await.unwrap()
}
