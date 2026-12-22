#[derive(Debug, Clone)]
pub struct RerankRequest {
    pub generation_id: u64,
    pub left_context: String,
    pub reading: String,
    pub candidates: Vec<String>,
}

pub trait AsyncReranker: Send + Sync {
    fn submit(&self, req: RerankRequest);
}

#[derive(Debug, Default)]
pub struct NoopReranker;

impl AsyncReranker for NoopReranker {
    fn submit(&self, _req: RerankRequest) {}
}

/// Optional synchronous N-best reranker hook for external local language models.
pub trait CandidateReranker: Send + Sync {
    fn score_adjustment(&self, _left_context: &str, _reading: &str, _surface: &str) -> i32 {
        0
    }
}

#[derive(Debug, Default)]
pub struct NoopCandidateReranker;

impl CandidateReranker for NoopCandidateReranker {}
