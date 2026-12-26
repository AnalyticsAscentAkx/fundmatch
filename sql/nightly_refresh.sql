-- Scheduled query "fundmatch-refresh": daily 03:00 UTC (04:00 Amsterdam), after download (02:00) and rule extraction (03:00).
-- Template: fill in the project and bucket before pasting it into BigQuery (command in the README).
LOAD DATA OVERWRITE `${PROJECT}.fundmatch.calls`
FROM FILES (format = 'JSON', uris = ['gs://${BUCKET}/latest/nih_calls.ndjson']);

LOAD DATA OVERWRITE `${PROJECT}.fundmatch.rules`
FROM FILES (format = 'JSON', uris = ['gs://${BUCKET}/latest/rules.ndjson']);

-- Drop failed embeddings so they are retried.
DELETE FROM `${PROJECT}.fundmatch.call_vectors2` WHERE status != '';

-- Embed only calls that have no vector yet (incremental).
INSERT INTO `${PROJECT}.fundmatch.call_vectors2` (id, number, title, embedding, status)
SELECT id, number, title, ml_generate_embedding_result, ml_generate_embedding_status
FROM ML.GENERATE_EMBEDDING(
  MODEL `${PROJECT}.fundmatch.embedder2`,
  (SELECT id, number, title, CONCAT(title, '\n', IFNULL(synopsis, '')) AS content
   FROM `${PROJECT}.fundmatch.calls`
   WHERE id NOT IN (SELECT id FROM `${PROJECT}.fundmatch.call_vectors2`)),
  STRUCT(TRUE AS flatten_json_output, 'RETRIEVAL_DOCUMENT' AS task_type));
