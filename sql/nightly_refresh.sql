-- Scheduled query "fundmatch-refresh": daily 03:00 UTC (04:00 Amsterdam), after download (02:00) and rule extraction (03:00).
LOAD DATA OVERWRITE `arctic-marking-486216-f3.fundmatch.calls`
FROM FILES (format = 'JSON', uris = ['gs://my-first-project-486216-fundmatch-raw/latest/nih_calls.ndjson']);

LOAD DATA OVERWRITE `arctic-marking-486216-f3.fundmatch.rules`
FROM FILES (format = 'JSON', uris = ['gs://my-first-project-486216-fundmatch-raw/latest/rules.ndjson']);

-- Drop failed embeddings so they are retried.
DELETE FROM `arctic-marking-486216-f3.fundmatch.call_vectors2` WHERE status != '';

-- Embed only calls that have no vector yet (incremental).
INSERT INTO `arctic-marking-486216-f3.fundmatch.call_vectors2` (id, number, title, embedding, status)
SELECT id, number, title, ml_generate_embedding_result, ml_generate_embedding_status
FROM ML.GENERATE_EMBEDDING(
  MODEL `arctic-marking-486216-f3.fundmatch.embedder2`,
  (SELECT id, number, title, CONCAT(title, '\n', IFNULL(synopsis, '')) AS content
   FROM `arctic-marking-486216-f3.fundmatch.calls`
   WHERE id NOT IN (SELECT id FROM `arctic-marking-486216-f3.fundmatch.call_vectors2`)),
  STRUCT(TRUE AS flatten_json_output, 'RETRIEVAL_DOCUMENT' AS task_type));
