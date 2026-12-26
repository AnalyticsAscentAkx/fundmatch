"""Finding funding calls. Use make_search(); do not create a search class directly."""
import re
from collections.abc import Mapping, Sequence
from typing import Any, Protocol

from google.cloud import bigquery

from fundmatch.config import settings
from fundmatch.fakes import FakeSearch
from fundmatch.models import FundingCall


class CallSearch(Protocol):
    """The interface every search must offer."""

    def search(self, text: str, k: int, keywords: Sequence[str] = ()) -> list[FundingCall]:
        """Return the k best calls for the text. Calls containing one of the keywords come first."""
        ...


def _hybrid_sql(dataset: str) -> str:
    return f"""
WITH vec AS (
  SELECT base.id, distance
  FROM VECTOR_SEARCH(
    (SELECT * FROM `{dataset}.call_vectors2` WHERE status = ''), 'embedding',
    (SELECT ml_generate_embedding_result AS embedding
     FROM ML.GENERATE_EMBEDDING(MODEL `{dataset}.embedder2`, (SELECT @query AS content),
          STRUCT(TRUE AS flatten_json_output, 'RETRIEVAL_QUERY' AS task_type))),
    top_k => 50, distance_type => 'COSINE'))
SELECT c.id, c.number, c.title, c.close_date, c.synopsis, c.eligibility, c.applicant_types,
       r.foreign_orgs_allowed, r.quote, r.quotes_verified,
       ROUND(v.distance, 3) AS distance,
       REGEXP_CONTAINS(LOWER(CONCAT(c.title, ' ', IFNULL(c.synopsis, ''))), @keywords) AS keyword_hit
FROM vec v JOIN `{dataset}.calls` c USING (id)
LEFT JOIN `{dataset}.rules` r ON CAST(r.id AS STRING) = CAST(c.id AS STRING)
ORDER BY keyword_hit DESC, distance
LIMIT @top_k
"""


def _keyword_pattern(keywords: Sequence[str]) -> str:
    return "|".join(re.escape(k.lower()) for k in keywords) or "a^"  # "a^" never matches


def _to_call(row: Mapping[str, Any]) -> FundingCall:
    return FundingCall(number=row["number"], title=row["title"], synopsis=row["synopsis"],
                       foreign_orgs_allowed=row["foreign_orgs_allowed"], quote=row["quote"] or "",
                       quote_verified=bool(row["quotes_verified"]), id=row["id"],
                       close_date=row["close_date"], distance=row["distance"])


class BigQuerySearch:
    """Adapter: makes BigQuery's hybrid search (embeddings + keywords) look like a CallSearch."""

    def __init__(self, project: str, dataset: str) -> None:
        self._project = project
        self._sql = _hybrid_sql(dataset)

    def search(self, text: str, k: int, keywords: Sequence[str] = ()) -> list[FundingCall]:
        config = bigquery.QueryJobConfig(query_parameters=[
            bigquery.ScalarQueryParameter("query", "STRING", text),
            bigquery.ScalarQueryParameter("keywords", "STRING", _keyword_pattern(keywords)),
            bigquery.ScalarQueryParameter("top_k", "INT64", k)])
        job = bigquery.Client(project=self._project).query(self._sql, job_config=config)
        return [_to_call(row) for row in job.result()]


def _bigquery() -> CallSearch:
    return BigQuerySearch(settings.project, settings.dataset)


SEARCHES = {"bigquery": _bigquery, "fake": FakeSearch}


def make_search() -> CallSearch:
    """Factory: the SEARCH setting picks the search."""
    name = settings.search_backend
    if name not in SEARCHES:
        raise ValueError(f"unknown SEARCH {name!r}, choose one of: {', '.join(SEARCHES)}")
    return SEARCHES[name]()
