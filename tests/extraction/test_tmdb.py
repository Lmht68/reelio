"""TMDB candidate resolution contract tests."""

import asyncio
import json
import logging
from collections.abc import Callable
from typing import cast

import httpx
import pytest

from reelio.cache import AsyncCache, DisabledCache, RedisCache
from reelio.extraction.exceptions import (
    EnrichmentError,
    PipelineTimeoutError,
    RetryableEnrichmentError,
)
from reelio.extraction.services.enrichment.config import TMDBConfig
from reelio.extraction.services.enrichment.tmdb import (
    TMDBScreenWorkResolver,
    create_tmdb_screen_work_resolver,
)
from reelio.extraction.types import (
    MovieMention,
    ResultStatus,
    ScreenWorkMentions,
    ScreenWorkResults,
    TVSeriesMention,
)
from tests.cache.fakes import FakeRedis, ManualClock


def _settings(**values: object) -> TMDBConfig:
    settings_type = cast(Callable[..., TMDBConfig], TMDBConfig)
    return settings_type(_env_file=None, api_key="test-tmdb-key", **values)


def _client(handler: httpx.AsyncBaseTransport) -> httpx.AsyncClient:
    return httpx.AsyncClient(
        base_url="https://api.themoviedb.org/3/",
        transport=handler,
    )


def _resolver(
    client: httpx.AsyncClient,
    *,
    cache: AsyncCache | None = None,
    image_base_url: str = "https://image.tmdb.org/t/p/w500",
) -> TMDBScreenWorkResolver:
    return TMDBScreenWorkResolver(
        client,
        image_base_url,
        DisabledCache() if cache is None else cache,
    )


def _shared_cache(redis: FakeRedis) -> RedisCache:
    return RedisCache(redis, "reelio:test", b"tmdb-cache-test-key")


def _mentions(
    movies: list[MovieMention] | None = None,
    tv_series: list[TVSeriesMention] | None = None,
) -> ScreenWorkMentions:
    return ScreenWorkMentions(
        movies=[] if movies is None else movies,
        tv_series=[] if tv_series is None else tv_series,
    )


async def test_resolver_selects_first_title_and_year_match_and_enriches() -> None:
    """Return TMDB Movie identity while retaining the original Movie Mention."""
    requested_paths: list[str] = []

    async def handle(request: httpx.Request) -> httpx.Response:
        requested_paths.append(request.url.path)
        if request.url.path == "/3/search/movie":
            assert request.url.params["query"] == "Amélie"
            assert request.url.params["year"] == "2001"
            assert request.url.params["page"] == "1"
            return httpx.Response(
                200,
                json={
                    "results": [
                        {
                            "id": 1,
                            "title": "A Different Film",
                            "original_title": "A Different Film",
                            "release_date": "2001-01-01",
                        },
                        {
                            "id": 2,
                            "title": "Le Fabuleux Destin d'Amélie Poulain",
                            "original_title": "  Ame\u0301lie  ",
                            "release_date": "2001-04-25",
                        },
                    ],
                },
            )
        if request.url.path == "/3/movie/1":
            assert request.url.params["append_to_response"] == "credits,alternative_titles"
            return httpx.Response(
                200,
                json={
                    "id": 1,
                    "title": "A Different Film",
                    "release_date": "2001-01-01",
                    "alternative_titles": {"titles": []},
                },
            )

        assert request.url.path == "/3/movie/2"
        assert request.url.params["append_to_response"] == "credits"
        return httpx.Response(
            200,
            json={
                "id": 2,
                "title": "Le Fabuleux Destin d'Amélie Poulain",
                "release_date": "2000-04-25",
                "overview": "A Parisian woman quietly improves the lives around her.",
                "poster_path": "/amelie.jpg",
                "imdb_id": "tt0211915",
                "vote_average": 7.9,
                "credits": {
                    "cast": [
                        {"name": "Audrey Tautou"},
                        {"name": "Mathieu Kassovitz"},
                        {"name": "Rufus"},
                        {"name": "Lorella Cravotta"},
                        {"name": "Serge Merlin"},
                        {"name": "Jamel Debbouze"},
                    ],
                    "crew": [
                        {"name": "Jean-Pierre Jeunet", "job": "Director"},
                        {"name": "Jean-Pierre Jeunet", "job": "Director"},
                        {
                            "name": "Bruno Delbonnel",
                            "job": "Director of Photography",
                        },
                    ],
                },
            },
        )

    transport = httpx.MockTransport(handle)
    client = _client(transport)
    resolver = _resolver(client, image_base_url="https://image.tmdb.org/t/p/w500/")
    movie_mention = MovieMention(title="Amélie", year=2001)

    results = await resolver.resolve(_mentions(movies=[movie_mention]))

    assert requested_paths == ["/3/search/movie", "/3/movie/1", "/3/movie/2"]
    assert len(results.movies) == 1
    assert results.tv_series == []
    result = results.movies[0]
    assert result.status is ResultStatus.RESOLVED
    assert result.movie_mention is movie_mention
    assert result.movie_mention.title == "Amélie"
    assert result.movie_mention.year == 2001
    assert result.movie is not None
    assert result.movie.title == "Le Fabuleux Destin d'Amélie Poulain"
    assert result.movie.year == 2000
    assert result.movie.cast == [
        "Audrey Tautou",
        "Mathieu Kassovitz",
        "Rufus",
        "Lorella Cravotta",
        "Serge Merlin",
    ]
    assert result.movie.directors == ["Jean-Pierre Jeunet"]
    assert result.movie.description == "A Parisian woman quietly improves the lives around her."
    assert result.movie.poster_url == "https://image.tmdb.org/t/p/w500/amelie.jpg"
    assert result.movie.tmdb_id == 2
    assert result.movie.tmdb_url == "https://www.themoviedb.org/movie/2"
    assert result.movie.imdb_id == "tt0211915"
    assert result.movie.imdb_url == "https://www.imdb.com/title/tt0211915/"
    assert result.movie.tmdb_score == 7.9
    await resolver.aclose()
    assert client.is_closed is True


@pytest.mark.parametrize(
    ("provider_year", "expected_search_years"),
    [
        (2000 - 1, ["2000", "2001", "1999"]),
        (2000 + 1, ["2000", "2001"]),
    ],
)
async def test_resolver_searches_adjacent_years_after_exact_year_has_no_match(
    provider_year: int,
    expected_search_years: list[str],
) -> None:
    """Resolve a Movie whose provider release year differs by one."""
    requested_search_years: list[str] = []

    async def handle(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/3/search/movie":
            search_year = request.url.params["year"]
            requested_search_years.append(search_year)
            if int(search_year) != provider_year:
                return httpx.Response(200, json={"results": []})
            return httpx.Response(
                200,
                json={
                    "results": [
                        {
                            "id": 1,
                            "title": "Target",
                            "release_date": f"{provider_year}-01-01",
                        }
                    ]
                },
            )

        assert request.url.path == "/3/movie/1"
        assert request.url.params["append_to_response"] == "credits"
        return httpx.Response(
            200,
            json={
                "id": 1,
                "title": "Target",
                "release_date": f"{provider_year}-01-01",
            },
        )

    client = _client(httpx.MockTransport(handle))
    resolver = _resolver(client, image_base_url="https://image.tmdb.org/t/p/w500")
    movie_mention = MovieMention(title="Target", year=2000)

    results = await resolver.resolve(_mentions(movies=[movie_mention]))

    assert requested_search_years == expected_search_years
    result = results.movies[0]
    assert result.status is ResultStatus.RESOLVED
    assert result.movie_mention is movie_mention
    assert result.movie is not None
    assert result.movie.year == provider_year
    await resolver.aclose()


async def test_resolver_rejects_movie_details_release_year_more_than_one_year_away() -> None:
    """Leave a Movie unresolved when its provider release year differs by two."""
    requested_search_years: list[str] = []
    requested_detail_paths: list[str] = []

    async def handle(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/3/search/movie":
            search_year = request.url.params["year"]
            requested_search_years.append(search_year)
            if search_year != "1999":
                return httpx.Response(200, json={"results": []})
            return httpx.Response(
                200,
                json={
                    "results": [
                        {
                            "id": 1,
                            "title": "Target",
                            "release_date": "1999-01-01",
                        }
                    ]
                },
            )

        requested_detail_paths.append(request.url.path)
        assert request.url.path == "/3/movie/1"
        return httpx.Response(
            200,
            json={
                "id": 1,
                "title": "Target",
                "release_date": "1998-01-01",
            },
        )

    client = _client(httpx.MockTransport(handle))
    resolver = _resolver(client, image_base_url="https://image.tmdb.org/t/p/w500")
    movie_mention = MovieMention(title="Target", year=2000)

    results = await resolver.resolve(_mentions(movies=[movie_mention]))

    assert requested_search_years == ["2000", "2001", "1999"]
    assert requested_detail_paths == ["/3/movie/1"]
    result = results.movies[0]
    assert result.status is ResultStatus.UNRESOLVED
    assert result.movie_mention is movie_mention
    assert result.movie is None
    await resolver.aclose()


async def test_resolver_matches_provider_alternative_title() -> None:
    """Resolve a Movie Mention through a provider alternative title."""

    async def handle(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/3/search/movie":
            return httpx.Response(
                200,
                json={
                    "results": [
                        {
                            "id": 1,
                            "title": "Le Fabuleux Destin d'Amélie Poulain",
                            "original_title": "Le Fabuleux Destin d'Amélie Poulain",
                            "release_date": "2001-04-25",
                        }
                    ]
                },
            )

        assert request.url.path == "/3/movie/1"
        assert request.url.params["append_to_response"] == "credits,alternative_titles"
        return httpx.Response(
            200,
            json={
                "id": 1,
                "title": "Le Fabuleux Destin d'Amélie Poulain",
                "release_date": "2001-04-25",
                "alternative_titles": {"titles": [{"title": "Amélie"}]},
            },
        )

    client = _client(httpx.MockTransport(handle))
    resolver = _resolver(client, image_base_url="https://image.tmdb.org/t/p/w500")

    results = await resolver.resolve(_mentions(movies=[MovieMention(title="Amélie", year=2001)]))

    assert results.movies[0].status is ResultStatus.RESOLVED
    assert results.movies[0].movie is not None
    assert results.movies[0].movie.tmdb_id == 1
    await resolver.aclose()


async def test_resolver_searches_only_first_page_per_year_before_returning_unresolved() -> None:
    """Inspect only page one for each tolerated Movie release year."""
    requested_searches: list[tuple[str, str]] = []

    async def handle(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/3/search/movie"
        if "year" not in request.url.params:
            return httpx.Response(200, json={"results": []})

        search_year = request.url.params["year"]
        page = request.url.params["page"]
        requested_searches.append((search_year, page))
        assert page == "1"
        return httpx.Response(
            200,
            json={
                "results": [{"id": 1, "release_date": "1998-01-01"}],
                "total_pages": 2,
            },
        )

    client = _client(httpx.MockTransport(handle))
    resolver = _resolver(client, image_base_url="https://image.tmdb.org/t/p/w500")
    movie_mention = MovieMention(title="Missing Film", year=2000)

    results = await resolver.resolve(_mentions(movies=[movie_mention]))

    assert requested_searches == [("2000", "1"), ("2001", "1"), ("1999", "1")]
    assert results.movies[0].status is ResultStatus.UNRESOLVED
    assert results.movies[0].movie_mention is movie_mention
    assert results.movies[0].movie is None
    await resolver.aclose()


async def test_resolver_resolves_tv_primary_original_and_alternative_titles() -> None:
    """Resolve TV Series through primary, original, and alternative provider titles."""
    detail_requests: dict[str, str] = {}

    async def handle(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/3/search/tv":
            assert request.url.params["include_adult"] == "true"
            assert request.url.params["language"] == "en-US"
            query = request.url.params["query"]
            assert (
                request.url.params["first_air_date_year"]
                == {
                    "Primary": "2001",
                    "Original": "2002",
                    "Alternative": "2003",
                }[query]
            )
            assert request.url.params["page"] == "1"
            return httpx.Response(
                200,
                json={
                    "results": {
                        "Primary": [
                            {
                                "id": 1,
                                "name": "Primary",
                                "original_name": "Provider Primary",
                                "first_air_date": "2001-01-01",
                            }
                        ],
                        "Original": [
                            {
                                "id": 2,
                                "name": "Translated",
                                "original_name": "Original",
                                "first_air_date": "2002-01-01",
                            }
                        ],
                        "Alternative": [
                            {
                                "id": 3,
                                "name": "Provider Name",
                                "original_name": "Provider Original",
                                "first_air_date": "2003-01-01",
                            }
                        ],
                    }[query]
                },
            )

        detail_requests[request.url.path] = request.url.params["append_to_response"]
        identifier = int(request.url.path.rsplit("/", maxsplit=1)[-1])
        return httpx.Response(
            200,
            json={
                "id": identifier,
                "name": "Provider Name",
                "aggregate_credits": {"cast": []},
                "external_ids": {},
                "alternative_titles": (
                    {"titles": [{"title": "Alternative"}]} if identifier == 3 else {"results": []}
                ),
            },
        )

    client = _client(httpx.MockTransport(handle))
    resolver = _resolver(client, image_base_url="https://image.tmdb.org/t/p/w500")
    mentions = [
        TVSeriesMention(title="Primary", year=2001),
        TVSeriesMention(title="Original", year=2002),
        TVSeriesMention(title="Alternative", year=2003),
    ]

    results = await resolver.resolve(_mentions(tv_series=mentions))

    assert [result.status for result in results.tv_series] == [
        ResultStatus.RESOLVED,
        ResultStatus.RESOLVED,
        ResultStatus.RESOLVED,
    ]
    assert [result.tv_series_mention for result in results.tv_series] == mentions
    assert [result.tv_series.tmdb_id for result in results.tv_series if result.tv_series] == [
        1,
        2,
        3,
    ]
    assert detail_requests == {
        "/3/tv/1": "aggregate_credits,external_ids",
        "/3/tv/2": "aggregate_credits,external_ids",
        "/3/tv/3": "aggregate_credits,alternative_titles,external_ids",
    }
    assert all(path.startswith("/3/tv/") for path in detail_requests)
    await resolver.aclose()


@pytest.mark.parametrize(
    ("provider_year", "expected_search_years"),
    [
        (2000 - 1, ["2000", "2001", "1999"]),
        (2000 + 1, ["2000", "2001"]),
    ],
)
async def test_resolver_searches_tv_adjacent_years_after_exact_year_has_no_match(
    provider_year: int,
    expected_search_years: list[str],
) -> None:
    """Resolve a TV Series whose provider first air year differs by one."""
    requested_search_years: list[str] = []

    async def handle(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/3/search/tv":
            search_year = request.url.params["first_air_date_year"]
            requested_search_years.append(search_year)
            if int(search_year) != provider_year:
                return httpx.Response(200, json={"results": []})
            return httpx.Response(
                200,
                json={
                    "results": [
                        {
                            "id": 1,
                            "name": "Target",
                            "first_air_date": f"{provider_year}-01-01",
                        }
                    ]
                },
            )

        assert request.url.path == "/3/tv/1"
        assert request.url.params["append_to_response"] == "aggregate_credits,external_ids"
        return httpx.Response(
            200,
            json={
                "id": 1,
                "name": "Target",
                "aggregate_credits": {"cast": []},
                "external_ids": {},
            },
        )

    client = _client(httpx.MockTransport(handle))
    resolver = _resolver(client, image_base_url="https://image.tmdb.org/t/p/w500")
    tv_series_mention = TVSeriesMention(title="Target", year=2000)

    results = await resolver.resolve(_mentions(tv_series=[tv_series_mention]))

    assert requested_search_years == expected_search_years
    result = results.tv_series[0]
    assert result.status is ResultStatus.RESOLVED
    assert result.tv_series_mention is tv_series_mention
    assert result.tv_series_mention.year == 2000
    assert result.tv_series is not None
    assert result.tv_series.first_air_year == provider_year
    await resolver.aclose()


async def test_resolver_limits_tv_resolution_to_first_page_and_three_candidates() -> None:
    """Inspect only page one and the first three candidates for each tolerated TV year."""
    requested_searches: list[tuple[str, str]] = []
    requested_detail_paths: list[str] = []

    async def handle(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/3/search/tv":
            search_year = int(request.url.params["first_air_date_year"])
            page = request.url.params["page"]
            requested_searches.append((str(search_year), page))
            assert page == "1"
            return httpx.Response(
                200,
                json={
                    "total_pages": 2,
                    "results": [
                        {
                            "id": search_year * 10 + identifier,
                            "name": "No Match",
                            "first_air_date": f"{search_year}-01-01",
                        }
                        for identifier in range(1, 5)
                    ],
                },
            )

        requested_detail_paths.append(request.url.path)
        assert request.url.params["append_to_response"] == (
            "aggregate_credits,alternative_titles,external_ids"
        )
        identifier = int(request.url.path.rsplit("/", maxsplit=1)[-1])
        return httpx.Response(
            200,
            json={
                "id": identifier,
                "name": "No Match",
                "aggregate_credits": {},
                "external_ids": {},
                "alternative_titles": {"results": []},
            },
        )

    client = _client(httpx.MockTransport(handle))
    resolver = _resolver(client, image_base_url="https://image.tmdb.org/t/p/w500")

    results = await resolver.resolve(
        _mentions(tv_series=[TVSeriesMention(title="Target", year=2020)])
    )

    assert requested_searches == [("2020", "1"), ("2021", "1"), ("2019", "1")]
    assert requested_detail_paths == [
        f"/3/tv/{search_year * 10 + identifier}"
        for search_year in (2020, 2021, 2019)
        for identifier in range(1, 4)
    ]
    assert results.tv_series[0].status is ResultStatus.UNRESOLVED
    assert results.tv_series[0].tv_series is None
    await resolver.aclose()


async def test_resolver_returns_first_matching_tv_candidate() -> None:
    """Select the first TV candidate that matches the canonical title and year."""
    requested_search_years: list[str] = []
    detail_paths: list[str] = []

    async def handle(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/3/search/tv":
            requested_search_years.append(request.url.params["first_air_date_year"])
            return httpx.Response(
                200,
                json={
                    "results": [
                        {
                            "id": 1,
                            "name": "Target",
                            "first_air_date": "2015-01-01",
                        },
                        {
                            "id": 2,
                            "name": "Target",
                            "first_air_date": "2015-01-01",
                        },
                    ]
                },
            )
        detail_paths.append(request.url.path)
        return httpx.Response(
            200,
            json={
                "id": 1,
                "name": "Target",
                "aggregate_credits": {},
                "external_ids": {},
            },
        )

    client = _client(httpx.MockTransport(handle))
    resolver = _resolver(client, image_base_url="https://image.tmdb.org/t/p/w500")

    results = await resolver.resolve(
        _mentions(tv_series=[TVSeriesMention(title="Target", year=2015)])
    )

    assert requested_search_years == ["2015"]
    assert detail_paths == ["/3/tv/1"]
    assert results.tv_series[0].tv_series is not None
    assert results.tv_series[0].tv_series.tmdb_id == 1
    await resolver.aclose()


async def test_resolver_retains_unresolved_tv_mentions_after_mismatches_or_absence() -> None:
    """Keep original TV Mentions when TMDB has no title-and-year match."""
    detail_paths: list[str] = []

    async def handle(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/3/search/tv":
            query = request.url.params["query"]
            if query in {"Year", "Wrong", "Title"}:
                return httpx.Response(200, json={"results": []})
            return httpx.Response(
                200,
                json={
                    "results": {
                        "Wrong Year": [
                            {
                                "id": 1,
                                "name": "Wrong Year",
                                "first_air_date": "1998-01-01",
                            }
                        ],
                        "Wrong Title": [
                            {
                                "id": 2,
                                "name": "Provider Title",
                                "first_air_date": "2000-01-01",
                            }
                        ],
                        "Missing": [],
                    }[query]
                },
            )
        detail_paths.append(request.url.path)
        return httpx.Response(
            200,
            json={
                "id": 2,
                "name": "Provider Title",
                "aggregate_credits": {},
                "external_ids": {},
                "alternative_titles": {"results": []},
            },
        )

    client = _client(httpx.MockTransport(handle))
    resolver = _resolver(client, image_base_url="https://image.tmdb.org/t/p/w500")
    mentions = [
        TVSeriesMention(title="Wrong Year", year=2000),
        TVSeriesMention(title="Wrong Title", year=2000),
        TVSeriesMention(title="Missing", year=2000),
    ]

    results = await resolver.resolve(_mentions(tv_series=mentions))

    assert detail_paths == ["/3/tv/2", "/3/tv/1"]
    assert [result.status for result in results.tv_series] == [
        ResultStatus.UNRESOLVED,
        ResultStatus.UNRESOLVED,
        ResultStatus.UNRESOLVED,
    ]
    assert [result.tv_series_mention for result in results.tv_series] == mentions
    assert all(result.tv_series is None for result in results.tv_series)
    await resolver.aclose()


async def test_resolver_enriches_canonical_tv_identity_and_provider_ordered_metadata() -> None:
    """Use interpreted identity while retaining required provider metadata semantics."""

    async def handle(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/3/search/tv":
            return httpx.Response(
                200,
                json={
                    "results": [
                        {
                            "id": 55,
                            "name": "Localized Provider Title",
                            "original_name": "  Canonical\tTitle ",
                            "first_air_date": "2019-01-01",
                        }
                    ]
                },
            )
        assert request.url.path == "/3/tv/55"
        assert request.url.params["append_to_response"] == "aggregate_credits,external_ids"
        return httpx.Response(
            200,
            json={
                "id": 55,
                "name": "Localized Provider Title",
                "status": "Ended",
                "last_air_date": "2022-07-01",
                "created_by": [
                    {"name": "Creator One"},
                    {"name": "Creator Two"},
                    {"name": "Creator One"},
                ],
                "overview": "Provider synopsis.",
                "poster_path": "/series.jpg",
                "vote_average": 8.2,
                "aggregate_credits": {
                    "cast": [
                        {"name": "Lead"},
                        {"name": "Lead"},
                        {"name": ""},
                        {"name": "Fourth"},
                        {"name": "Fifth"},
                        {"name": "Sixth"},
                    ]
                },
                "external_ids": {"imdb_id": " tt1234567 "},
            },
        )

    client = _client(httpx.MockTransport(handle))
    resolver = _resolver(client, image_base_url="https://image.tmdb.org/t/p/w500/")
    mention = TVSeriesMention(title="Canonical Title", year=2019)

    results = await resolver.resolve(_mentions(tv_series=[mention]))

    resolved = results.tv_series[0]
    assert resolved.status is ResultStatus.RESOLVED
    assert resolved.tv_series is not None
    assert resolved.tv_series.title == "Localized Provider Title"
    assert resolved.tv_series.first_air_year == 2019
    assert resolved.tv_series.last_air_year == 2022
    assert resolved.tv_series.cast == ["Lead", "Lead", "", "Fourth", "Fifth"]
    assert resolved.tv_series.creators == ["Creator One", "Creator Two"]
    assert resolved.tv_series.description == "Provider synopsis."
    assert resolved.tv_series.poster_url == "https://image.tmdb.org/t/p/w500/series.jpg"
    assert resolved.tv_series.tmdb_id == 55
    assert resolved.tv_series.tmdb_url == "https://www.themoviedb.org/tv/55"
    assert resolved.tv_series.imdb_id == "tt1234567"
    assert resolved.tv_series.imdb_url == "https://www.imdb.com/title/tt1234567/"
    assert resolved.tv_series.tmdb_score == 8.2
    await resolver.aclose()


@pytest.mark.parametrize(
    ("status", "last_air_date", "expected_year"),
    [
        ("Ended", "2025-02-01", 2025),
        ("Canceled", "2024-12-01", 2024),
        ("Returning Series", "2023-01-01", None),
        ("Ended", None, None),
        ("Ended", "", None),
        ("Canceled", "unknown", None),
    ],
)
async def test_resolver_maps_tv_last_air_year_only_for_complete_series(
    status: str,
    last_air_date: str | None,
    expected_year: int | None,
) -> None:
    """Expose final air years only for exact completed TMDB statuses and valid dates."""

    async def handle(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/3/search/tv":
            return httpx.Response(
                200,
                json={
                    "results": [
                        {
                            "id": 1,
                            "name": "Status Test",
                            "first_air_date": "2020-01-01",
                        }
                    ]
                },
            )
        return httpx.Response(
            200,
            json={
                "id": 1,
                "name": "Status Test",
                "status": status,
                "last_air_date": last_air_date,
                "aggregate_credits": {},
                "external_ids": {},
            },
        )

    client = _client(httpx.MockTransport(handle))
    resolver = _resolver(client, image_base_url="https://image.tmdb.org/t/p/w500")

    results = await resolver.resolve(
        _mentions(tv_series=[TVSeriesMention(title="Status Test", year=2020)])
    )

    assert results.tv_series[0].tv_series is not None
    assert results.tv_series[0].tv_series.last_air_year == expected_year
    await resolver.aclose()


@pytest.mark.parametrize(
    ("aggregate_credits", "expected_cast"),
    [
        ({"cast": [{"name": "One"}, {"name": "Two"}]}, ["One", "Two"]),
        ({}, []),
    ],
)
async def test_resolver_handles_short_or_absent_tv_aggregate_cast(
    aggregate_credits: dict[str, object],
    expected_cast: list[str],
) -> None:
    """Keep fewer-than-five and absent aggregate cast payloads valid and ordered."""

    async def handle(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/3/search/tv":
            return httpx.Response(
                200,
                json={
                    "results": [
                        {
                            "id": 1,
                            "name": "Cast Test",
                            "first_air_date": "2020-01-01",
                        }
                    ]
                },
            )
        return httpx.Response(
            200,
            json={
                "id": 1,
                "name": "Cast Test",
                "aggregate_credits": aggregate_credits,
                "external_ids": {},
            },
        )

    client = _client(httpx.MockTransport(handle))
    resolver = _resolver(client, image_base_url="https://image.tmdb.org/t/p/w500")

    results = await resolver.resolve(
        _mentions(tv_series=[TVSeriesMention(title="Cast Test", year=2020)])
    )

    assert results.tv_series[0].tv_series is not None
    assert results.tv_series[0].tv_series.cast == expected_cast
    await resolver.aclose()


async def test_resolver_keeps_optional_tv_metadata_nullable() -> None:
    """Map missing optional TV provider metadata to required nullable fields."""

    async def handle(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/3/search/tv":
            return httpx.Response(
                200,
                json={
                    "results": [
                        {
                            "id": 1,
                            "name": "Optional Metadata",
                            "first_air_date": "2020-01-01",
                        }
                    ]
                },
            )
        return httpx.Response(
            200,
            json={
                "id": 1,
                "name": "Optional Metadata",
                "status": "Returning Series",
                "last_air_date": "2023-01-01",
                "aggregate_credits": {},
                "external_ids": {},
            },
        )

    client = _client(httpx.MockTransport(handle))
    resolver = _resolver(client, image_base_url="https://image.tmdb.org/t/p/w500")

    results = await resolver.resolve(
        _mentions(tv_series=[TVSeriesMention(title="Optional Metadata", year=2020)])
    )

    assert results.tv_series[0].tv_series is not None
    assert results.tv_series[0].tv_series.last_air_year is None
    assert results.tv_series[0].tv_series.poster_url is None
    assert results.tv_series[0].tv_series.imdb_id is None
    assert results.tv_series[0].tv_series.imdb_url is None
    assert results.tv_series[0].tv_series.creators == []
    await resolver.aclose()


async def test_resolver_preserves_per_kind_order_despite_out_of_order_completion() -> None:
    """Preserve independent mention order while Movie and TV requests overlap."""
    detail_completion_order: list[str] = []
    detail_delays = {
        "/3/movie/1": 0.04,
        "/3/movie/2": 0.03,
        "/3/tv/3": 0.02,
        "/3/tv/4": 0.01,
    }

    async def handle(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/3/search/movie":
            identifier = int(request.url.params["query"].removesuffix(" Movie"))
            return httpx.Response(
                200,
                json={
                    "results": [
                        {
                            "id": identifier,
                            "title": request.url.params["query"],
                            "first_air_date": "2020-01-01",
                            "release_date": "2020-01-01",
                        }
                    ]
                },
            )
        if path == "/3/search/tv":
            identifier = int(request.url.params["query"].removesuffix(" TV"))
            return httpx.Response(
                200,
                json={
                    "results": [
                        {
                            "id": identifier,
                            "name": request.url.params["query"],
                            "first_air_date": "2020-01-01",
                        }
                    ]
                },
            )

        await asyncio.sleep(detail_delays[path])
        detail_completion_order.append(path)
        identifier = int(path.rsplit("/", maxsplit=1)[-1])
        if path.startswith("/3/movie/"):
            return httpx.Response(
                200,
                json={
                    "id": identifier,
                    "title": f"{identifier} Movie",
                    "release_date": "2020-01-01",
                },
            )
        return httpx.Response(
            200,
            json={
                "id": identifier,
                "name": f"{identifier} TV",
                "aggregate_credits": {},
                "external_ids": {},
            },
        )

    client = _client(httpx.MockTransport(handle))
    resolver = _resolver(client, image_base_url="https://image.tmdb.org/t/p/w500")
    movie_mentions = [
        MovieMention(title="1 Movie", year=2020),
        MovieMention(title="2 Movie", year=2020),
    ]
    tv_mentions = [
        TVSeriesMention(title="3 TV", year=2020),
        TVSeriesMention(title="4 TV", year=2020),
    ]

    results = await resolver.resolve(_mentions(movie_mentions, tv_mentions))

    assert detail_completion_order == ["/3/tv/4", "/3/tv/3", "/3/movie/2", "/3/movie/1"]
    assert [result.movie_mention for result in results.movies] == movie_mentions
    assert [result.tv_series_mention for result in results.tv_series] == tv_mentions
    await resolver.aclose()


async def test_resolver_maps_tmdb_http_failures_to_enrichment_error() -> None:
    """Expose TMDB HTTP failures through the extraction enrichment policy."""

    async def handle(request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, request=request)

    client = _client(httpx.MockTransport(handle))
    resolver = _resolver(client, image_base_url="https://image.tmdb.org/t/p/w500")

    with pytest.raises(EnrichmentError, match="TMDB candidate resolution"):
        await resolver.resolve(_mentions(movies=[MovieMention(title="Dune: Part One", year=2021)]))

    await resolver.aclose()


async def test_resolver_maps_tmdb_timeouts_to_pipeline_timeout() -> None:
    """Expose TMDB timeouts through the shared pipeline timeout policy."""

    async def handle(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out", request=request)

    client = _client(httpx.MockTransport(handle))
    resolver = _resolver(client, image_base_url="https://image.tmdb.org/t/p/w500")

    with pytest.raises(PipelineTimeoutError, match="TMDB candidate resolution timed out"):
        await resolver.resolve(_mentions(movies=[MovieMention(title="Dune: Part One", year=2021)]))

    await resolver.aclose()


async def test_resolver_maps_invalid_tv_json_to_enrichment_error() -> None:
    """Map invalid JSON from a TV endpoint to the whole-request error policy."""

    async def handle(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"{")

    client = _client(httpx.MockTransport(handle))
    resolver = _resolver(client, image_base_url="https://image.tmdb.org/t/p/w500")

    with pytest.raises(EnrichmentError, match="TMDB candidate resolution"):
        await resolver.resolve(
            _mentions(tv_series=[TVSeriesMention(title="Invalid JSON", year=2020)])
        )

    await resolver.aclose()


@pytest.mark.parametrize("missing_field", ["aggregate_credits", "external_ids"])
async def test_resolver_rejects_missing_required_tv_appended_responses(
    missing_field: str,
) -> None:
    """Fail the complete grouped resolution when a requested TV append is absent."""

    async def handle(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/3/search/tv":
            return httpx.Response(
                200,
                json={
                    "results": [
                        {
                            "id": 1,
                            "name": "Required Append",
                            "first_air_date": "2020-01-01",
                        }
                    ]
                },
            )
        payload: dict[str, object] = {"id": 1, "name": "Required Append"}
        if missing_field != "aggregate_credits":
            payload["aggregate_credits"] = {}
        if missing_field != "external_ids":
            payload["external_ids"] = {}
        return httpx.Response(200, json=payload)

    client = _client(httpx.MockTransport(handle))
    resolver = _resolver(client, image_base_url="https://image.tmdb.org/t/p/w500")

    with pytest.raises(EnrichmentError, match="TMDB candidate resolution"):
        await resolver.resolve(
            _mentions(tv_series=[TVSeriesMention(title="Required Append", year=2020)])
        )

    await resolver.aclose()


async def test_resolver_aborts_grouped_resolution_without_partial_results() -> None:
    """Raise a TV provider failure instead of returning a partial grouped result."""

    async def handle(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/3/search/movie":
            return httpx.Response(
                200,
                json={
                    "results": [
                        {
                            "id": 1,
                            "title": "Movie Success",
                            "release_date": "2020-01-01",
                        }
                    ]
                },
            )
        if request.url.path == "/3/movie/1":
            await asyncio.sleep(0.01)
            return httpx.Response(
                200,
                json={
                    "id": 1,
                    "title": "Movie Success",
                    "release_date": "2020-01-01",
                },
            )
        assert request.url.path == "/3/search/tv"
        return httpx.Response(503, request=request)

    client = _client(httpx.MockTransport(handle))
    resolver = _resolver(client, image_base_url="https://image.tmdb.org/t/p/w500")

    with pytest.raises(EnrichmentError, match="TMDB candidate resolution"):
        await resolver.resolve(
            _mentions(
                movies=[MovieMention(title="Movie Success", year=2020)],
                tv_series=[TVSeriesMention(title="TV Failure", year=2020)],
            )
        )

    await resolver.aclose()


async def test_factory_builds_closable_tmdb_resolver(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Build one resolver with an owned TMDB request observer."""
    caplog.set_level(logging.INFO, logger="reelio.extraction.provider_observability")
    resolver = create_tmdb_screen_work_resolver(_settings(), DisabledCache())

    assert isinstance(resolver, TMDBScreenWorkResolver)
    try:
        await resolver._client.event_hooks["request"][0](
            httpx.Request("GET", "https://provider.test")
        )
        assert caplog.records[-1].__dict__["provider"] == "tmdb"
    finally:
        await resolver.aclose()


async def test_resolver_waits_for_every_strict_resolution_before_fuzzy_fallback() -> None:
    """Start fuzzy detail loads only after every strict resolution has completed."""
    strict_detail_started = asyncio.Event()
    release_strict_detail = asyncio.Event()
    fuzzy_detail_requested = asyncio.Event()

    async def handle(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/3/search/movie":
            return httpx.Response(
                200,
                json={
                    "results": [
                        {
                            "id": 1,
                            "title": "Target Movi",
                            "release_date": "",
                        }
                    ]
                },
            )
        if request.url.path == "/3/search/tv":
            return httpx.Response(
                200,
                json={
                    "results": [
                        {
                            "id": 2,
                            "name": "Exact Series",
                            "first_air_date": "2020-01-01",
                        }
                    ]
                },
            )
        if request.url.path == "/3/movie/1":
            fuzzy_detail_requested.set()
            return httpx.Response(
                200,
                json={
                    "id": 1,
                    "title": "Target Movi",
                    "release_date": "2020-01-01",
                },
            )

        assert request.url.path == "/3/tv/2"
        strict_detail_started.set()
        await release_strict_detail.wait()
        return httpx.Response(
            200,
            json={
                "id": 2,
                "name": "Exact Series",
                "aggregate_credits": {},
                "external_ids": {},
            },
        )

    client = _client(httpx.MockTransport(handle))
    resolver = _resolver(client, image_base_url="https://image.tmdb.org/t/p/w500")
    fuzzy_movie_mention = MovieMention(title="Target Movie", year=2020)
    exact_tv_mention = TVSeriesMention(title="Exact Series", year=2020)

    resolve_task = asyncio.create_task(
        resolver.resolve(
            _mentions(
                movies=[fuzzy_movie_mention],
                tv_series=[exact_tv_mention],
            )
        )
    )
    await strict_detail_started.wait()
    await asyncio.sleep(0)
    assert fuzzy_detail_requested.is_set() is False

    release_strict_detail.set()
    results = await resolve_task

    assert results.movies[0].movie_mention is fuzzy_movie_mention
    assert results.movies[0].movie is not None
    assert results.movies[0].movie.tmdb_id == 1
    assert results.tv_series[0].tv_series_mention is exact_tv_mention
    assert results.tv_series[0].tv_series is not None
    assert results.tv_series[0].tv_series.tmdb_id == 2
    await resolver.aclose()


@pytest.mark.parametrize("match_source", ["primary", "original", "alternative"])
async def test_resolver_keeps_strict_exact_matches_ahead_of_fuzzy_candidates(
    match_source: str,
) -> None:
    """Choose a later exact candidate instead of an earlier fuzzy candidate."""
    requested_search_years: list[str] = []
    detail_appends: dict[str, str] = {}

    async def handle(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/3/search/movie":
            requested_search_years.append(request.url.params["year"])
            return httpx.Response(
                200,
                json={
                    "results": [
                        {
                            "id": 1,
                            "title": "Target Movi",
                            "release_date": "2020-01-01",
                        },
                        {
                            "id": 2,
                            "title": (
                                "Target Movie" if match_source == "primary" else "Provider Title"
                            ),
                            "original_title": (
                                "Target Movie"
                                if match_source == "original"
                                else "Provider Original"
                            ),
                            "release_date": "2020-01-01",
                        },
                    ]
                },
            )

        detail_appends[request.url.path] = request.url.params["append_to_response"]
        identifier = int(request.url.path.rsplit("/", maxsplit=1)[-1])
        return httpx.Response(
            200,
            json={
                "id": identifier,
                "title": "Target Movie",
                "release_date": "2020-01-01",
                "alternative_titles": {
                    "titles": (
                        [{"title": "Target Movie"}]
                        if identifier == 2 and match_source == "alternative"
                        else []
                    )
                },
            },
        )

    client = _client(httpx.MockTransport(handle))
    resolver = _resolver(client, image_base_url="https://image.tmdb.org/t/p/w500")

    results = await resolver.resolve(
        _mentions(movies=[MovieMention(title="Target Movie", year=2020)])
    )

    assert requested_search_years == ["2020"]
    assert detail_appends == {
        "/3/movie/1": "credits,alternative_titles",
        "/3/movie/2": (
            "credits,alternative_titles" if match_source == "alternative" else "credits"
        ),
    }
    assert results.movies[0].status is ResultStatus.RESOLVED
    assert results.movies[0].movie is not None
    assert results.movies[0].movie.tmdb_id == 2
    await resolver.aclose()


async def test_resolver_fuzzy_matches_movie_primary_title_with_unicode_normalization() -> None:
    """Resolve a Movie through a primary title with case and Unicode variation."""

    async def handle(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/3/search/movie":
            return httpx.Response(
                200,
                json={
                    "results": [
                        {
                            "id": 1,
                            "title": "  ame\u0301lie  ",
                            "original_title": "Provider Original",
                            "release_date": "2020-01-01",
                        }
                    ]
                },
            )

        assert request.url.path == "/3/movie/1"
        return httpx.Response(
            200,
            json={
                "id": 1,
                "title": "Amélie",
                "release_date": "2020-01-01",
                "alternative_titles": {"titles": []},
            },
        )

    client = _client(httpx.MockTransport(handle))
    resolver = _resolver(client, image_base_url="https://image.tmdb.org/t/p/w500")
    movie_mention = MovieMention(title="Amélie", year=2020)

    results = await resolver.resolve(_mentions(movies=[movie_mention]))

    result = results.movies[0]
    assert result.status is ResultStatus.RESOLVED
    assert result.movie_mention is movie_mention
    assert result.movie is not None
    assert result.movie.tmdb_id == 1
    await resolver.aclose()


async def test_resolver_fuzzy_matches_tv_original_title_with_collapsed_whitespace() -> None:
    """Resolve a TV Series from its original title and detailed first air year."""

    async def handle(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/3/search/tv":
            return httpx.Response(
                200,
                json={
                    "results": [
                        {
                            "id": 2,
                            "name": "Provider Name",
                            "original_name": "  ame\u0301lie\t",
                            "first_air_date": "2020-01-01",
                        }
                    ]
                },
            )

        assert request.url.path == "/3/tv/2"
        return httpx.Response(
            200,
            json={
                "id": 2,
                "name": "Provider Name",
                "first_air_date": "2019-01-01",
                "aggregate_credits": {},
                "external_ids": {},
                "alternative_titles": {"titles": []},
            },
        )

    client = _client(httpx.MockTransport(handle))
    resolver = _resolver(client, image_base_url="https://image.tmdb.org/t/p/w500")
    tv_series_mention = TVSeriesMention(title="AMÉLIE", year=2020)

    results = await resolver.resolve(_mentions(tv_series=[tv_series_mention]))

    result = results.tv_series[0]
    assert result.status is ResultStatus.RESOLVED
    assert result.tv_series_mention is tv_series_mention
    assert result.tv_series is not None
    assert result.tv_series.tmdb_id == 2
    assert result.tv_series.first_air_year == 2019
    await resolver.aclose()


@pytest.mark.parametrize(
    ("mention_title", "provider_title", "expected_status"),
    [
        ("Test Movie", "Testing Movif", ResultStatus.UNRESOLVED),
        ("Test Movie", "Test Movi", ResultStatus.RESOLVED),
        ("Amélie", "Amelie", ResultStatus.RESOLVED),
        ("A/B/C", "A-B-C", ResultStatus.UNRESOLVED),
    ],
)
async def test_resolver_fuzzy_title_threshold_preserves_accents_and_punctuation(
    mention_title: str,
    provider_title: str,
    expected_status: ResultStatus,
) -> None:
    """Use only scores above ninety without removing accents or punctuation."""
    detail_requests: list[str] = []

    async def handle(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/3/search/movie":
            return httpx.Response(
                200,
                json={
                    "results": [
                        {
                            "id": 1,
                            "title": provider_title,
                            "release_date": "",
                        }
                    ]
                },
            )

        detail_requests.append(request.url.path)
        return httpx.Response(
            200,
            json={
                "id": 1,
                "title": provider_title,
                "release_date": "2020-01-01",
            },
        )

    client = _client(httpx.MockTransport(handle))
    resolver = _resolver(client, image_base_url="https://image.tmdb.org/t/p/w500")
    movie_mention = MovieMention(title=mention_title, year=2020)

    results = await resolver.resolve(_mentions(movies=[movie_mention]))

    result = results.movies[0]
    assert result.status is expected_status
    assert result.movie_mention is movie_mention
    assert (result.movie is not None) is (expected_status is ResultStatus.RESOLVED)
    assert detail_requests == (["/3/movie/1"] if expected_status is ResultStatus.RESOLVED else [])
    await resolver.aclose()


async def test_resolver_fuzzy_resolution_ignores_alternative_titles() -> None:
    """Leave a Mention unresolved when only an alternative title is near."""

    async def handle(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/3/search/movie":
            return httpx.Response(
                200,
                json={
                    "results": [
                        {
                            "id": 1,
                            "title": "Unrelated Primary",
                            "original_title": "Unrelated Original",
                            "release_date": "2020-01-01",
                        }
                    ]
                },
            )

        assert request.url.path == "/3/movie/1"
        return httpx.Response(
            200,
            json={
                "id": 1,
                "title": "Unrelated Primary",
                "release_date": "2020-01-01",
                "alternative_titles": {"titles": [{"title": "Target Movi"}]},
            },
        )

    client = _client(httpx.MockTransport(handle))
    resolver = _resolver(client, image_base_url="https://image.tmdb.org/t/p/w500")
    movie_mention = MovieMention(title="Target Movie", year=2020)

    results = await resolver.resolve(_mentions(movies=[movie_mention]))

    result = results.movies[0]
    assert result.status is ResultStatus.UNRESOLVED
    assert result.movie_mention is movie_mention
    assert result.movie is None
    await resolver.aclose()


async def test_resolver_fuzzy_uses_provider_order_within_three_candidate_bounds() -> None:
    """Choose the first qualifying retained Movie Candidate without more searches."""
    requested_search_years: list[str] = []
    requested_detail_paths: list[str] = []

    async def handle(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/3/search/movie":
            search_year = int(request.url.params["year"])
            requested_search_years.append(str(search_year))
            if search_year == 2020:
                results = [
                    {
                        "id": 100 + identifier,
                        "title": "No Match",
                        "release_date": "",
                    }
                    for identifier in range(3)
                ]
                results.append(
                    {
                        "id": 104,
                        "title": "Target Movi",
                        "release_date": "2020-01-01",
                    }
                )
            elif search_year == 2021:
                results = [
                    {
                        "id": 201,
                        "title": "No Match",
                        "release_date": "",
                    },
                    {
                        "id": 202,
                        "title": "Target Movi",
                        "release_date": "2021-01-01",
                    },
                    {
                        "id": 203,
                        "title": "target movie",
                        "release_date": "2021-01-01",
                    },
                    {
                        "id": 204,
                        "title": "No Match",
                        "release_date": "",
                    },
                ]
            else:
                results = [
                    {
                        "id": 300 + identifier,
                        "title": "No Match",
                        "release_date": "",
                    }
                    for identifier in range(4)
                ]
            return httpx.Response(200, json={"results": results, "total_pages": 2})

        requested_detail_paths.append(request.url.path)
        identifier = int(request.url.path.rsplit("/", maxsplit=1)[-1])
        return httpx.Response(
            200,
            json={
                "id": identifier,
                "title": "Target Movie",
                "release_date": "2021-01-01",
                "alternative_titles": {"titles": []},
            },
        )

    client = _client(httpx.MockTransport(handle))
    resolver = _resolver(client, image_base_url="https://image.tmdb.org/t/p/w500")

    results = await resolver.resolve(
        _mentions(movies=[MovieMention(title="Target Movie", year=2020)])
    )

    assert requested_search_years == ["2020", "2021", "2019"]
    assert requested_detail_paths == ["/3/movie/202", "/3/movie/203"]
    assert "/3/movie/104" not in requested_detail_paths
    assert results.movies[0].movie is not None
    assert results.movies[0].movie.tmdb_id == 202
    await resolver.aclose()


async def test_resolver_fuzzy_reuses_details_loaded_by_strict_verification() -> None:
    """Reuse a strict verification response instead of fetching fuzzy details twice."""
    detail_requests: list[str] = []

    async def handle(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/3/search/movie":
            return httpx.Response(
                200,
                json={
                    "results": [
                        {
                            "id": 1,
                            "title": "Target Movi",
                            "release_date": "2020-01-01",
                        }
                    ]
                },
            )

        detail_requests.append(request.url.path)
        assert request.url.params["append_to_response"] == "credits,alternative_titles"
        return httpx.Response(
            200,
            json={
                "id": 1,
                "title": "Target Movi",
                "release_date": "2020-01-01",
                "alternative_titles": {"titles": []},
            },
        )

    client = _client(httpx.MockTransport(handle))
    resolver = _resolver(client, image_base_url="https://image.tmdb.org/t/p/w500")

    results = await resolver.resolve(
        _mentions(movies=[MovieMention(title="Target Movie", year=2020)])
    )

    assert detail_requests == ["/3/movie/1"]
    assert results.movies[0].movie is not None
    assert results.movies[0].movie.tmdb_id == 1
    await resolver.aclose()


@pytest.mark.parametrize(
    "first_detail_release_date",
    [None, "", "not-a-date", "2018-01-01"],
)
async def test_resolver_fuzzy_skips_movies_without_acceptable_detail_release_year(
    first_detail_release_date: object,
) -> None:
    """Continue after a missing, malformed, or distant Movie release date."""
    requested_detail_paths: list[str] = []

    async def handle(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/3/search/movie":
            results = (
                [
                    {
                        "id": 1,
                        "title": "Target Movi",
                        "release_date": "",
                    },
                    {
                        "id": 2,
                        "title": "Target Movix",
                        "release_date": "",
                    },
                ]
                if request.url.params["year"] == "2020"
                else []
            )
            return httpx.Response(200, json={"results": results})

        requested_detail_paths.append(request.url.path)
        identifier = int(request.url.path.rsplit("/", maxsplit=1)[-1])
        return httpx.Response(
            200,
            json={
                "id": identifier,
                "title": "Target Movie",
                "release_date": (first_detail_release_date if identifier == 1 else "2021-01-01"),
            },
        )

    client = _client(httpx.MockTransport(handle))
    resolver = _resolver(client, image_base_url="https://image.tmdb.org/t/p/w500")
    movie_mention = MovieMention(title="Target Movie", year=2020)

    results = await resolver.resolve(_mentions(movies=[movie_mention]))

    result = results.movies[0]
    assert requested_detail_paths == ["/3/movie/1", "/3/movie/2"]
    assert result.status is ResultStatus.RESOLVED
    assert result.movie_mention is movie_mention
    assert result.movie is not None
    assert result.movie.tmdb_id == 2
    assert result.movie.year == 2021
    await resolver.aclose()


@pytest.mark.parametrize(
    "first_detail_first_air_date",
    [None, "", "not-a-date", "2018-01-01"],
)
async def test_resolver_fuzzy_skips_tv_without_acceptable_detail_first_air_year(
    first_detail_first_air_date: object,
) -> None:
    """Continue after a missing, malformed, or distant TV first air date."""
    requested_detail_paths: list[str] = []

    async def handle(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/3/search/tv":
            results = (
                [
                    {
                        "id": 1,
                        "name": "Target Serie",
                        "first_air_date": "",
                    },
                    {
                        "id": 2,
                        "name": "Target Seriez",
                        "first_air_date": "",
                    },
                ]
                if request.url.params["first_air_date_year"] == "2020"
                else []
            )
            return httpx.Response(200, json={"results": results})

        requested_detail_paths.append(request.url.path)
        identifier = int(request.url.path.rsplit("/", maxsplit=1)[-1])
        return httpx.Response(
            200,
            json={
                "id": identifier,
                "name": "Target Series",
                "first_air_date": (
                    first_detail_first_air_date if identifier == 1 else "2021-01-01"
                ),
                "aggregate_credits": {},
                "external_ids": {},
            },
        )

    client = _client(httpx.MockTransport(handle))
    resolver = _resolver(client, image_base_url="https://image.tmdb.org/t/p/w500")
    tv_series_mention = TVSeriesMention(title="Target Series", year=2020)

    results = await resolver.resolve(_mentions(tv_series=[tv_series_mention]))

    result = results.tv_series[0]
    assert requested_detail_paths == ["/3/tv/1", "/3/tv/2"]
    assert result.status is ResultStatus.RESOLVED
    assert result.tv_series_mention is tv_series_mention
    assert result.tv_series is not None
    assert result.tv_series.tmdb_id == 2
    assert result.tv_series.first_air_year == 2021
    await resolver.aclose()


@pytest.mark.parametrize("missing_field", ["id", "title"])
async def test_resolver_rejects_missing_required_movie_fallback_details(
    missing_field: str,
) -> None:
    """Fail the grouped request when fuzzy Movie details lack identity fields."""

    async def handle(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/3/search/movie":
            return httpx.Response(
                200,
                json={
                    "results": [
                        {
                            "id": 1,
                            "title": "Target Movi",
                            "release_date": "",
                        }
                    ]
                },
            )

        payload: dict[str, object] = {
            "id": 1,
            "title": "Target Movie",
            "release_date": "2020-01-01",
        }
        payload.pop(missing_field)
        return httpx.Response(200, json=payload)

    client = _client(httpx.MockTransport(handle))
    resolver = _resolver(client, image_base_url="https://image.tmdb.org/t/p/w500")

    with pytest.raises(EnrichmentError, match="TMDB candidate resolution"):
        await resolver.resolve(_mentions(movies=[MovieMention(title="Target Movie", year=2020)]))

    await resolver.aclose()


@pytest.mark.parametrize("missing_field", ["aggregate_credits", "external_ids"])
async def test_resolver_rejects_missing_required_tv_fallback_details(
    missing_field: str,
) -> None:
    """Fail the grouped request when fuzzy TV details lack required appends."""

    async def handle(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/3/search/tv":
            return httpx.Response(
                200,
                json={
                    "results": [
                        {
                            "id": 1,
                            "name": "Target Serie",
                            "first_air_date": "",
                        }
                    ]
                },
            )

        payload: dict[str, object] = {
            "id": 1,
            "name": "Target Series",
            "first_air_date": "2020-01-01",
            "aggregate_credits": {},
            "external_ids": {},
        }
        payload.pop(missing_field)
        return httpx.Response(200, json=payload)

    client = _client(httpx.MockTransport(handle))
    resolver = _resolver(client, image_base_url="https://image.tmdb.org/t/p/w500")

    with pytest.raises(EnrichmentError, match="TMDB candidate resolution"):
        await resolver.resolve(
            _mentions(tv_series=[TVSeriesMention(title="Target Series", year=2020)])
        )

    await resolver.aclose()


async def test_resolver_preserves_fallback_result_order_after_reverse_detail_completion() -> None:
    """Keep Movie and TV result order when fuzzy details complete in reverse."""
    detail_completion_order: list[str] = []
    detail_delays = {
        "/3/movie/1": 0.04,
        "/3/movie/2": 0.03,
        "/3/tv/3": 0.02,
        "/3/tv/4": 0.01,
    }

    async def handle(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/3/search/movie":
            identifier = {"One Movie": 1, "Two Movie": 2}[request.url.params["query"]]
            return httpx.Response(
                200,
                json={
                    "results": [
                        {
                            "id": identifier,
                            "title": f"{request.url.params['query']}e",
                            "release_date": "",
                        }
                    ]
                },
            )
        if request.url.path == "/3/search/tv":
            identifier = {"Three TV": 3, "Four TV": 4}[request.url.params["query"]]
            return httpx.Response(
                200,
                json={
                    "results": [
                        {
                            "id": identifier,
                            "name": f"{request.url.params['query']}e",
                            "first_air_date": "",
                        }
                    ]
                },
            )

        await asyncio.sleep(detail_delays[request.url.path])
        detail_completion_order.append(request.url.path)
        identifier = int(request.url.path.rsplit("/", maxsplit=1)[-1])
        if request.url.path.startswith("/3/movie/"):
            return httpx.Response(
                200,
                json={
                    "id": identifier,
                    "title": f"{identifier} Movie",
                    "release_date": "2020-01-01",
                },
            )
        return httpx.Response(
            200,
            json={
                "id": identifier,
                "name": f"{identifier} TV",
                "first_air_date": "2020-01-01",
                "aggregate_credits": {},
                "external_ids": {},
            },
        )

    client = _client(httpx.MockTransport(handle))
    resolver = _resolver(client, image_base_url="https://image.tmdb.org/t/p/w500")
    movie_mentions = [
        MovieMention(title="One Movie", year=2020),
        MovieMention(title="Two Movie", year=2020),
    ]
    tv_series_mentions = [
        TVSeriesMention(title="Three TV", year=2020),
        TVSeriesMention(title="Four TV", year=2020),
    ]

    results = await resolver.resolve(_mentions(movie_mentions, tv_series_mentions))

    assert detail_completion_order == ["/3/tv/4", "/3/tv/3", "/3/movie/2", "/3/movie/1"]
    assert [result.movie_mention for result in results.movies] == movie_mentions
    assert [result.tv_series_mention for result in results.tv_series] == tv_series_mentions
    assert [result.movie.tmdb_id for result in results.movies if result.movie] == [1, 2]
    assert [result.tv_series.tmdb_id for result in results.tv_series if result.tv_series] == [3, 4]
    await resolver.aclose()


@pytest.mark.parametrize(
    ("failure", "expected_exception"),
    [
        ("http", EnrichmentError),
        ("timeout", PipelineTimeoutError),
        ("invalid_json", EnrichmentError),
    ],
)
async def test_resolver_maps_fallback_detail_failures(
    failure: str,
    expected_exception: type[Exception],
) -> None:
    """Map every fuzzy Movie detail failure through the extraction policy."""

    async def handle(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/3/search/movie":
            return httpx.Response(
                200,
                json={
                    "results": [
                        {
                            "id": 1,
                            "title": "Target Movi",
                            "release_date": "",
                        }
                    ]
                },
            )
        if failure == "http":
            return httpx.Response(503, request=request)
        if failure == "timeout":
            raise httpx.ReadTimeout("timed out", request=request)
        return httpx.Response(200, content=b"{")

    client = _client(httpx.MockTransport(handle))
    resolver = _resolver(client, image_base_url="https://image.tmdb.org/t/p/w500")

    with pytest.raises(expected_exception, match="TMDB candidate resolution"):
        await resolver.resolve(_mentions(movies=[MovieMention(title="Target Movie", year=2020)]))

    await resolver.aclose()


async def test_resolver_aborts_grouped_fallback_resolution_without_partial_results() -> None:
    """Raise a fallback provider failure after a sibling fallback has succeeded."""
    successful_movie_detail_loaded = asyncio.Event()

    async def handle(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/3/search/movie":
            return httpx.Response(
                200,
                json={
                    "results": [
                        {
                            "id": 1,
                            "title": "Movie Succes",
                            "release_date": "",
                        }
                    ]
                },
            )
        if request.url.path == "/3/search/tv":
            return httpx.Response(
                200,
                json={
                    "results": [
                        {
                            "id": 2,
                            "name": "TV Failur",
                            "first_air_date": "",
                        }
                    ]
                },
            )
        if request.url.path == "/3/movie/1":
            successful_movie_detail_loaded.set()
            return httpx.Response(
                200,
                json={
                    "id": 1,
                    "title": "Movie Succes",
                    "release_date": "2020-01-01",
                },
            )

        assert request.url.path == "/3/tv/2"
        await successful_movie_detail_loaded.wait()
        return httpx.Response(503, request=request)

    client = _client(httpx.MockTransport(handle))
    resolver = _resolver(client, image_base_url="https://image.tmdb.org/t/p/w500")

    with pytest.raises(EnrichmentError, match="TMDB candidate resolution"):
        await resolver.resolve(
            _mentions(
                movies=[MovieMention(title="Movie Success", year=2020)],
                tv_series=[TVSeriesMention(title="TV Failure", year=2020)],
            )
        )

    await resolver.aclose()


async def test_resolver_fragment_searches_movie_and_tv_without_years() -> None:
    """Resolve both kinds through bounded, yearless suffix fragment searches."""
    movie_direct_years: list[str] = []
    tv_direct_years: list[str] = []
    movie_fragment_params: list[dict[str, str]] = []
    tv_fragment_params: list[dict[str, str]] = []

    async def handle(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/3/search/movie":
            if "year" in request.url.params:
                movie_direct_years.append(request.url.params["year"])
                return httpx.Response(200, json={"results": []})
            movie_fragment_params.append(dict(request.url.params))
            return httpx.Response(
                200,
                json={"results": [{"id": 1, "title": "Target Movi"}]},
            )
        if request.url.path == "/3/search/tv":
            if "first_air_date_year" in request.url.params:
                tv_direct_years.append(request.url.params["first_air_date_year"])
                return httpx.Response(200, json={"results": []})
            tv_fragment_params.append(dict(request.url.params))
            return httpx.Response(
                200,
                json={"results": [{"id": 2, "name": "Target Serie"}]},
            )
        if request.url.path == "/3/movie/1":
            return httpx.Response(
                200,
                json={"id": 1, "title": "Target Movie", "release_date": "2020-01-01"},
            )

        assert request.url.path == "/3/tv/2"
        return httpx.Response(
            200,
            json={
                "id": 2,
                "name": "Target Series",
                "first_air_date": "2020-01-01",
                "aggregate_credits": {},
                "external_ids": {},
            },
        )

    client = _client(httpx.MockTransport(handle))
    resolver = _resolver(client, image_base_url="https://image.tmdb.org/t/p/w500")
    movie_mention = MovieMention(title="Target Movie", year=2020)
    tv_series_mention = TVSeriesMention(title="Target Series", year=2020)

    results = await resolver.resolve(_mentions([movie_mention], [tv_series_mention]))

    assert movie_direct_years == ["2020", "2021", "2019"]
    assert tv_direct_years == ["2020", "2021", "2019"]
    assert movie_fragment_params == [
        {
            "query": "Movie",
            "include_adult": "true",
            "language": "en-US",
            "page": "1",
        }
    ]
    assert tv_fragment_params == [
        {
            "query": "Series",
            "include_adult": "true",
            "language": "en-US",
            "page": "1",
        }
    ]
    assert results.movies[0].status is ResultStatus.RESOLVED
    assert results.movies[0].movie_mention is movie_mention
    assert results.movies[0].movie is not None
    assert results.movies[0].movie.tmdb_id == 1
    assert results.tv_series[0].status is ResultStatus.RESOLVED
    assert results.tv_series[0].tv_series_mention is tv_series_mention
    assert results.tv_series[0].tv_series is not None
    assert results.tv_series[0].tv_series.tmdb_id == 2
    await resolver.aclose()


async def test_resolver_waits_for_direct_fuzzy_resolution_before_fragment_search() -> None:
    """Delay Fragment Search until every direct fuzzy resolution has completed."""
    direct_fuzzy_detail_started = asyncio.Event()
    release_direct_fuzzy_detail = asyncio.Event()
    fragment_search_started = asyncio.Event()

    async def handle(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/3/search/movie":
            if "year" in request.url.params:
                if request.url.params["query"] == "Target Movie":
                    return httpx.Response(
                        200,
                        json={"results": [{"id": 1, "title": "Target Movi"}]},
                    )
                return httpx.Response(200, json={"results": []})
            assert request.url.params["query"] == "Film"
            fragment_search_started.set()
            return httpx.Response(
                200,
                json={"results": [{"id": 2, "title": "Fragment Fil"}]},
            )
        if request.url.path == "/3/movie/1":
            direct_fuzzy_detail_started.set()
            await release_direct_fuzzy_detail.wait()
            return httpx.Response(
                200,
                json={"id": 1, "title": "Target Movie", "release_date": "2020-01-01"},
            )

        assert request.url.path == "/3/movie/2"
        return httpx.Response(
            200,
            json={"id": 2, "title": "Fragment Film", "release_date": "2020-01-01"},
        )

    client = _client(httpx.MockTransport(handle))
    resolver = _resolver(client, image_base_url="https://image.tmdb.org/t/p/w500")
    resolve_task = asyncio.create_task(
        resolver.resolve(
            _mentions(
                movies=[
                    MovieMention(title="Target Movie", year=2020),
                    MovieMention(title="Fragment Film", year=2020),
                ]
            )
        )
    )

    await direct_fuzzy_detail_started.wait()
    await asyncio.sleep(0)
    assert fragment_search_started.is_set() is False

    release_direct_fuzzy_detail.set()
    results = await resolve_task

    assert fragment_search_started.is_set() is True
    assert [result.status for result in results.movies] == [
        ResultStatus.RESOLVED,
        ResultStatus.RESOLVED,
    ]
    await resolver.aclose()


@pytest.mark.parametrize("resolution_stage", ["strict", "direct_fuzzy"])
async def test_resolver_skips_fragment_search_after_earlier_resolution(
    resolution_stage: str,
) -> None:
    """Keep strict and direct fuzzy matches ahead of Fragment Search."""
    fragment_queries: list[str] = []

    async def handle(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/3/search/movie":
            if "year" not in request.url.params:
                fragment_queries.append(request.url.params["query"])
                return httpx.Response(200, json={"results": []})
            return httpx.Response(
                200,
                json={
                    "results": [
                        {
                            "id": 1,
                            "title": (
                                "Target Movie" if resolution_stage == "strict" else "Target Movi"
                            ),
                            "release_date": ("2020-01-01" if resolution_stage == "strict" else ""),
                        }
                    ]
                },
            )

        assert request.url.path == "/3/movie/1"
        return httpx.Response(
            200,
            json={"id": 1, "title": "Target Movie", "release_date": "2020-01-01"},
        )

    client = _client(httpx.MockTransport(handle))
    resolver = _resolver(client, image_base_url="https://image.tmdb.org/t/p/w500")

    results = await resolver.resolve(
        _mentions(movies=[MovieMention(title="Target Movie", year=2020)])
    )

    assert fragment_queries == []
    assert results.movies[0].status is ResultStatus.RESOLVED
    assert results.movies[0].movie is not None
    assert results.movies[0].movie.tmdb_id == 1
    await resolver.aclose()


@pytest.mark.parametrize(
    ("title", "expected_fragment_queries"),
    [
        ("Title", []),
        ("First Second", ["Second", "First"]),
        ("Echo Echo", ["Echo"]),
    ],
)
async def test_resolver_derives_bounded_fragment_queries(
    title: str,
    expected_fragment_queries: list[str],
) -> None:
    """Search suffix then prefix, skipping absent and duplicate fragments."""
    fragment_queries: list[str] = []

    async def handle(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/3/search/movie"
        if "year" not in request.url.params:
            fragment_queries.append(request.url.params["query"])
        return httpx.Response(200, json={"results": []})

    client = _client(httpx.MockTransport(handle))
    resolver = _resolver(client, image_base_url="https://image.tmdb.org/t/p/w500")
    movie_mention = MovieMention(title=title, year=2020)

    results = await resolver.resolve(_mentions(movies=[movie_mention]))

    result = results.movies[0]
    assert fragment_queries == expected_fragment_queries
    assert result.status is ResultStatus.UNRESOLVED
    assert result.movie_mention is movie_mention
    assert result.movie is None
    await resolver.aclose()


@pytest.mark.parametrize("suffix_resolves", [True, False])
async def test_resolver_preserves_normalized_title_tokens_in_fragment_queries(
    suffix_resolves: bool,
) -> None:
    """Preserve title punctuation and use the prefix only after suffix exhaustion."""
    title = "  L'Été: Spider-Man's   Re-entry  "
    suffix = "Spider-Man's Re-entry"
    prefix = "L'Été: Spider-Man's"
    fragment_queries: list[str] = []

    async def handle(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/3/search/movie":
            if "year" in request.url.params:
                return httpx.Response(200, json={"results": []})
            query = request.url.params["query"]
            fragment_queries.append(query)
            if (query == suffix and suffix_resolves) or (query == prefix and not suffix_resolves):
                return httpx.Response(
                    200,
                    json={
                        "results": [
                            {
                                "id": 1 if suffix_resolves else 2,
                                "title": "L'Été: Spider-Man's Re-entry",
                            }
                        ]
                    },
                )
            return httpx.Response(200, json={"results": []})

        identifier = int(request.url.path.rsplit("/", maxsplit=1)[-1])
        return httpx.Response(
            200,
            json={
                "id": identifier,
                "title": "L'Été: Spider-Man's Re-entry",
                "release_date": "2020-01-01",
            },
        )

    client = _client(httpx.MockTransport(handle))
    resolver = _resolver(client, image_base_url="https://image.tmdb.org/t/p/w500")

    results = await resolver.resolve(_mentions(movies=[MovieMention(title=title, year=2020)]))

    assert fragment_queries == ([suffix] if suffix_resolves else [suffix, prefix])
    assert results.movies[0].status is ResultStatus.RESOLVED
    assert results.movies[0].movie is not None
    assert results.movies[0].movie.tmdb_id == (1 if suffix_resolves else 2)
    await resolver.aclose()


async def test_resolver_limits_fragment_search_to_five_candidates() -> None:
    """Ignore a sixth fragment Candidate even when it would otherwise qualify."""
    fragment_queries: list[str] = []
    detail_paths: list[str] = []

    async def handle(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/3/search/movie":
            if "year" in request.url.params:
                return httpx.Response(200, json={"results": []})
            query = request.url.params["query"]
            fragment_queries.append(query)
            if query == "Movie":
                return httpx.Response(
                    200,
                    json={
                        "results": [
                            *[
                                {"id": identifier, "title": "No Match"}
                                for identifier in range(1, 6)
                            ],
                            {"id": 6, "title": "Target Movie"},
                        ]
                    },
                )
            return httpx.Response(200, json={"results": []})

        detail_paths.append(request.url.path)
        return httpx.Response(
            200,
            json={"id": 6, "title": "Target Movie", "release_date": "2020-01-01"},
        )

    client = _client(httpx.MockTransport(handle))
    resolver = _resolver(client, image_base_url="https://image.tmdb.org/t/p/w500")

    results = await resolver.resolve(
        _mentions(movies=[MovieMention(title="Target Movie", year=2020)])
    )

    assert fragment_queries == ["Movie", "Target"]
    assert detail_paths == []
    assert results.movies[0].status is ResultStatus.UNRESOLVED
    assert results.movies[0].movie is None
    await resolver.aclose()


async def test_resolver_uses_provider_order_for_fragment_candidates() -> None:
    """Resolve the first qualifying fragment Candidate without score comparison."""
    detail_paths: list[str] = []

    async def handle(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/3/search/movie":
            if "year" in request.url.params:
                return httpx.Response(200, json={"results": []})
            if request.url.params["query"] == "Movie":
                return httpx.Response(
                    200,
                    json={
                        "results": [
                            {"id": 1, "title": "Target Movi"},
                            {"id": 2, "title": "Target Movie"},
                        ]
                    },
                )
            return httpx.Response(200, json={"results": []})

        detail_paths.append(request.url.path)
        return httpx.Response(
            200,
            json={"id": 1, "title": "Target Movie", "release_date": "2020-01-01"},
        )

    client = _client(httpx.MockTransport(handle))
    resolver = _resolver(client, image_base_url="https://image.tmdb.org/t/p/w500")

    results = await resolver.resolve(
        _mentions(movies=[MovieMention(title="Target Movie", year=2020)])
    )

    assert detail_paths == ["/3/movie/1"]
    assert results.movies[0].movie is not None
    assert results.movies[0].movie.tmdb_id == 1
    await resolver.aclose()


@pytest.mark.parametrize("match_source", ["primary", "original", "alternative"])
async def test_resolver_uses_complete_titles_for_fragment_fuzzy_matching(
    match_source: str,
) -> None:
    """Reject a matching fragment unless the complete Candidate title is similar."""
    title = "Margot's Got Money Troubles"
    suffix = "Got Money Troubles"
    prefix = "Margot's Got Money"
    fragment_queries: list[str] = []
    detail_paths: list[str] = []

    async def handle(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/3/search/movie":
            if "year" in request.url.params:
                return httpx.Response(200, json={"results": []})
            query = request.url.params["query"]
            fragment_queries.append(query)
            if query != suffix:
                return httpx.Response(200, json={"results": []})

            full_title = "Margo's Got Money Troubles"
            candidate = (
                {"id": 2, "title": full_title}
                if match_source == "primary"
                else (
                    {"id": 2, "title": "Provider Title", "original_title": full_title}
                    if match_source == "original"
                    else {"id": 2, "title": "Provider Title", "original_title": "Provider"}
                )
            )
            return httpx.Response(
                200,
                json={
                    "results": [
                        {"id": 1, "title": suffix},
                        candidate,
                    ]
                },
            )

        detail_paths.append(request.url.path)
        return httpx.Response(
            200,
            json={
                "id": 2,
                "title": "Margo's Got Money Troubles",
                "release_date": "2020-01-01",
                "alternative_titles": {"titles": [{"title": "Margo's Got Money Troubles"}]},
            },
        )

    client = _client(httpx.MockTransport(handle))
    resolver = _resolver(client, image_base_url="https://image.tmdb.org/t/p/w500")

    results = await resolver.resolve(_mentions(movies=[MovieMention(title=title, year=2020)]))

    expected_resolved = match_source != "alternative"
    assert fragment_queries == ([suffix] if expected_resolved else [suffix, prefix])
    assert detail_paths == (["/3/movie/2"] if expected_resolved else [])
    assert (results.movies[0].status is ResultStatus.RESOLVED) is expected_resolved
    assert (results.movies[0].movie is not None) is expected_resolved
    await resolver.aclose()


@pytest.mark.parametrize("kind", ["movie", "tv"])
@pytest.mark.parametrize("first_detail_date", [None, "", "not-a-date", "2018-01-01"])
async def test_resolver_skips_fragment_candidates_without_acceptable_detail_year(
    kind: str,
    first_detail_date: object,
) -> None:
    """Continue fragment verification after an invalid detailed provider year."""
    detail_paths: list[str] = []

    async def handle(request: httpx.Request) -> httpx.Response:
        is_movie = request.url.path == "/3/search/movie"
        if request.url.path in {"/3/search/movie", "/3/search/tv"}:
            direct_year_parameter = "year" if is_movie else "first_air_date_year"
            if direct_year_parameter in request.url.params:
                return httpx.Response(200, json={"results": []})
            if is_movie:
                return httpx.Response(
                    200,
                    json={
                        "results": [
                            {"id": 1, "title": "Target Movi"},
                            {"id": 2, "title": "Target Movix"},
                        ]
                    },
                )
            return httpx.Response(
                200,
                json={
                    "results": [
                        {"id": 1, "name": "Target Serie"},
                        {"id": 2, "name": "Target Seriesx"},
                    ]
                },
            )

        detail_paths.append(request.url.path)
        identifier = int(request.url.path.rsplit("/", maxsplit=1)[-1])
        if kind == "movie":
            return httpx.Response(
                200,
                json={
                    "id": identifier,
                    "title": "Target Movie",
                    "release_date": (first_detail_date if identifier == 1 else "2021-01-01"),
                },
            )
        return httpx.Response(
            200,
            json={
                "id": identifier,
                "name": "Target Series",
                "first_air_date": (first_detail_date if identifier == 1 else "2021-01-01"),
                "aggregate_credits": {},
                "external_ids": {},
            },
        )

    client = _client(httpx.MockTransport(handle))
    resolver = _resolver(client, image_base_url="https://image.tmdb.org/t/p/w500")

    results = await resolver.resolve(
        _mentions(
            movies=[MovieMention(title="Target Movie", year=2020)] if kind == "movie" else [],
            tv_series=([TVSeriesMention(title="Target Series", year=2020)] if kind == "tv" else []),
        )
    )

    if kind == "movie":
        assert detail_paths == ["/3/movie/1", "/3/movie/2"]
        assert results.movies[0].movie is not None
        assert results.movies[0].movie.year == 2021
    else:
        assert detail_paths == ["/3/tv/1", "/3/tv/2"]
        assert results.tv_series[0].tv_series is not None
        assert results.tv_series[0].tv_series.first_air_year == 2021
    await resolver.aclose()


async def test_resolver_preserves_fragment_result_order_after_reverse_completion() -> None:
    """Retain original per-kind order while fragment details complete in reverse."""
    detail_completion_order: list[str] = []
    detail_delays = {
        "/3/movie/1": 0.04,
        "/3/movie/2": 0.03,
        "/3/tv/3": 0.02,
        "/3/tv/4": 0.01,
    }
    movie_candidates = {
        "Film": (1, "One Fil"),
        "Movie": (2, "Two Movi"),
    }
    tv_candidates = {
        "Series": (3, "Three Serie"),
        "Show": (4, "Four Sho"),
    }

    async def handle(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/3/search/movie":
            if "year" in request.url.params:
                return httpx.Response(200, json={"results": []})
            identifier, title = movie_candidates[request.url.params["query"]]
            return httpx.Response(200, json={"results": [{"id": identifier, "title": title}]})
        if request.url.path == "/3/search/tv":
            if "first_air_date_year" in request.url.params:
                return httpx.Response(200, json={"results": []})
            identifier, name = tv_candidates[request.url.params["query"]]
            return httpx.Response(200, json={"results": [{"id": identifier, "name": name}]})

        await asyncio.sleep(detail_delays[request.url.path])
        detail_completion_order.append(request.url.path)
        identifier = int(request.url.path.rsplit("/", maxsplit=1)[-1])
        if request.url.path.startswith("/3/movie/"):
            return httpx.Response(
                200,
                json={
                    "id": identifier,
                    "title": f"{identifier} Movie",
                    "release_date": "2020-01-01",
                },
            )
        return httpx.Response(
            200,
            json={
                "id": identifier,
                "name": f"{identifier} TV",
                "first_air_date": "2020-01-01",
                "aggregate_credits": {},
                "external_ids": {},
            },
        )

    client = _client(httpx.MockTransport(handle))
    resolver = _resolver(client, image_base_url="https://image.tmdb.org/t/p/w500")
    movie_mentions = [
        MovieMention(title="One Film", year=2020),
        MovieMention(title="Two Movie", year=2020),
    ]
    tv_series_mentions = [
        TVSeriesMention(title="Three Series", year=2020),
        TVSeriesMention(title="Four Show", year=2020),
    ]

    results = await resolver.resolve(_mentions(movie_mentions, tv_series_mentions))

    assert detail_completion_order == ["/3/tv/4", "/3/tv/3", "/3/movie/2", "/3/movie/1"]
    assert [result.movie_mention for result in results.movies] == movie_mentions
    assert [result.tv_series_mention for result in results.tv_series] == tv_series_mentions
    assert [result.movie.tmdb_id for result in results.movies if result.movie] == [1, 2]
    assert [result.tv_series.tmdb_id for result in results.tv_series if result.tv_series] == [3, 4]
    await resolver.aclose()


async def test_resolver_reuses_rejected_direct_fuzzy_details_for_fragment_search() -> None:
    """Avoid reloading a Candidate detail already rejected during direct fuzzy resolution."""
    fragment_queries: list[str] = []
    detail_paths: list[str] = []

    async def handle(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/3/search/movie":
            if "year" in request.url.params:
                return httpx.Response(
                    200,
                    json={"results": [{"id": 1, "title": "Target Movi"}]},
                )
            fragment_queries.append(request.url.params["query"])
            if request.url.params["query"] == "Movie":
                return httpx.Response(
                    200,
                    json={"results": [{"id": 1, "title": "Target Movi"}]},
                )
            return httpx.Response(200, json={"results": []})

        detail_paths.append(request.url.path)
        return httpx.Response(
            200,
            json={"id": 1, "title": "Target Movie", "release_date": "2018-01-01"},
        )

    client = _client(httpx.MockTransport(handle))
    resolver = _resolver(client, image_base_url="https://image.tmdb.org/t/p/w500")

    results = await resolver.resolve(
        _mentions(movies=[MovieMention(title="Target Movie", year=2020)])
    )

    assert fragment_queries == ["Movie", "Target"]
    assert detail_paths == ["/3/movie/1"]
    assert results.movies[0].status is ResultStatus.UNRESOLVED
    assert results.movies[0].movie is None
    await resolver.aclose()


@pytest.mark.parametrize(
    ("kind", "failure", "expected_exception"),
    [
        ("movie", "search_http", EnrichmentError),
        ("movie", "search_timeout", PipelineTimeoutError),
        ("movie", "search_invalid_json", EnrichmentError),
        ("movie", "search_missing_candidate_id", EnrichmentError),
        ("movie", "detail_http", EnrichmentError),
        ("movie", "detail_timeout", PipelineTimeoutError),
        ("movie", "detail_invalid_json", EnrichmentError),
        ("movie", "detail_missing_title", EnrichmentError),
        ("tv", "detail_missing_aggregate_credits", EnrichmentError),
        ("tv", "detail_missing_external_ids", EnrichmentError),
    ],
)
async def test_resolver_maps_fragment_search_and_detail_failures(
    kind: str,
    failure: str,
    expected_exception: type[Exception],
) -> None:
    """Raise the shared extraction error policy for every fragment failure."""
    search_path = f"/3/search/{kind}"
    detail_path = f"/3/{kind}/1"
    direct_year_parameter = "year" if kind == "movie" else "first_air_date_year"

    async def handle(request: httpx.Request) -> httpx.Response:
        if request.url.path == search_path:
            if direct_year_parameter in request.url.params:
                return httpx.Response(200, json={"results": []})
            if failure == "search_http":
                return httpx.Response(503, request=request)
            if failure == "search_timeout":
                raise httpx.ReadTimeout("timed out", request=request)
            if failure == "search_invalid_json":
                return httpx.Response(200, content=b"{")
            if failure == "search_missing_candidate_id":
                return httpx.Response(200, json={"results": [{"title": "Target Movie"}]})
            if kind == "movie":
                return httpx.Response(
                    200,
                    json={"results": [{"id": 1, "title": "Target Movi"}]},
                )
            return httpx.Response(
                200,
                json={"results": [{"id": 1, "name": "Target Serie"}]},
            )

        assert request.url.path == detail_path
        if failure == "detail_http":
            return httpx.Response(503, request=request)
        if failure == "detail_timeout":
            raise httpx.ReadTimeout("timed out", request=request)
        if failure == "detail_invalid_json":
            return httpx.Response(200, content=b"{")
        if kind == "movie":
            payload: dict[str, object] = {
                "id": 1,
                "title": "Target Movie",
                "release_date": "2020-01-01",
            }
            if failure == "detail_missing_title":
                payload.pop("title")
            return httpx.Response(200, json=payload)

        payload = {
            "id": 1,
            "name": "Target Series",
            "first_air_date": "2020-01-01",
            "aggregate_credits": {},
            "external_ids": {},
        }
        if failure == "detail_missing_aggregate_credits":
            payload.pop("aggregate_credits")
        if failure == "detail_missing_external_ids":
            payload.pop("external_ids")
        return httpx.Response(200, json=payload)

    client = _client(httpx.MockTransport(handle))
    resolver = _resolver(client, image_base_url="https://image.tmdb.org/t/p/w500")
    mentions = (
        _mentions(movies=[MovieMention(title="Target Movie", year=2020)])
        if kind == "movie"
        else _mentions(tv_series=[TVSeriesMention(title="Target Series", year=2020)])
    )

    with pytest.raises(expected_exception, match="TMDB candidate resolution"):
        await resolver.resolve(mentions)

    await resolver.aclose()


async def test_resolver_aborts_fragment_resolution_after_sibling_success() -> None:
    """Raise instead of returning a partial result when a fragment request fails."""
    successful_movie_detail_loaded = asyncio.Event()

    async def handle(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/3/search/movie":
            if "year" in request.url.params:
                return httpx.Response(200, json={"results": []})
            return httpx.Response(
                200,
                json={"results": [{"id": 1, "title": "Movie Succes"}]},
            )
        if request.url.path == "/3/search/tv":
            if "first_air_date_year" in request.url.params:
                return httpx.Response(200, json={"results": []})
            await successful_movie_detail_loaded.wait()
            return httpx.Response(503, request=request)
        if request.url.path == "/3/movie/1":
            successful_movie_detail_loaded.set()
            return httpx.Response(
                200,
                json={"id": 1, "title": "Movie Success", "release_date": "2020-01-01"},
            )

        raise AssertionError(f"Unexpected TMDB request: {request.url.path}")

    client = _client(httpx.MockTransport(handle))
    resolver = _resolver(client, image_base_url="https://image.tmdb.org/t/p/w500")

    with pytest.raises(EnrichmentError, match="TMDB candidate resolution"):
        await resolver.resolve(
            _mentions(
                movies=[MovieMention(title="Movie Success", year=2020)],
                tv_series=[TVSeriesMention(title="TV Failure", year=2020)],
            )
        )

    await resolver.aclose()


async def test_resolver_reuses_normalized_movie_and_tv_values_across_resolvers() -> None:
    """Cache normalized Screen Work values without sharing mutable result collections."""
    clock = ManualClock()
    redis = FakeRedis(clock)
    cache = _shared_cache(redis)
    sentinel = "provider-only-sentinel"
    first_requests: list[str] = []

    async def first_handler(request: httpx.Request) -> httpx.Response:
        first_requests.append(request.url.path)
        if request.url.path == "/3/search/movie":
            return httpx.Response(
                200,
                json={
                    "results": [
                        {
                            "id": 11,
                            "title": "Cached Movie",
                            "original_title": "Cached Movie",
                            "release_date": "2020-01-01",
                            "ignored": sentinel,
                        }
                    ],
                    "total_pages": 42,
                },
            )
        if request.url.path == "/3/movie/11":
            return httpx.Response(
                200,
                json={
                    "id": 11,
                    "title": "Cached Movie",
                    "release_date": "2020-01-01",
                    "overview": "Movie description",
                    "poster_path": "/movie.jpg",
                    "imdb_id": " tt0000011 ",
                    "vote_average": 8.2,
                    "credits": {
                        "cast": [{"name": "Movie Cast"}, {"name": "Movie Cast"}],
                        "crew": [{"name": "Movie Director", "job": "Director"}],
                    },
                    "ignored": sentinel,
                },
            )
        if request.url.path == "/3/search/tv":
            return httpx.Response(
                200,
                json={
                    "results": [
                        {
                            "id": 22,
                            "name": "Cached Series",
                            "original_name": "Cached Series",
                            "first_air_date": "2020-01-01",
                            "ignored": sentinel,
                        }
                    ],
                    "total_pages": 42,
                },
            )
        if request.url.path == "/3/tv/22":
            return httpx.Response(
                200,
                json={
                    "id": 22,
                    "name": "Cached Series",
                    "first_air_date": "2020-01-01",
                    "overview": "Series description",
                    "poster_path": "/series.jpg",
                    "vote_average": 7.1,
                    "aggregate_credits": {
                        "cast": [{"name": "Series Cast"}, {"name": "Series Cast"}]
                    },
                    "created_by": [{"name": "Series Creator"}],
                    "external_ids": {"imdb_id": " tt0000022 "},
                    "ignored": sentinel,
                },
            )
        raise AssertionError(f"Unexpected first-resolver request: {request.url.path}")

    first_resolver = _resolver(_client(httpx.MockTransport(first_handler)), cache=cache)
    first_results = await first_resolver.resolve(
        _mentions(
            movies=[MovieMention(title="Cached Movie", year=2020)],
            tv_series=[TVSeriesMention(title="Cached Series", year=2020)],
        )
    )
    first_movie = first_results.movies[0].movie
    first_series = first_results.tv_series[0].tv_series
    assert first_movie is not None
    assert first_series is not None
    first_movie.cast.append("mutated cast")
    first_movie.directors.append("mutated director")
    first_series.cast.append("mutated cast")
    first_series.creators.append("mutated creator")
    await first_resolver.aclose()

    second_requests = 0

    async def second_handler(request: httpx.Request) -> httpx.Response:
        nonlocal second_requests
        second_requests += 1
        raise AssertionError(f"Cache hit unexpectedly requested {request.url.path}")

    second_resolver = _resolver(_client(httpx.MockTransport(second_handler)), cache=cache)
    second_results = await second_resolver.resolve(
        _mentions(
            movies=[MovieMention(title="Cached Movie", year=2020)],
            tv_series=[TVSeriesMention(title="Cached Series", year=2020)],
        )
    )
    second_movie = second_results.movies[0].movie
    second_series = second_results.tv_series[0].tv_series
    assert first_requests.count("/3/search/movie") == 1
    assert first_requests.count("/3/movie/11") == 1
    assert first_requests.count("/3/search/tv") == 1
    assert first_requests.count("/3/tv/22") == 1
    assert second_requests == 0
    assert second_movie is not None
    assert second_series is not None
    assert second_movie.cast == ["Movie Cast", "Movie Cast"]
    assert second_movie.directors == ["Movie Director"]
    assert second_series.cast == ["Series Cast", "Series Cast"]
    assert second_series.creators == ["Series Creator"]
    assert second_movie.cast is not first_movie.cast
    assert second_movie.directors is not first_movie.directors
    assert second_series.cast is not first_series.cast
    assert second_series.creators is not first_series.creators
    assert all(sentinel.encode() not in (redis.raw_value(key) or b"") for key in redis.keys)
    await second_resolver.aclose()
    await cache.aclose()


async def test_resolver_cache_identity_separates_tmdb_operations() -> None:
    """Cache only identical TMDB Search and detail operations."""
    clock = ManualClock()
    redis = FakeRedis(clock)
    cache = _shared_cache(redis)
    requests: list[tuple[str, dict[str, str]]] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        params = dict(request.url.params)
        requests.append((request.url.path, params))
        query = params.get("query")
        if request.url.path == "/3/search/movie":
            year = int(params["year"])
            if query == "Second":
                return httpx.Response(
                    200,
                    json={
                        "results": [
                            {
                                "id": 2,
                                "title": "Second",
                                "original_title": "Second",
                                "release_date": f"{year}-01-01",
                            }
                        ]
                    },
                )
            if query == "Alt":
                return httpx.Response(
                    200,
                    json={
                        "results": [
                            {
                                "id": 1,
                                "title": "Different",
                                "original_title": "Different",
                                "release_date": f"{year}-01-01",
                            }
                        ]
                    },
                )
            if query == "Exact" and year < 2000:
                return httpx.Response(
                    200,
                    json={
                        "results": [
                            {
                                "id": 3,
                                "title": "Exact",
                                "original_title": "Exact",
                                "release_date": "1990-01-01",
                            }
                        ]
                    },
                )
            return httpx.Response(
                200,
                json={
                    "results": [
                        {
                            "id": 1,
                            "title": "Exact",
                            "original_title": "Exact",
                            "release_date": f"{year}-01-01",
                        }
                    ]
                },
            )
        if request.url.path == "/3/search/tv":
            tv_year = params["first_air_date_year"]
            return httpx.Response(
                200,
                json={
                    "results": [
                        {
                            "id": 1,
                            "name": "Exact",
                            "original_name": "Exact",
                            "first_air_date": f"{tv_year}-01-01",
                        }
                    ]
                },
            )
        if request.url.path.startswith("/3/movie/"):
            tmdb_id = int(request.url.path.rsplit("/", maxsplit=1)[1])
            return httpx.Response(
                200,
                json={
                    "id": tmdb_id,
                    "title": "Different"
                    if params["append_to_response"].endswith("alternative_titles")
                    else "Exact",
                    "release_date": "1999-01-01" if tmdb_id == 3 else "2020-01-01",
                    "poster_path": "/poster.jpg",
                    "alternative_titles": {"titles": [{"title": "Alt"}]},
                    "credits": {},
                },
            )
        if request.url.path == "/3/tv/1":
            return httpx.Response(
                200,
                json={
                    "id": 1,
                    "name": "Exact",
                    "first_air_date": "2020-01-01",
                    "poster_path": "/series.jpg",
                    "aggregate_credits": {},
                    "external_ids": {},
                },
            )
        raise AssertionError(f"Unexpected cache-identity request: {request.url.path}")

    async def resolve(
        mentions: ScreenWorkMentions,
        *,
        image_base_url: str = "https://image.tmdb.org/t/p/w500",
    ) -> ScreenWorkResults:
        resolver = _resolver(
            _client(httpx.MockTransport(handler)),
            cache=cache,
            image_base_url=image_base_url,
        )
        try:
            return await resolver.resolve(mentions)
        finally:
            await resolver.aclose()

    exact_mentions = _mentions(movies=[MovieMention(title="Exact", year=2020)])
    await resolve(exact_mentions)
    assert [path for path, _ in requests] == ["/3/search/movie", "/3/movie/1"]
    requests.clear()

    await resolve(exact_mentions)
    assert requests == []

    await resolve(_mentions(movies=[MovieMention(title="Exact ", year=2020)]))
    assert [path for path, _ in requests] == ["/3/search/movie"]
    requests.clear()

    await resolve(_mentions(movies=[MovieMention(title="Exact", year=2021)]))
    assert [path for path, _ in requests] == ["/3/search/movie"]
    requests.clear()

    await resolve(_mentions(tv_series=[TVSeriesMention(title="Exact", year=2020)]))
    assert [path for path, _ in requests] == ["/3/search/tv", "/3/tv/1"]
    requests.clear()

    await resolve(_mentions(movies=[MovieMention(title="Second", year=2020)]))
    assert [path for path, _ in requests] == ["/3/search/movie", "/3/movie/2"]
    requests.clear()

    await resolve(_mentions(movies=[MovieMention(title="Alt", year=2020)]))
    assert [path for path, _ in requests] == ["/3/search/movie", "/3/movie/1"]
    assert requests[1][1]["append_to_response"] == "credits,alternative_titles"
    requests.clear()

    image_base_results = await resolve(
        exact_mentions,
        image_base_url="https://images.example.invalid/t/p/original",
    )
    assert [path for path, _ in requests] == ["/3/movie/1"]
    assert image_base_results.movies[0].movie is not None
    assert (
        image_base_results.movies[0].movie.poster_url
        == "https://images.example.invalid/t/p/original/poster.jpg"
    )
    requests.clear()

    await resolve(_mentions(movies=[MovieMention(title="Exact", year=1990)]))
    assert any(path == "/3/movie/3" for path, _ in requests)
    assert any(
        params.get("append_to_response") == "credits"
        for path, params in requests
        if path == "/3/movie/3"
    )
    requests.clear()

    fuzzy_results = await resolve(_mentions(movies=[MovieMention(title="Exact", year=2000)]))
    assert fuzzy_results.movies[0].status is ResultStatus.RESOLVED
    assert any(path == "/3/movie/3" for path, _ in requests)
    assert any(
        params.get("append_to_response") == "credits"
        for path, params in requests
        if path == "/3/movie/3"
    )
    await cache.aclose()


async def test_resolver_cache_expires_positive_searches_at_the_ttl_boundary() -> None:
    """Reload positive Search operations exactly when their cache TTL expires."""
    clock = ManualClock()
    redis = FakeRedis(clock)
    cache = _shared_cache(redis)
    search_requests = 0
    detail_requests = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal detail_requests, search_requests
        if request.url.path == "/3/search/movie":
            search_requests += 1
            return httpx.Response(
                200,
                json={
                    "results": [
                        {
                            "id": 1,
                            "title": "TTL Movie",
                            "original_title": "TTL Movie",
                            "release_date": "2020-01-01",
                        }
                    ]
                },
            )
        detail_requests += 1
        return httpx.Response(
            200,
            json={"id": 1, "title": "TTL Movie", "release_date": "2020-01-01"},
        )

    resolver = _resolver(_client(httpx.MockTransport(handler)), cache=cache)
    mentions = _mentions(movies=[MovieMention(title="TTL Movie", year=2020)])
    await resolver.resolve(mentions)
    clock.advance(21_599.999)
    await resolver.resolve(mentions)
    assert (search_requests, detail_requests) == (1, 1)
    clock.advance(0.001)
    await resolver.resolve(mentions)
    assert (search_requests, detail_requests) == (2, 1)
    await resolver.aclose()
    await cache.aclose()


async def test_resolver_cache_expires_empty_searches_at_the_ttl_boundary() -> None:
    """Reload empty Search operations exactly when their shorter cache TTL expires."""
    clock = ManualClock()
    redis = FakeRedis(clock)
    cache = _shared_cache(redis)
    search_requests = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal search_requests
        search_requests += 1
        return httpx.Response(200, json={"results": []})

    resolver = _resolver(_client(httpx.MockTransport(handler)), cache=cache)
    mentions = _mentions(movies=[MovieMention(title="Missing", year=2020)])
    await resolver.resolve(mentions)
    clock.advance(899.999)
    await resolver.resolve(mentions)
    assert search_requests == 3
    clock.advance(0.001)
    await resolver.resolve(mentions)
    assert search_requests == 6
    await resolver.aclose()
    await cache.aclose()


async def test_resolver_cache_expires_details_without_reloading_fresh_searches() -> None:
    """Reload cached details at their boundary while a freshly loaded Search remains valid."""
    clock = ManualClock()
    redis = FakeRedis(clock)
    cache = _shared_cache(redis)
    search_requests = 0
    detail_requests = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal detail_requests, search_requests
        if request.url.path == "/3/search/movie":
            search_requests += 1
            return httpx.Response(
                200,
                json={
                    "results": [
                        {
                            "id": 1,
                            "title": "Detail TTL Movie",
                            "original_title": "Detail TTL Movie",
                            "release_date": "2020-01-01",
                        }
                    ]
                },
            )
        detail_requests += 1
        return httpx.Response(
            200,
            json={"id": 1, "title": "Detail TTL Movie", "release_date": "2020-01-01"},
        )

    resolver = _resolver(_client(httpx.MockTransport(handler)), cache=cache)
    mentions = _mentions(movies=[MovieMention(title="Detail TTL Movie", year=2020)])
    await resolver.resolve(mentions)
    clock.advance(86_399.999)
    await resolver.resolve(mentions)
    assert (search_requests, detail_requests) == (2, 1)
    clock.advance(0.001)
    await resolver.resolve(mentions)
    assert (search_requests, detail_requests) == (2, 2)
    await resolver.aclose()
    await cache.aclose()


@pytest.mark.parametrize("cache_failure", ["read", "ownership_write"])
async def test_resolver_fails_open_when_tmdb_cache_commands_fail(
    cache_failure: str,
) -> None:
    """Resolve valid TMDB data when one cache command is unavailable."""
    clock = ManualClock()
    redis = FakeRedis(clock)
    redis.fail_operations.add(cache_failure)
    cache = _shared_cache(redis)

    async def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/3/search/movie":
            return httpx.Response(
                200,
                json={
                    "results": [
                        {
                            "id": 1,
                            "title": "Cache Failure Movie",
                            "original_title": "Cache Failure Movie",
                            "release_date": "2020-01-01",
                        }
                    ]
                },
            )
        return httpx.Response(
            200,
            json={
                "id": 1,
                "title": "Cache Failure Movie",
                "release_date": "2020-01-01",
            },
        )

    resolver = _resolver(_client(httpx.MockTransport(handler)), cache=cache)
    results = await resolver.resolve(
        _mentions(movies=[MovieMention(title="Cache Failure Movie", year=2020)])
    )
    assert results.movies[0].status is ResultStatus.RESOLVED
    await resolver.aclose()
    await cache.aclose()


@pytest.mark.parametrize(
    ("failure_kind", "expected_exception"),
    [
        ("http_429", RetryableEnrichmentError),
        ("http_5xx", RetryableEnrichmentError),
        ("timeout", PipelineTimeoutError),
        ("malformed_json", EnrichmentError),
        ("provider_validation", EnrichmentError),
        ("required_detail", EnrichmentError),
    ],
)
async def test_resolver_never_caches_failed_tmdb_operations(
    failure_kind: str,
    expected_exception: type[Exception],
) -> None:
    """Retry a failed TMDB operation until a valid normalized value succeeds."""
    clock = ManualClock()
    redis = FakeRedis(clock)
    cache = _shared_cache(redis)
    failure_pending = True
    provider_requests = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal failure_pending, provider_requests
        provider_requests += 1
        if request.url.path == "/3/search/movie":
            if failure_pending and failure_kind != "required_detail":
                failure_pending = False
                if failure_kind == "http_429":
                    return httpx.Response(429, request=request)
                if failure_kind == "http_5xx":
                    return httpx.Response(503, request=request)
                if failure_kind == "timeout":
                    raise httpx.ReadTimeout("TMDB timeout", request=request)
                if failure_kind == "malformed_json":
                    return httpx.Response(200, content=b"{", request=request)
                return httpx.Response(
                    200,
                    json={
                        "results": [
                            {
                                "title": "Failure Movie",
                                "original_title": "Failure Movie",
                                "release_date": "2020-01-01",
                            }
                        ]
                    },
                )
            return httpx.Response(
                200,
                json={
                    "results": [
                        {
                            "id": 1,
                            "title": "Failure Movie",
                            "original_title": "Failure Movie",
                            "release_date": "2020-01-01",
                        }
                    ]
                },
            )
        if failure_pending:
            failure_pending = False
            return httpx.Response(
                200,
                json={"id": 1, "title": "Failure Movie"},
            )
        return httpx.Response(
            200,
            json={"id": 1, "title": "Failure Movie", "release_date": "2020-01-01"},
        )

    resolver = _resolver(_client(httpx.MockTransport(handler)), cache=cache)
    mentions = _mentions(movies=[MovieMention(title="Failure Movie", year=2020)])
    with pytest.raises(expected_exception, match="TMDB candidate resolution"):
        await resolver.resolve(mentions)
    failed_request_count = provider_requests

    recovered_results = await resolver.resolve(mentions)
    assert recovered_results.movies[0].status is ResultStatus.RESOLVED
    assert provider_requests > failed_request_count
    recovered_request_count = provider_requests

    cached_results = await resolver.resolve(mentions)
    assert cached_results.movies[0].status is ResultStatus.RESOLVED
    assert provider_requests == recovered_request_count
    await resolver.aclose()
    await cache.aclose()


async def test_resolver_heals_strictly_invalid_cached_tmdb_detail() -> None:
    """Reload and replace a normalized TMDB detail cache payload with invalid fields."""
    clock = ManualClock()
    redis = FakeRedis(clock)
    cache = _shared_cache(redis)
    detail_requests = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal detail_requests
        if request.url.path == "/3/search/movie":
            return httpx.Response(
                200,
                json={
                    "results": [
                        {
                            "id": 1,
                            "title": "Corrupt Movie",
                            "original_title": "Corrupt Movie",
                            "release_date": "2020-01-01",
                        }
                    ]
                },
            )
        detail_requests += 1
        return httpx.Response(
            200,
            json={"id": 1, "title": "Corrupt Movie", "release_date": "2020-01-01"},
        )

    resolver = _resolver(_client(httpx.MockTransport(handler)), cache=cache)
    mentions = _mentions(movies=[MovieMention(title="Corrupt Movie", year=2020)])
    await resolver.resolve(mentions)
    detail_key = next(
        key
        for key in redis.keys
        if json.loads(redis.raw_value(key) or b"{}").get("value_version") == "movie-detail-v1"
    )
    corrupt_envelope = json.loads(redis.raw_value(detail_key) or b"{}")
    corrupt_envelope["value"]["tmdb_id"] = "not-an-integer"
    await redis.put_raw(
        detail_key,
        json.dumps(corrupt_envelope, separators=(",", ":")).encode(),
        ex=86_400,
    )

    results = await resolver.resolve(mentions)
    assert results.movies[0].status is ResultStatus.RESOLVED
    assert detail_requests == 2
    healed_payload = redis.raw_value(detail_key)
    assert healed_payload is not None
    assert b"not-an-integer" not in healed_payload
    await resolver.aclose()
    await cache.aclose()
