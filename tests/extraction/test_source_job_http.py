"""HTTP contracts for durable Source Extraction Job execution."""

from collections.abc import Callable, Iterator, Sequence
from typing import cast

import pytest
from fastapi import FastAPI
from httpx import AsyncClient

from reelio.extraction.market import SpotifyMarket
from reelio.extraction.pipeline import ExtractionPipeline, ExtractionPipelineProtocol
from reelio.extraction.schemas import ExtractResponse
from reelio.extraction.services.interpretation.config import (
    InterpretationConfig,
    LLMProvider,
)
from reelio.extraction.services.interpretation.types import LLMMessage
from reelio.extraction.types import (
    ArtistCredit,
    AuthorCredit,
    BookEdition,
    BookMention,
    BookMentions,
    BookResult,
    BookResults,
    EnrichedAuthorCredit,
    EnrichedBookWork,
    EnrichedMovie,
    EnrichedMusicRelease,
    EnrichedTrack,
    EnrichedTVSeries,
    ExtractionMentions,
    ExtractionResults,
    MovieMention,
    MovieResult,
    MusicMentions,
    MusicReleaseMention,
    MusicReleaseResult,
    MusicResults,
    PipelineResult,
    Platform,
    ResultStatus,
    ScreenWorkMentions,
    ScreenWorkResults,
    Source,
    TrackMention,
    TrackResult,
    Transcript,
    TranscriptMethod,
    TranscriptPipelineResult,
    TVSeriesMention,
    TVSeriesResult,
)
from reelio.main import app
from tests.extraction.fakes import (
    FakeInterpretationService as _FakeInterpretationService,
)
from tests.extraction.fakes import FakeResultAggregator as _FakeResultAggregator
from tests.extraction.job_harness import ExtractionJobHarness

_INSTALLED_HARNESSES: list[ExtractionJobHarness] = []


@pytest.fixture(autouse=True)
def clear_dependency_overrides() -> Iterator[None]:
    """Clear Source Job harnesses before and after every extraction test."""
    app.dependency_overrides.clear()
    yield
    for harness in _INSTALLED_HARNESSES:
        harness.detach()
    _INSTALLED_HARNESSES.clear()
    app.dependency_overrides.clear()


_VIDEO_ID = "dQw4w9WgXcQ"
_CANONICAL_URL = f"https://www.youtube.com/watch?v={_VIDEO_ID}"
_DEFAULT_MARKET = SpotifyMarket("US")


class _RecordingSourceTranscriptProvider:
    def __init__(self) -> None:
        self.calls: list[str] = []

    async def acquire(self, submitted_url: str) -> tuple[Source, Transcript]:
        self.calls.append(submitted_url)
        raise AssertionError("submitted transcripts must not acquire a Source or Transcript")

    async def aclose(self) -> None:
        """Satisfy the Source-and-Transcript provider lifecycle."""


class _StaticSourceTranscriptProvider:
    def __init__(self, source: Source, transcript: Transcript) -> None:
        self._source = source
        self._transcript = transcript
        self.calls: list[str] = []

    async def acquire(self, submitted_url: str) -> tuple[Source, Transcript]:
        self.calls.append(submitted_url)
        return self._source, self._transcript

    async def aclose(self) -> None:
        """Satisfy the Source-and-Transcript provider lifecycle."""


class _RecordingLLMProvider:
    def __init__(self, response: str) -> None:
        self.response = response
        self.calls: list[tuple[LLMMessage, ...]] = []
        self.closed = False
        self.provider_name = LLMProvider.DEEPSEEK
        self.model_name = "recording-model"

    async def complete(self, messages: Sequence[LLMMessage]) -> str:
        self.calls.append(tuple(messages))
        return self.response

    async def aclose(self) -> None:
        self.closed = True


def _interpretation_settings(**values: object) -> InterpretationConfig:
    settings_type = cast(Callable[..., InterpretationConfig], InterpretationConfig)
    return settings_type(_env_file=None, **values)


def _enriched_movie(movie_mention: MovieMention) -> EnrichedMovie:
    return EnrichedMovie(
        title=movie_mention.title,
        year=movie_mention.year,
        cast=[
            "Timothée Chalamet",
            "Rebecca Ferguson",
            "Oscar Isaac",
            "Josh Brolin",
            "Stellan Skarsgård",
        ],
        directors=["Denis Villeneuve"],
        description="Paul Atreides faces his destiny on Arrakis.",
        poster_url="https://image.tmdb.org/t/p/w500/dune.jpg",
        tmdb_id=438631,
        tmdb_url="https://www.themoviedb.org/movie/438631",
        imdb_id="tt1160419",
        imdb_url="https://www.imdb.com/title/tt1160419/",
        tmdb_score=7.8,
    )


def _enriched_book(book_mention: BookMention) -> EnrichedBookWork:
    return EnrichedBookWork(
        title=book_mention.title,
        authors=[
            EnrichedAuthorCredit(
                open_library_author_id="OL21594A",
                name=author_credit.name,
                open_library_url="https://openlibrary.org/authors/OL21594A",
            )
            for author_credit in book_mention.authors
        ],
        open_library_work_id="OL66554W",
        open_library_url="https://openlibrary.org/works/OL66554W",
        edition=BookEdition(
            title="Pride and Prejudice: A Collector's Edition",
            publication_year=1813,
            publishers=["T. Egerton", " T. Egerton "],
            isbn_10=["0141439513", "not-an-isbn"],
            isbn_13=["9780141439518", "9780141439518"],
            open_library_edition_id="OL12345M",
            open_library_url="https://openlibrary.org/books/OL12345M",
            cover_url="https://covers.openlibrary.org/b/id/12345-L.jpg",
        ),
        cover_url="https://covers.openlibrary.org/b/id/67890-L.jpg",
        cover_edition_id="OL67890M",
    )


def _enriched_tv_series(tv_series_mention: TVSeriesMention) -> EnrichedTVSeries:
    return EnrichedTVSeries(
        title=tv_series_mention.title,
        first_air_year=tv_series_mention.year,
        last_air_year=None,
        cast=["Pedro Pascal", "Bella Ramsey"],
        creators=["Craig Mazin", "Neil Druckmann"],
        description="A smuggler escorts a teenager across a ruined America.",
        poster_url="https://image.tmdb.org/t/p/w500/the-last-of-us.jpg",
        tmdb_id=100088,
        tmdb_url="https://www.themoviedb.org/tv/100088",
        imdb_id="tt3581920",
        imdb_url="https://www.imdb.com/title/tt3581920/",
        tmdb_score=8.6,
    )


def _enriched_track(track_mention: TrackMention) -> EnrichedTrack:
    music_release = EnrichedMusicRelease(
        release_title="Discovery",
        artists=[
            ArtistCredit(
                spotify_artist_id="4tZwfgrHOc3mvqYlEYSvVi",
                name=track_mention.artists[0],
            )
        ],
        release_date="2001-02-26",
        album_type="album",
        spotify_album_id="track-album",
        spotify_url="https://open.spotify.com/album/track-album",
        cover_url="https://i.scdn.co/image/track-cover",
    )
    return EnrichedTrack(
        track_title=track_mention.track_title,
        artists=[
            ArtistCredit(
                spotify_artist_id="4tZwfgrHOc3mvqYlEYSvVi",
                name=track_mention.artists[0],
            )
        ],
        spotify_track_id="0DiWol3AO6WpXZgp0goxAV",
        spotify_url="https://open.spotify.com/track/0DiWol3AO6WpXZgp0goxAV",
        music_release=music_release,
        cover_url=music_release.cover_url,
    )


def _enriched_music_release(
    music_release_mention: MusicReleaseMention,
) -> EnrichedMusicRelease:
    return EnrichedMusicRelease(
        release_title=music_release_mention.release_title,
        artists=[
            ArtistCredit(
                spotify_artist_id="4tZwfgrHOc3mvqYlEYSvVi",
                name=music_release_mention.artists[0],
            )
        ],
        release_date="2001-02-26",
        album_type="album",
        spotify_album_id="direct-album",
        spotify_url="https://open.spotify.com/album/direct-album",
        cover_url="https://i.scdn.co/image/direct-cover",
    )


def _pipeline(
    source_transcript_provider: _StaticSourceTranscriptProvider,
    mentions: ScreenWorkMentions | None = None,
    results: ScreenWorkResults | None = None,
    music_mentions: MusicMentions | None = None,
    music_results: MusicResults | None = None,
    book_mentions: BookMentions | None = None,
    book_results: BookResults | None = None,
) -> ExtractionPipeline:
    movie_mention = MovieMention(title="Dune: Part One", year=2021)
    interpreted_screen_works = (
        mentions
        if mentions is not None
        else ScreenWorkMentions(movies=[movie_mention], tv_series=[])
    )
    screen_work_results = (
        results
        if results is not None
        else ScreenWorkResults(
            movies=[
                MovieResult(
                    status=ResultStatus.RESOLVED,
                    movie_mention=interpreted_movie_mention,
                    movie=_enriched_movie(interpreted_movie_mention),
                )
                for interpreted_movie_mention in interpreted_screen_works.movies
            ],
            tv_series=[
                TVSeriesResult(
                    status=ResultStatus.UNRESOLVED,
                    tv_series_mention=interpreted_tv_series_mention,
                    tv_series=None,
                )
                for interpreted_tv_series_mention in interpreted_screen_works.tv_series
            ],
        )
    )
    interpreted_music = (
        music_mentions
        if music_mentions is not None
        else MusicMentions(tracks=[], music_releases=[])
    )
    resolved_music = (
        music_results
        if music_results is not None
        else MusicResults(
            tracks=[
                TrackResult(
                    status=ResultStatus.UNRESOLVED,
                    track_mention=track_mention,
                    track=None,
                )
                for track_mention in interpreted_music.tracks
            ],
            music_releases=[
                MusicReleaseResult(
                    status=ResultStatus.UNRESOLVED,
                    music_release_mention=music_release_mention,
                    music_release=None,
                )
                for music_release_mention in interpreted_music.music_releases
            ],
        )
    )
    interpreted_books = book_mentions if book_mentions is not None else BookMentions(books=[])
    resolved_books = (
        book_results
        if book_results is not None
        else BookResults(
            books=[
                BookResult(
                    status=ResultStatus.UNRESOLVED,
                    book_mention=book_mention,
                    book=None,
                )
                for book_mention in interpreted_books.books
            ]
        )
    )

    return ExtractionPipeline(
        source_transcript_provider=source_transcript_provider,
        interpretation_service=_FakeInterpretationService(
            ExtractionMentions(
                screen_works=interpreted_screen_works,
                music=interpreted_music,
                books=interpreted_books,
            )
        ),
        result_aggregator=_FakeResultAggregator(
            ExtractionResults(
                screen_works=screen_work_results,
                music=resolved_music,
                books=resolved_books,
            )
        ),
    )


def _install_pipeline(
    application: FastAPI,
    pipeline: ExtractionPipelineProtocol,
) -> ExtractionJobHarness:
    harness = ExtractionJobHarness(pipeline, application=application)
    _INSTALLED_HARNESSES.append(harness)
    return harness


async def test_extract_returns_resolved_and_unresolved_screen_work_and_music_results(
    client: AsyncClient,
) -> None:
    """Return grouped results and their complete resolution statistics."""
    source_transcript_provider = _StaticSourceTranscriptProvider(
        Source(
            platform=Platform.YOUTUBE,
            video_id=_VIDEO_ID,
            url=_CANONICAL_URL,
            title="Router test video",
            description="A complete router test description.",
            channel="Router test channel",
            duration_seconds=43,
        ),
        Transcript(
            text="Router caption text.",
            language="en-GB",
            method=TranscriptMethod.YOUTUBE_CAPTIONS,
        ),
    )
    resolved_movie_mention = MovieMention(title="Dune: Part One", year=2021)
    unresolved_movie_mention = MovieMention(title="Unknown Movie", year=2024)
    resolved_tv_series_mention = TVSeriesMention(title="The Last of Us", year=2023)
    unresolved_tv_series_mention = TVSeriesMention(title="Unknown TV Series", year=2024)
    mentions = ScreenWorkMentions(
        movies=[resolved_movie_mention, unresolved_movie_mention],
        tv_series=[resolved_tv_series_mention, unresolved_tv_series_mention],
    )
    results = ScreenWorkResults(
        movies=[
            MovieResult(
                status=ResultStatus.RESOLVED,
                movie_mention=resolved_movie_mention,
                movie=_enriched_movie(resolved_movie_mention),
            ),
            MovieResult(
                status=ResultStatus.UNRESOLVED,
                movie_mention=unresolved_movie_mention,
                movie=None,
            ),
        ],
        tv_series=[
            TVSeriesResult(
                status=ResultStatus.RESOLVED,
                tv_series_mention=resolved_tv_series_mention,
                tv_series=_enriched_tv_series(resolved_tv_series_mention),
            ),
            TVSeriesResult(
                status=ResultStatus.UNRESOLVED,
                tv_series_mention=unresolved_tv_series_mention,
                tv_series=None,
            ),
        ],
    )
    resolved_track_mention = TrackMention(
        track_title="One More Time",
        artists=["Daft Punk"],
        release_title="Discovery",
        release_year=2001,
    )
    unresolved_track_mention = TrackMention(
        track_title="Unknown Track",
        artists=["Unknown Artist"],
        release_title=None,
        release_year=None,
    )
    resolved_music_release_mention = MusicReleaseMention(
        release_title="Discovery",
        artists=["Daft Punk"],
        release_year=2001,
    )
    unresolved_music_release_mention = MusicReleaseMention(
        release_title="Unknown Album",
        artists=["Unknown Artist"],
        release_year=None,
    )
    music_mentions = MusicMentions(
        tracks=[resolved_track_mention, unresolved_track_mention],
        music_releases=[
            resolved_music_release_mention,
            unresolved_music_release_mention,
        ],
    )
    music_results = MusicResults(
        tracks=[
            TrackResult(
                status=ResultStatus.RESOLVED,
                track_mention=resolved_track_mention,
                track=_enriched_track(resolved_track_mention),
            ),
            TrackResult(
                status=ResultStatus.UNRESOLVED,
                track_mention=unresolved_track_mention,
                track=None,
            ),
        ],
        music_releases=[
            MusicReleaseResult(
                status=ResultStatus.RESOLVED,
                music_release_mention=resolved_music_release_mention,
                music_release=_enriched_music_release(resolved_music_release_mention),
            ),
            MusicReleaseResult(
                status=ResultStatus.UNRESOLVED,
                music_release_mention=unresolved_music_release_mention,
                music_release=None,
            ),
        ],
    )
    resolved_book_mention = BookMention(
        title="Pride and Prejudice",
        authors=[AuthorCredit(name="Jane Austen")],
    )
    unresolved_book_mention = BookMention(
        title="Unknown Book",
        authors=[AuthorCredit(name="Unknown Author")],
    )
    interpreted_books = BookMentions(books=[resolved_book_mention, unresolved_book_mention])
    resolved_books = BookResults(
        books=[
            BookResult(
                status=ResultStatus.RESOLVED,
                book_mention=resolved_book_mention,
                book=_enriched_book(resolved_book_mention),
            ),
            BookResult(
                status=ResultStatus.UNRESOLVED,
                book_mention=unresolved_book_mention,
                book=None,
            ),
        ]
    )
    pipeline = _pipeline(
        source_transcript_provider,
        mentions,
        results,
        music_mentions=music_mentions,
        music_results=music_results,
        book_mentions=interpreted_books,
        book_results=resolved_books,
    )
    harness = _install_pipeline(app, pipeline)

    response = await harness.run_source(client, _CANONICAL_URL)

    assert response.status_code == 200
    terminal_job = response.json()
    assert terminal_job["status"] == "succeeded"
    payload = ExtractResponse.model_validate(terminal_job["result"])
    assert payload.source.platform == "youtube"
    assert payload.source.video_id == _VIDEO_ID
    assert payload.source.url == _CANONICAL_URL
    assert payload.source.title == "Router test video"
    assert payload.source.description == "A complete router test description."
    assert payload.source.channel == "Router test channel"
    assert payload.source.duration_seconds == 43
    assert source_transcript_provider.calls == [_CANONICAL_URL]
    assert payload.transcript.language == "en-GB"
    assert payload.transcript.method == "youtube_captions"
    assert payload.transcript.text == "Router caption text."

    raw_response = terminal_job["result"]
    assert list(raw_response) == ["market", "source", "transcript", "statistics", "results"]
    raw_statistics = raw_response["statistics"]
    assert raw_statistics == {
        "movies": {"n_mentions": 2, "n_resolved": 1, "n_unresolved": 1},
        "tv_series": {"n_mentions": 2, "n_resolved": 1, "n_unresolved": 1},
        "tracks": {"n_mentions": 2, "n_resolved": 1, "n_unresolved": 1},
        "music_releases": {"n_mentions": 2, "n_resolved": 1, "n_unresolved": 1},
        "books": {"n_mentions": 2, "n_resolved": 1, "n_unresolved": 1},
    }
    raw_results = raw_response["results"]
    assert [item["status"] for item in raw_results["movies"]] == ["resolved", "unresolved"]
    assert [item["status"] for item in raw_results["tv_series"]] == ["resolved", "unresolved"]
    assert [item["status"] for item in raw_results["tracks"]] == ["resolved", "unresolved"]
    assert [item["status"] for item in raw_results["music_releases"]] == [
        "resolved",
        "unresolved",
    ]
    assert [item["status"] for item in raw_results["books"]] == ["resolved", "unresolved"]
    assert raw_results["movies"][1]["movie"] is None
    assert "movie" in raw_results["movies"][1]
    assert raw_results["tv_series"][1]["tv_series"] is None
    assert "tv_series" in raw_results["tv_series"][1]
    assert raw_results["tracks"][1]["track"] is None
    assert "track" in raw_results["tracks"][1]
    assert raw_results["music_releases"][1]["music_release"] is None
    assert "music_release" in raw_results["music_releases"][1]
    assert raw_results["books"][1]["book"] is None
    assert "book" in raw_results["books"][1]
    assert set(raw_results["tracks"][0]["track"]) == {
        "track_title",
        "artists",
        "spotify_track_id",
        "spotify_url",
        "music_release",
        "cover_url",
    }
    assert set(raw_results["tracks"][0]["track"]["music_release"]) == {
        "release_title",
        "artists",
        "release_date",
        "album_type",
        "spotify_album_id",
        "spotify_url",
        "cover_url",
    }
    assert raw_results["tracks"][0]["track"]["cover_url"] == ("https://i.scdn.co/image/track-cover")
    assert raw_results["music_releases"][0]["music_release_mention"] == {
        "release_title": "Discovery",
        "artists": ["Daft Punk"],
        "release_year": 2001,
    }
    assert set(raw_results["music_releases"][0]["music_release"]) == {
        "release_title",
        "artists",
        "release_date",
        "album_type",
        "spotify_album_id",
        "spotify_url",
        "cover_url",
    }
    assert set(raw_results["tv_series"][0]["tv_series"]) == {
        "title",
        "first_air_year",
        "last_air_year",
        "cast",
        "creators",
        "description",
        "poster_url",
        "tmdb_id",
        "tmdb_url",
        "imdb_id",
        "imdb_url",
        "tmdb_score",
    }
    assert set(raw_results["books"][0]["book"]) == {
        "title",
        "authors",
        "open_library_work_id",
        "open_library_url",
        "edition",
        "cover_url",
        "cover_edition_id",
    }

    resolved_movie = payload.results.movies[0]
    assert resolved_movie.status is ResultStatus.RESOLVED
    assert resolved_movie.movie_mention.title == resolved_movie_mention.title
    assert resolved_movie.movie_mention.year == resolved_movie_mention.year
    assert resolved_movie.movie is not None
    assert resolved_movie.movie.tmdb_id == 438631
    assert resolved_movie.movie.cast == [
        "Timothée Chalamet",
        "Rebecca Ferguson",
        "Oscar Isaac",
        "Josh Brolin",
        "Stellan Skarsgård",
    ]
    assert resolved_movie.movie.directors == ["Denis Villeneuve"]
    assert payload.results.movies[1].movie is None

    resolved_tv_series = payload.results.tv_series[0]
    assert resolved_tv_series.status is ResultStatus.RESOLVED
    assert resolved_tv_series.tv_series_mention.title == resolved_tv_series_mention.title
    assert resolved_tv_series.tv_series_mention.year == resolved_tv_series_mention.year
    assert resolved_tv_series.tv_series is not None
    assert resolved_tv_series.tv_series.title == "The Last of Us"
    assert resolved_tv_series.tv_series.first_air_year == 2023
    assert resolved_tv_series.tv_series.last_air_year is None
    assert resolved_tv_series.tv_series.cast == ["Pedro Pascal", "Bella Ramsey"]
    assert resolved_tv_series.tv_series.creators == ["Craig Mazin", "Neil Druckmann"]
    assert (
        resolved_tv_series.tv_series.description
        == "A smuggler escorts a teenager across a ruined America."
    )
    assert (
        resolved_tv_series.tv_series.poster_url
        == "https://image.tmdb.org/t/p/w500/the-last-of-us.jpg"
    )
    assert resolved_tv_series.tv_series.tmdb_id == 100088
    assert resolved_tv_series.tv_series.tmdb_url == "https://www.themoviedb.org/tv/100088"
    assert resolved_tv_series.tv_series.imdb_id == "tt3581920"
    assert resolved_tv_series.tv_series.imdb_url == "https://www.imdb.com/title/tt3581920/"
    assert resolved_tv_series.tv_series.tmdb_score == 8.6
    assert payload.results.tv_series[1].tv_series is None
    resolved_track = payload.results.tracks[0]
    assert resolved_track.status is ResultStatus.RESOLVED
    assert resolved_track.track_mention.track_title == resolved_track_mention.track_title
    assert resolved_track.track_mention.artists == resolved_track_mention.artists
    assert resolved_track.track_mention.release_title == resolved_track_mention.release_title
    assert resolved_track.track_mention.release_year == resolved_track_mention.release_year
    assert resolved_track.track is not None
    assert resolved_track.track.track_title == "One More Time"
    assert resolved_track.track.artists[0].spotify_artist_id == "4tZwfgrHOc3mvqYlEYSvVi"
    assert resolved_track.track.artists[0].name == "Daft Punk"
    assert resolved_track.track.spotify_track_id == "0DiWol3AO6WpXZgp0goxAV"
    assert (
        resolved_track.track.spotify_url == "https://open.spotify.com/track/0DiWol3AO6WpXZgp0goxAV"
    )
    assert resolved_track.track.music_release.spotify_album_id == "track-album"
    assert resolved_track.track.music_release.cover_url == "https://i.scdn.co/image/track-cover"
    assert resolved_track.track.cover_url == resolved_track.track.music_release.cover_url
    assert payload.results.tracks[1].track is None
    resolved_music_release = payload.results.music_releases[0]
    assert resolved_music_release.status is ResultStatus.RESOLVED
    assert (
        resolved_music_release.music_release_mention.release_title
        == resolved_music_release_mention.release_title
    )
    assert (
        resolved_music_release.music_release_mention.artists
        == resolved_music_release_mention.artists
    )
    assert (
        resolved_music_release.music_release_mention.release_year
        == resolved_music_release_mention.release_year
    )
    assert resolved_music_release.music_release is not None
    assert resolved_music_release.music_release.release_title == "Discovery"
    assert resolved_music_release.music_release.artists[0].spotify_artist_id == (
        "4tZwfgrHOc3mvqYlEYSvVi"
    )
    assert resolved_music_release.music_release.artists[0].name == "Daft Punk"
    assert resolved_music_release.music_release.release_date == "2001-02-26"
    assert resolved_music_release.music_release.album_type == "album"
    assert resolved_music_release.music_release.spotify_album_id == "direct-album"
    assert (
        resolved_music_release.music_release.spotify_url
        == "https://open.spotify.com/album/direct-album"
    )
    assert resolved_music_release.music_release.cover_url == "https://i.scdn.co/image/direct-cover"
    assert payload.results.music_releases[1].status is ResultStatus.UNRESOLVED
    assert (
        payload.results.music_releases[1].music_release_mention.release_title
        == unresolved_music_release_mention.release_title
    )
    assert (
        payload.results.music_releases[1].music_release_mention.artists
        == unresolved_music_release_mention.artists
    )
    assert (
        payload.results.music_releases[1].music_release_mention.release_year
        == unresolved_music_release_mention.release_year
    )
    assert payload.results.music_releases[1].music_release is None
    resolved_book = payload.results.books[0]
    assert resolved_book.status is ResultStatus.RESOLVED
    assert resolved_book.book_mention.title == resolved_book_mention.title
    assert resolved_book.book_mention.authors == ["Jane Austen"]
    assert resolved_book.book is not None
    assert resolved_book.book.title == "Pride and Prejudice"
    assert resolved_book.book.authors[0].open_library_author_id == "OL21594A"
    assert resolved_book.book.authors[0].name == "Jane Austen"
    assert (
        resolved_book.book.authors[0].open_library_url == "https://openlibrary.org/authors/OL21594A"
    )
    assert resolved_book.book.open_library_work_id == "OL66554W"
    assert resolved_book.book.open_library_url == "https://openlibrary.org/works/OL66554W"
    assert resolved_book.book.cover_url == "https://covers.openlibrary.org/b/id/67890-L.jpg"
    assert resolved_book.book.cover_edition_id == "OL67890M"
    assert resolved_book.book.edition is not None
    assert resolved_book.book.edition.title == "Pride and Prejudice: A Collector's Edition"
    assert resolved_book.book.edition.publication_year == 1813
    assert resolved_book.book.edition.publishers == ["T. Egerton", " T. Egerton "]
    assert resolved_book.book.edition.isbn_10 == ["0141439513", "not-an-isbn"]
    assert resolved_book.book.edition.isbn_13 == ["9780141439518", "9780141439518"]
    assert resolved_book.book.edition.open_library_edition_id == "OL12345M"
    assert resolved_book.book.edition.open_library_url == "https://openlibrary.org/books/OL12345M"
    assert resolved_book.book.edition.cover_url == "https://covers.openlibrary.org/b/id/12345-L.jpg"
    assert payload.results.books[1].status is ResultStatus.UNRESOLVED
    assert payload.results.books[1].book_mention.title == unresolved_book_mention.title
    assert payload.results.books[1].book_mention.authors == ["Unknown Author"]
    assert payload.results.books[1].book is None


@pytest.mark.parametrize(
    ("mentions", "expected_movies", "expected_tv_series"),
    [
        (ScreenWorkMentions(movies=[], tv_series=[]), [], []),
        (
            ScreenWorkMentions(
                movies=[MovieMention(title="Dune: Part One", year=2021)],
                tv_series=[],
            ),
            ["Dune: Part One"],
            [],
        ),
        (
            ScreenWorkMentions(
                movies=[],
                tv_series=[
                    TVSeriesMention(title="The Last of Us", year=2023),
                    TVSeriesMention(title="Arcane", year=2021),
                ],
            ),
            [],
            ["The Last of Us", "Arcane"],
        ),
        (
            ScreenWorkMentions(
                movies=[MovieMention(title="Dune: Part One", year=2021)],
                tv_series=[
                    TVSeriesMention(title="Arcane", year=2021),
                    TVSeriesMention(title="The Last of Us", year=2023),
                ],
            ),
            ["Dune: Part One"],
            ["Arcane", "The Last of Us"],
        ),
    ],
    ids=["empty", "movie-only", "tv-only", "mixed"],
)
async def test_extract_groups_screen_work_results(
    client: AsyncClient,
    mentions: ScreenWorkMentions,
    expected_movies: list[str],
    expected_tv_series: list[str],
) -> None:
    """Serialize always-present independently ordered result lists, including Tracks."""
    source_transcript_provider = _StaticSourceTranscriptProvider(
        Source(
            platform=Platform.YOUTUBE,
            video_id=_VIDEO_ID,
            url=_CANONICAL_URL,
            title="Grouped results video",
            description="Grouped results description",
            channel="Grouped results channel",
            duration_seconds=43,
        ),
        Transcript(
            text="Grouped results.",
            language="en",
            method=TranscriptMethod.YOUTUBE_CAPTIONS,
        ),
    )
    pipeline = _pipeline(source_transcript_provider, mentions)
    harness = _install_pipeline(app, pipeline)

    response = await harness.run_source(client, _CANONICAL_URL)

    assert response.status_code == 200
    terminal_job = response.json()
    assert terminal_job["status"] == "succeeded"
    results = terminal_job["result"]["results"]
    assert set(results) == {"movies", "tv_series", "tracks", "music_releases", "books"}
    assert [item["movie_mention"]["title"] for item in results["movies"]] == expected_movies
    assert [
        item["tv_series_mention"]["title"] for item in results["tv_series"]
    ] == expected_tv_series
    assert results["tracks"] == []
    assert results["music_releases"] == []
    assert results["books"] == []
    assert all(set(item) == {"status", "movie_mention", "movie"} for item in results["movies"])
    assert all(
        set(item) == {"status", "tv_series_mention", "tv_series"} for item in results["tv_series"]
    )
    assert all(item["tv_series"] is None for item in results["tv_series"])
    assert source_transcript_provider.calls == [_CANONICAL_URL]


@pytest.mark.parametrize(
    ("submitted_url", "canonical_url", "video_id", "platform"),
    [
        (
            "https://www.instagram.com/reel/ABC123",
            "https://www.instagram.com/reel/ABC123",
            "ABC123",
            "instagram",
        ),
        (
            "https://www.facebook.com/reel/123456789",
            "https://www.facebook.com/reel/123456789",
            "123456789",
            "facebook",
        ),
        (
            "https://www.tiktok.com/@creator/video/1234567890123456789",
            "https://www.tiktok.com/@creator/video/1234567890123456789",
            "1234567890123456789",
            "tiktok",
        ),
        (
            "https://twitter.com/creator/status/1234567890123456789",
            "https://twitter.com/creator/status/1234567890123456789",
            "1234567890123456789",
            "x",
        ),
    ],
)
async def test_social_sources_serialize_unchanged_response_schema(
    client: AsyncClient,
    submitted_url: str,
    canonical_url: str,
    video_id: str,
    platform: str,
) -> None:
    """Serialize every social Source with a provider-supplied Whisper Transcript."""
    source_transcript_provider = _StaticSourceTranscriptProvider(
        Source(
            platform=Platform(platform),
            video_id=video_id,
            url=canonical_url,
            title="Social router video",
            description="Social router description",
            channel="Social router channel",
            duration_seconds=43,
        ),
        Transcript(
            text="Social router speech.",
            language="en",
            method=TranscriptMethod.WHISPER,
        ),
    )
    pipeline = _pipeline(source_transcript_provider)
    harness = _install_pipeline(app, pipeline)

    response = await harness.run_source(client, submitted_url)

    assert response.status_code == 200
    terminal_job = response.json()
    assert terminal_job["status"] == "succeeded"
    payload = ExtractResponse.model_validate(terminal_job["result"])
    assert payload.source.platform == platform
    assert payload.source.video_id == video_id
    assert payload.source.url == canonical_url
    assert payload.source.title == "Social router video"
    assert payload.source.description == "Social router description"
    assert payload.source.channel == "Social router channel"
    assert payload.source.duration_seconds == 43
    assert payload.transcript.method == "whisper"
    assert payload.transcript.text == "Social router speech."
    assert source_transcript_provider.calls == [submitted_url]


class _MarketPipeline:
    """Return a deterministic Pipeline Result while recording effective-market input."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, SpotifyMarket | None]] = []
        self.transcript_calls: list[tuple[str, SpotifyMarket | None]] = []

    async def run(
        self,
        url: str,
        market: SpotifyMarket | None = None,
    ) -> PipelineResult:
        """Record the request market and return an otherwise empty extraction result."""
        self.calls.append((url, market))
        return PipelineResult(
            source=Source(
                platform=Platform.YOUTUBE,
                video_id=_VIDEO_ID,
                url=url,
                title="Market test",
                description="",
                channel="Channel",
                duration_seconds=1,
            ),
            transcript=Transcript(
                text="",
                language="en",
                method=TranscriptMethod.YOUTUBE_CAPTIONS,
            ),
            results=ExtractionResults(
                screen_works=ScreenWorkResults(movies=[], tv_series=[]),
                music=MusicResults(tracks=[], music_releases=[]),
                books=BookResults(books=[]),
            ),
            market=market or _DEFAULT_MARKET,
        )

    async def run_transcript(
        self,
        transcript_text: str,
        market: SpotifyMarket | None = None,
    ) -> TranscriptPipelineResult:
        """Record submitted transcript input and return an empty extraction result."""
        self.transcript_calls.append((transcript_text, market))
        return TranscriptPipelineResult(
            transcript=Transcript(
                text=transcript_text,
                language="und",
                method=TranscriptMethod.TEXT_SUBMISSION,
            ),
            results=ExtractionResults(
                screen_works=ScreenWorkResults(movies=[], tv_series=[]),
                music=MusicResults(tracks=[], music_releases=[]),
                books=BookResults(books=[]),
            ),
            market=market or _DEFAULT_MARKET,
        )

    async def aclose(self) -> None:
        """Satisfy the lifespan-owned pipeline protocol."""


async def test_extract_validates_forwards_and_exposes_the_effective_market(
    client: AsyncClient,
) -> None:
    """Use the supplied market or configured US default through the HTTP contract."""
    pipeline = _MarketPipeline()
    harness = _install_pipeline(app, pipeline)

    explicit_response = await harness.run_source(client, _CANONICAL_URL, "JP")
    default_response = await harness.run_source(client, _CANONICAL_URL)
    invalid_response = await harness.admit_source(client, _CANONICAL_URL, "jp")

    assert explicit_response.status_code == 200
    assert explicit_response.json()["status"] == "succeeded"
    assert explicit_response.json()["result"]["market"] == "JP"
    assert explicit_response.json()["result"]["statistics"] == {
        "movies": {"n_mentions": 0, "n_resolved": 0, "n_unresolved": 0},
        "tv_series": {"n_mentions": 0, "n_resolved": 0, "n_unresolved": 0},
        "tracks": {"n_mentions": 0, "n_resolved": 0, "n_unresolved": 0},
        "music_releases": {"n_mentions": 0, "n_resolved": 0, "n_unresolved": 0},
        "books": {"n_mentions": 0, "n_resolved": 0, "n_unresolved": 0},
    }
    assert default_response.status_code == 200
    assert default_response.json()["status"] == "succeeded"
    assert default_response.json()["result"]["market"] == "US"
    assert invalid_response.status_code == 422
    assert pipeline.calls == [(_CANONICAL_URL, "JP"), (_CANONICAL_URL, None)]
