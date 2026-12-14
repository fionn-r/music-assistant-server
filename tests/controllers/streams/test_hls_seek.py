"""
Tests that a seek into on-demand fragmented MP4 HLS hands ffmpeg a playlist from the seek segment.

Local patch on top of upstream, see music_assistant/controllers/streams/hls_seek.py.
"""

from __future__ import annotations

from collections.abc import AsyncGenerator
from types import SimpleNamespace
from unittest.mock import MagicMock

import aiohttp
import pytest
from music_assistant_models.enums import ContentType, MediaType, StreamType
from music_assistant_models.media_items import AudioFormat
from music_assistant_models.streamdetails import StreamDetails

import music_assistant.controllers.streams.hls_seek as hls_seek_mod
from music_assistant.controllers.streams.audio import StreamsAudio
from music_assistant.controllers.streams.hls_seek import render_playlist, segment_at
from music_assistant.helpers.hls import HLSMediaPlaylistParser

_HLS_PLAYLIST_URL = "https://media.example.com/track/playlist.m3u8"
_PROVIDER_INPUT_ARGS = ("-user_agent", "Test/1.0")
_FMP4_HLS_PLAYLIST = """#EXTM3U
#EXT-X-TARGETDURATION:10
#EXT-X-MEDIA-SEQUENCE:0
#EXT-X-MAP:URI="init.mp4"
#EXTINF:10.0,
data000.m4s
#EXTINF:10.0,
data001.m4s
#EXTINF:10.0,
data002.m4s
#EXT-X-ENDLIST
"""


def _hls_track_streamdetails() -> StreamDetails:
    """Build seekable StreamDetails of an on-demand HLS track without provider input args."""
    return StreamDetails(
        provider="test_provider",
        item_id="track-1",
        audio_format=AudioFormat(content_type=ContentType.UNKNOWN),
        media_type=MediaType.TRACK,
        stream_type=StreamType.HLS,
        path=_HLS_PLAYLIST_URL,
        duration=30,
        can_seek=True,
        allow_seek=True,
    )


def _serve_hls_playlist(
    monkeypatch: pytest.MonkeyPatch, audio: StreamsAudio, playlist_text: str | None
) -> list[str]:
    """
    Serve the given media playlist to the controller and record the URLs it fetches.

    :param monkeypatch: The pytest monkeypatch fixture.
    :param audio: The controller to serve the playlist to.
    :param playlist_text: The playlist to serve, or None for a fetch that fails.
    """
    fetched: list[str] = []

    async def _get_hls_substream(url: str) -> SimpleNamespace:
        return SimpleNamespace(path=url)

    async def _get_hls_radio_start(_url: str) -> tuple[int, float | None]:
        return 4, 20.0

    async def _fetch_hls_playlist(_mass: object, url: str) -> tuple[str, str]:
        fetched.append(url)
        if playlist_text is None:
            raise aiohttp.ClientError("unreachable")
        return url, playlist_text

    monkeypatch.setattr(audio._radio, "get_hls_substream", _get_hls_substream)
    monkeypatch.setattr(audio._radio, "get_hls_radio_start", _get_hls_radio_start)
    monkeypatch.setattr(hls_seek_mod, "fetch_hls_playlist", _fetch_hls_playlist)
    return fetched


async def test_a_seek_into_fmp4_hls_starts_ffmpeg_on_the_playlist(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    A seek into fragmented MP4 HLS starts ffmpeg on the playlist from the seek segment.

    The playlist is handed over on stdin, which also keeps its segment URLs in the server.
    """
    audio = StreamsAudio(MagicMock())
    _serve_hls_playlist(monkeypatch, audio, _FMP4_HLS_PLAYLIST)

    source, seek_position, extra_input_args = await audio._resolve_media_stream_source(
        _hls_track_streamdetails(), 14, []
    )

    assert seek_position == 0
    assert extra_input_args == ["-ss", "4.000", "-f", "hls", "-i", "-"]
    assert isinstance(source, AsyncGenerator)
    playlist = b"".join([chunk async for chunk in source]).decode()
    assert "#EXT-X-MEDIA-SEQUENCE:1\n" in playlist
    assert '#EXT-X-MAP:URI="https://media.example.com/track/init.mp4"\n' in playlist
    assert "data000.m4s" not in playlist
    assert "https://media.example.com/track/data001.m4s\n" in playlist


@pytest.mark.parametrize(
    "variant",
    ["no-seek", "mpegts", "live", "byterange", "fetch-failed", "provider-args", "radio"],
)
async def test_other_hls_seeks_are_left_to_ffmpeg(
    monkeypatch: pytest.MonkeyPatch, variant: str
) -> None:
    """Everything but a seek into on-demand fMP4 HLS opens the playlist URL as upstream does."""
    audio = StreamsAudio(MagicMock())
    streamdetails = _hls_track_streamdetails()
    playlist_text: str | None = _FMP4_HLS_PLAYLIST
    requested_seek = 14
    extra_input_args: list[str] = []
    expect_fetch = True
    match variant:
        case "no-seek":
            requested_seek = 0
            expect_fetch = False
        case "mpegts":
            playlist_text = "#EXTM3U\n#EXTINF:10,\na.ts\n#EXTINF:10,\nb.ts\n#EXT-X-ENDLIST"
        case "live":
            playlist_text = _FMP4_HLS_PLAYLIST.replace("#EXT-X-ENDLIST\n", "")
        case "byterange":
            playlist_text = _FMP4_HLS_PLAYLIST.replace(
                "#EXTINF:10.0,\ndata001", "#EXTINF:10.0,\n#EXT-X-BYTERANGE:1000\ndata001"
            )
        case "fetch-failed":
            playlist_text = None
        case "provider-args":
            extra_input_args = [*_PROVIDER_INPUT_ARGS]
            expect_fetch = False
        case "radio":
            streamdetails.media_type = MediaType.RADIO
            expect_fetch = False
    fetched = _serve_hls_playlist(monkeypatch, audio, playlist_text)

    source, seek_position, args = await audio._resolve_media_stream_source(
        streamdetails, requested_seek, extra_input_args
    )

    assert source == _HLS_PLAYLIST_URL
    assert seek_position == requested_seek
    assert "-i" not in args
    if variant != "radio":
        assert args == [*(_PROVIDER_INPUT_ARGS if variant == "provider-args" else ())]
    assert fetched == ([_HLS_PLAYLIST_URL] if expect_fetch else [])


_FMP4_PLAYLIST = """#EXTM3U
#EXT-X-VERSION:7
#EXT-X-TARGETDURATION:10
#EXT-X-MEDIA-SEQUENCE:5
#EXT-X-PLAYLIST-TYPE:VOD
#EXT-X-MAP:URI="init.mp4"
#EXT-X-KEY:METHOD=AES-128,URI="/keys/key.bin"
#EXTINF:10.0,
data000.m4s
#EXTINF:10.0,
data001.m4s
#EXTINF:5.0,
https://cdn.example.com/other/data002.m4s
#EXT-X-ENDLIST
"""


@pytest.mark.parametrize(
    ("position", "expected"),
    [
        (0, (0, 0.0)),
        (9.5, (0, 9.5)),
        (10, (1, 0.0)),
        (24, (2, 4.0)),
        (25, (2, 0.0)),
        (9000, (2, 0.0)),
    ],
)
def test_segment_at_finds_the_segment_holding_a_position(
    position: float, expected: tuple[int, float]
) -> None:
    """A position maps to the segment holding it; one past the end to the last segment."""
    playlist = HLSMediaPlaylistParser(_FMP4_PLAYLIST).parse()
    assert segment_at(playlist, position) == expected


def test_render_playlist_from_a_segment() -> None:
    """A rendered tail keeps the init section and key, with absolute URIs and its own sequence."""
    playlist = HLSMediaPlaylistParser(_FMP4_PLAYLIST).parse()

    rendered = render_playlist(
        playlist, 1, base_url="https://media.example.com/track/playlist.m3u8"
    )

    assert rendered == (
        "#EXTM3U\n"
        "#EXT-X-VERSION:7\n"
        "#EXT-X-TARGETDURATION:10\n"
        "#EXT-X-MEDIA-SEQUENCE:6\n"
        "#EXT-X-PLAYLIST-TYPE:VOD\n"
        '#EXT-X-MAP:URI="https://media.example.com/track/init.mp4"\n'
        '#EXT-X-KEY:METHOD=AES-128,URI="https://media.example.com/keys/key.bin"\n'
        "#EXTINF:10.0,\n"
        "https://media.example.com/track/data001.m4s\n"
        "#EXTINF:5.0,\n"
        "https://cdn.example.com/other/data002.m4s\n"
        "#EXT-X-ENDLIST\n"
    )
    # the rendered playlist reads back as the same tail
    reparsed = HLSMediaPlaylistParser(rendered).parse()
    assert [segment.duration for segment in reparsed.segments] == [10.0, 5.0]
    assert reparsed.media_sequence == 6


def test_render_playlist_adds_a_media_sequence_when_trimmed() -> None:
    """A playlist without a media sequence gets one once segments are left out."""
    playlist = HLSMediaPlaylistParser(
        "#EXTM3U\n#EXTINF:1,\na.ts\n#EXTINF:1,\nb.ts\n#EXT-X-ENDLIST"
    ).parse()

    assert (
        render_playlist(playlist) == "#EXTM3U\n#EXTINF:1,\na.ts\n#EXTINF:1,\nb.ts\n#EXT-X-ENDLIST\n"
    )
    assert "#EXT-X-MEDIA-SEQUENCE:1\n" in render_playlist(playlist, 1)
