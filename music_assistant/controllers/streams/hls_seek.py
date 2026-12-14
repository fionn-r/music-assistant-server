"""
Seek into on-demand fragmented MP4 HLS by handing ffmpeg a playlist that starts at the position.

Local patch on top of upstream. FFmpeg before 8.0 produces no audio at all when it seeks into
fragmented MP4 HLS itself (https://trac.ffmpeg.org/ticket/7359), while it does start cleanly at
the first segment of a playlist. The playlist goes to ffmpeg on stdin, so its segment URLs never
leave the server.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING
from urllib.parse import urljoin

import aiohttp
from aiohttp import ClientTimeout
from music_assistant_models.errors import InvalidDataError

from music_assistant.helpers.aiohttp_client import encoded_request_url
from music_assistant.helpers.audio import HTTP_HEADERS
from music_assistant.helpers.hls import HLSMediaPlaylist, HLSMediaPlaylistParser
from music_assistant.helpers.util import detect_charset

if TYPE_CHECKING:
    import logging
    from collections.abc import AsyncGenerator

    from music_assistant.mass import MusicAssistant

_URI_ATTRIBUTE_RE = re.compile(r'URI="([^"]*)"')


async def get_hls_seek_playlist(
    mass: MusicAssistant, logger: logging.Logger, url: str, seek_position: int
) -> tuple[bytes, float] | None:
    """
    Return a copy of an on-demand fragmented MP4 HLS playlist that starts at a position.

    :param mass: The MusicAssistant instance, for its http session.
    :param logger: Logger to report an unreadable playlist on.
    :param url: URL of the HLS media playlist.
    :param seek_position: Position to seek to, in seconds.
    :return: The playlist and the seconds still to skip into its first segment, or None
        when the playlist is not an on-demand fragmented MP4 one or can not be read.
    """
    try:
        url, playlist_text = await fetch_hls_playlist(mass, url)
        playlist = HLSMediaPlaylistParser(playlist_text).parse()
    except (aiohttp.ClientError, TimeoutError, InvalidDataError) as err:
        logger.debug("Unable to read HLS playlist %s to seek in: %s", url, err)
        return None
    if (
        not playlist.ended
        # MPEG-TS segments seek fine in ffmpeg
        or not all(segment.map_line for segment in playlist.segments)
        # a byte range without offset continues from the segment before it
        or any(segment.byterange_line for segment in playlist.segments)
    ):
        return None
    start_index, offset = segment_at(playlist, seek_position)
    logger.debug(
        "Seeking HLS playlist to %ss: segment %s of %s, %.2fs into it",
        seek_position,
        start_index,
        len(playlist.segments),
        offset,
    )
    return render_playlist(playlist, start_index, base_url=url).encode(), offset


async def fetch_hls_playlist(mass: MusicAssistant, url: str) -> tuple[str, str]:
    """
    Fetch an HLS playlist.

    :param mass: The MusicAssistant instance, for its http session.
    :param url: URL of the playlist.
    :return: The URL the playlist was served from after redirects, and its text.
    """
    timeout = ClientTimeout(total=None, connect=30, sock_read=5 * 60)
    async with mass.http_session_no_ssl.get(
        encoded_request_url(url), allow_redirects=True, headers=HTTP_HEADERS, timeout=timeout
    ) as resp:
        resp.raise_for_status()
        raw_data = await resp.read()
        encoding = await detect_charset(raw_data, preferred=resp.charset)
        return str(resp.real_url), raw_data.decode(encoding, errors="replace")


async def single_chunk(data: bytes) -> AsyncGenerator[bytes]:
    """Yield the given data as a stream of one chunk."""
    yield data


def segment_at(playlist: HLSMediaPlaylist, position: float) -> tuple[int, float]:
    """
    Return the index of the segment that holds a position, and the offset into it.

    A position past the end of the playlist lands at the start of its last segment.

    :param playlist: The parsed media playlist.
    :param position: Position in seconds from the start of the playlist.
    """
    segment_start = 0.0
    for index, segment in enumerate(playlist.segments):
        if position < segment_start + segment.duration:
            return index, max(0.0, position - segment_start)
        segment_start += segment.duration
    return max(0, len(playlist.segments) - 1), 0.0


def render_playlist(
    playlist: HLSMediaPlaylist, start_index: int = 0, base_url: str | None = None
) -> str:
    """
    Return the playlist as text, leaving out the segments before start_index.

    The media sequence number follows the first segment that is kept, as the
    default IV of an encrypted segment derives from it.

    :param playlist: The parsed media playlist.
    :param start_index: Index of the first segment to include.
    :param base_url: URL the playlist was fetched from, to make relative URIs absolute.
    """

    def _absolute(uri: str) -> str:
        return urljoin(base_url, uri) if base_url else uri

    def _absolute_attribute(line: str) -> str:
        return _URI_ATTRIBUTE_RE.sub(lambda match: f'URI="{_absolute(match[1])}"', line)

    sequence_line = f"#EXT-X-MEDIA-SEQUENCE:{playlist.media_sequence + start_index}"
    lines = [
        sequence_line if line.startswith("#EXT-X-MEDIA-SEQUENCE:") else line
        for line in playlist.header_lines
    ]
    if start_index and sequence_line not in lines:
        lines.append(sequence_line)
    # EXT-X-MAP and EXT-X-KEY apply until overridden, so each is written where it changes
    prev_map_line: str | None = None
    prev_key_line: str | None = None
    for segment in playlist.segments[start_index:]:
        if segment.discontinuity:
            lines.append("#EXT-X-DISCONTINUITY")
        if segment.program_date_time:
            lines.append(segment.program_date_time)
        if segment.map_line and segment.map_line != prev_map_line:
            lines.append(_absolute_attribute(segment.map_line))
            prev_map_line = segment.map_line
        if segment.key_line and segment.key_line != prev_key_line:
            lines.append(_absolute_attribute(segment.key_line))
            prev_key_line = segment.key_line
        lines.append(segment.extinf_line)
        if segment.byterange_line:
            lines.append(segment.byterange_line)
        lines.append(_absolute(segment.segment_url))
    lines.extend(playlist.footer_lines)
    return "\n".join(lines) + "\n"
