"""Bounded same-origin media input; credentials never enter stored manifests."""
from .profiling import pipeline_stage, pipeline_timing, pipeline_count, pipeline_bind
from collections import OrderedDict
from io import BytesIO
import hashlib
import time
from urllib.parse import urljoin, urlsplit, urlunsplit

from stash_ai.vtt import parse_vtt_cues
from stash_ai.domain import Cue
from stash_ai.stash_api.transport import origin, absolute_stash_url
from .config import digest
from stash_ai.inference.image_io import open_image
from stash_ai.runtime.cleanup import closing, cleanup


def safe_url(url):
    try:
        parts = urlsplit(url)
    except ValueError:
        # urllib can include credential-bearing netloc text in its exception.
        raise ValueError('Invalid recognition source URL.') from None
    return urlunsplit((parts.scheme, parts.netloc.rsplit('@', 1)[-1], parts.path, '', ''))


@pipeline_stage('media_read')
def bounded_media(client, url, limit, timeout, *, cache=None,verify_only=False):
    from stash_ai.runtime.cleanup import closing
    from stash_ai.stash_api.deadlines import call_with_deadline, abort_response
    deadline = time.monotonic() + timeout
    retained=cache.peek(url) if cache is not None else None

    def acquire():
        nonlocal retained
        current = url
        for _ in range(6):
            parts = urlsplit(current)
            if parts.username or parts.password or origin(current) != origin(client.url):
                raise ValueError('Recognition media must use the configured Stash origin.')
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError('Recognition media deadline exceeded.')
            headers={'If-None-Match':retained[0]} if retained is not None and current==url else {}
            options=dict(headers=headers) if headers else {}
            pipeline_count('media_http_requests')
            with pipeline_timing('media_http_headers'):
                response = call_with_deadline(lambda: client.media.get(current, stream=True, allow_redirects=False,
                                             timeout=(min(5., remaining), remaining),**options), deadline)
            with closing(response, name='close recognition media response'):
                if response.status_code in (301, 302, 303, 307, 308):
                    location = response.headers.get('Location')
                    if not location:
                        raise ValueError('Recognition media redirect has no destination.')
                    current = urljoin(current, location)
                    continue
                if response.status_code==304:
                    pipeline_count('media_http_not_modified')
                    if retained is None or current!=url:
                        raise ValueError('Recognition media returned an unsolicited cache acknowledgement.')
                    if response.headers.get('ETag',retained[0])!=retained[0]:
                        cache.discard(url)
                        raise ValueError('Recognition media cache acknowledgement changed its validator.')
                    if verify_only:
                        from .media_cache import Validator
                        if limit is not None and retained[2]>limit:raise ValueError('Recognition media exceeds its byte budget.')
                        if 'no-store' in response.headers.get('Cache-Control','').lower():cache.discard(url)
                        return Validator(retained[1],retained[2])
                    body=cache.get(url)
                    if body is None or body[0]!=retained[0]:
                        # Corruption/eviction between metadata and 304: retry a
                        # full read under the original request deadline.
                        retained=None
                        continue
                    data=body[1]
                    if 'no-store' in response.headers.get('Cache-Control','').lower():cache.discard(url)
                    if limit is not None and len(data)>limit:raise ValueError('Recognition media exceeds its byte budget.')
                    return data
                from requests import HTTPError
                try:
                    response.raise_for_status()
                except HTTPError as error:
                    error.recognition_status = response.status_code
                    raise

                def body():
                    chunks, size = [], 0
                    for chunk in response.iter_content(65536):
                        size += len(chunk)
                        if limit is not None and size > limit:
                            raise ValueError('Recognition media exceeds its byte budget.')
                        chunks.append(chunk)
                    return b''.join(chunks)
                from .media_cache import VerifiedBytes
                with pipeline_timing('media_http_body'):
                    data=VerifiedBytes(call_with_deadline(body, deadline, cancel=lambda: abort_response(response)))
                pipeline_count('media_downloaded_bytes', len(data))
                if cache is not None and current==url:
                    etag=None if 'no-store' in response.headers.get('Cache-Control','').lower() else response.headers.get('ETag')
                    cache.put(url,etag,data)
                return data
        raise ValueError('Too many recognition media redirects.')

    retried = False

    def read():
        nonlocal retried
        from stash_ai.runtime.cancellation import current
        retries = getattr(client, 'http_retries', 0)
        for attempt in range(retries + 1):
            token = current()
            if token:
                token.check()
            if attempt:
                retried = True
                pipeline_count('media_read_retries')
            try:
                return acquire()
            except requests.HTTPError as error:
                if getattr(error, 'recognition_status', None) not in (429, 500, 502, 503, 504):
                    raise
                if attempt == retries:
                    raise
            except requests.exceptions.SSLError:
                raise
            except (requests.ConnectionError, requests.Timeout, requests.exceptions.ChunkedEncodingError):
                if attempt == retries:
                    raise
            delay = min(.1 * 2 ** min(attempt, 4), 1.)
            if time.monotonic() + delay >= deadline:
                raise TimeoutError('Recognition media deadline exceeded.')
            if token:
                token.event.wait(delay)
            else:
                time.sleep(delay)

    # One terminal outcome at the caller boundary. A worker can outlive a
    # cancelled or timed-out request and nested timers may count it twice.
    from stash_ai.runtime.cancellation import Cancelled
    import requests
    try:
        result = call_with_deadline(pipeline_bind(read), deadline)
    except Cancelled:
        pipeline_count('media_read_cancelled')
        raise
    except (TimeoutError, requests.Timeout):
        pipeline_count('media_read_timeout')
        raise
    except requests.exceptions.SSLError:
        pipeline_count('media_read_tls_failure')
        raise
    except requests.HTTPError:
        pipeline_count('media_read_http_failure')
        raise
    except (requests.ConnectionError, requests.exceptions.ChunkedEncodingError):
        pipeline_count('media_read_interrupted')
        raise
    except ValueError:
        pipeline_count('media_read_invalid')
        raise
    except Exception:
        pipeline_count('media_read_other_failure')
        raise
    if retried:
        pipeline_count('media_read_recovered')
    return result


class SpriteInput:
    # A portrait source owns at most one additional decoded RGB sheet.
    # Oversized sheets keep the original crop-before-conversion path.
    portrait_sheet_bytes = 64 * 1048576

    def __init__(self, client, scene, config):
        self.client, self.config = client, config
        from .media_cache import MediaCache
        self.media_cache=MediaCache(config.database,config.data['execution']['media_cache_bytes'],client)
        settings, paths = config.data['execution'], scene['paths']
        from .sprite_cache import current, SpriteCache
        shared = current()
        self._owns_sprites = shared is None
        self.sprites = shared or SpriteCache(settings['sprite_cache_bytes'])
        self.cache = OrderedDict()
        self._portrait_sheet = None
        if not paths.get('vtt'):
            raise ValueError('Scene has no VTT; generate Stash sprites first.')
        vtt = absolute_stash_url(paths['vtt'], client.url)
        text = self.read(vtt).decode('utf-8-sig')
        cues = parse_vtt_cues(text)
        single = len({cue.image for cue in cues}) == 1
        cues = [Cue(c.start, c.end, absolute_stash_url(paths['sprite'], client.url)
                    if single and paths.get('sprite') else urljoin(vtt, c.image), c.rect) for c in cues]
        total = len(cues)
        count = settings['max_cues']
        from .cue_origin import origins
        selected = range(total)
        if count and total > count:
            from stash_ai.inference.sprites import evenly_sample
            selected = evenly_sample(selected, count)
        self.origins = origins(cues, selected)
        cues = [cues[i] for i in selected]
        urls = list(dict.fromkeys(c.image for c in cues))
        self.hashes = {}
        for url in urls:
            from .media_cache import Validator,VerifiedBytes
            proof=bounded_media(self.client,url,None,settings['timeout_seconds'],cache=self.media_cache,verify_only=True)
            if isinstance(proof,Validator):
                self.hashes[url]=proof.sha256;self.cache[url]=proof.sha256
            else:
                actual=proof.sha256 if isinstance(proof,VerifiedBytes) else hashlib.sha256(proof).hexdigest()
                self.sprites.remember(actual,proof);self.hashes[url]=actual;self.cache[url]=actual
            if len(self.cache)>2:self.cache.popitem(last=False)
        self.cues = cues
        self.coverage = {'total_cues': total, 'selected_cues': len(cues), 'complete_sampling': total == len(cues)}
        self.manifest = {'cues': [[c.start, c.end, safe_url(c.image), list(c.rect)] for c in cues],
                         'sheets': [[safe_url(url), self.hashes[url]] for url in urls]}
        if len({safe_url(url) for url in urls}) != len(urls):
            # Bind each ambiguous sanitized URL to its actual pixels, without
            # retaining credentials or invalidating ordinary historical scans.
            self.manifest['cue_sheets'] = [self.hashes[cue.image] for cue in cues]
        if count and total > count:
            self.manifest['source_cues'] = list(selected)
            # Multiple samples always include the last cue. A lone middle
            # sample can refer to two different VTT lengths.
            if count == 1:
                self.manifest['source_total'] = total
            else:
                # The local timing test uses unselected neighbours. Retain
                # only its decisions on adjacent samples. Nonadjacent source
                # positions already imply a gap from source_cues alone.
                adjacent = [i for i in range(1, count) if selected[i] == selected[i - 1] + 1]
                if adjacent:
                    self.manifest['source_timing_gaps'] = [i for i in adjacent if self.origins[i][2]]
        self.fingerprint = digest(self.manifest)

    def read(self, url):
        return bounded_media(self.client, url, None, self.config.data['execution']['timeout_seconds'],cache=self.media_cache)

    def _sheet(self, url):
        expected = getattr(self, 'hashes', {}).get(url)
        override = self.cache.get(url)
        data = override if isinstance(override, bytes) else self.sprites.compressed(expected) if expected is not None else None
        if isinstance(override, bytes) and hashlib.sha256(override).hexdigest() != expected:
            raise ValueError('Sprite changed during portrait selection.')
        if data is None:
            data = self.read(url)
            from .media_cache import VerifiedBytes
            actual = data.sha256 if isinstance(data,VerifiedBytes) else hashlib.sha256(data).hexdigest()
            if expected is not None and actual != expected:
                raise ValueError('Sprite changed during recognition; rerun with stable inputs.')
            self.sprites.remember(actual, data)
        self.cache[url] = expected or actual  # Only tiny source-local ownership markers.
        if len(self.cache) > 2:
            self.cache.popitem(last=False)
        return data

    def frames(self, start=0):
        try:
            for index in range(start, len(self.cues)):
                with closing(self._cue_image(index), name='close recognition source crop') as image:
                    from .cue_origin import stamp
                    stamp(self,index,image)
                    yield index, self.cues[index], image
        finally:
            # Shared immutable sprites can serve portraits later in this run.
            cleanup([self.cache.clear])

    def frames_indices(self, indices):
        try:
            for index in indices:
                with closing(self._cue_image(index),name='close selected recognition source crop') as image:
                    from .cue_origin import stamp
                    stamp(self,index,image)
                    yield index,self.cues[index],image
        finally:self.cache.clear()

    @property
    def cached_bytes(self):
        return [data for digest in self.cache.values() if isinstance(digest,str)
                if (data := self.sprites.compressed(digest)) is not None]

    def thumbnail(self, index):
        from .profiling import sprite_seen
        sprite_seen(self.hashes[self.cues[index].image])
        return self._cue_image(index, maximum=self.portrait_sheet_bytes)

    @pipeline_stage('frame_materialize')
    def thumbnail_group(self, indices):
        """Decode a verified sheet once even when it cannot remain resident."""
        from .profiling import sprite_seen, pipeline_count
        cues = [self.cues[i] for i in indices]
        first = cues[0]
        digest = self.hashes[first.image]
        if any(self.hashes[c.image]!=digest or isinstance(self.cache.get(c.image),bytes) for c in cues):
            raise ValueError('A grouped portrait read requires a single verified sheet.')
        sprite_seen(digest)
        pipeline_count('portrait_sheet_grouped_crops',len(cues))

        def extract(sheet, batch):
            images = []
            try:
                for cue in batch:
                    images.append(self._thumbnail_crop(sheet,cue))
                return images
            except BaseException:
                for image in images:
                    image.close()
                raise
        cached = self.sprites.cached_crop(digest,cues,extract)
        if cached is not None:
            return cached
        return self.sprites.crop(digest,self._sheet(first.image),cues,extract,
                                 maximum=self.portrait_sheet_bytes)

    @pipeline_stage('frame_materialize')
    def _cue_image(self, index, *, maximum=None):
        cue = self.cues[index]
        if not isinstance(self.cache.get(cue.image), bytes):
            cached = self.sprites.cached_crop(self.hashes[cue.image], cue, self._thumbnail_crop)
            if cached is not None:
                return cached
        data = self._sheet(cue.image)
        self._portrait_sheet = cue.image, None, None, self.hashes[cue.image]
        return self.sprites.crop(self.hashes[cue.image], data, cue, self._thumbnail_crop, maximum=maximum)

    @staticmethod
    def _thumbnail_crop(sheet, cue):
        x, y, width, height = cue.rect
        if x + width > sheet.width or y + height > sheet.height:
            raise ValueError('Recognition VTT rectangle exceeds sprite bounds.')
        with sheet.crop((x, y, x + width, y + height)) as crop:
            return crop.convert('RGB')

    def _close_portrait_sheet(self):
        cached, self._portrait_sheet = self._portrait_sheet, None
        if cached is not None and cached[2] is not None:
            cached[2].close()

    def close(self):
        from stash_ai.runtime.shutdown import release
        release(self, lambda: cleanup([self._close_portrait_sheet, self.cache.clear,
            self.sprites.close if self._owns_sprites else lambda: None]))

    def __enter__(self):
        return self

    def __exit__(self, *args):
        cleanup([self.close], primary=args[1])


class ChangedPortraitSource(ValueError):
    pass


def verify_portrait_cue(source,row):
    import json
    if source.fingerprint!=row['input_sha']:
        raise ChangedPortraitSource('VTT source changed after recognition.')
    index=row['cue']
    if type(index) is not int or not 0<=index<len(source.cues):
        raise ValueError('VTT cue does not match its recognition observation.')
    cue=source.cues[index]
    if (cue.start!=row['seconds'] or safe_url(cue.image)!=safe_url(row['source'])
            or list(cue.rect)!=json.loads(row['rect'])):
        raise ValueError('VTT cue does not match its recognition observation.')
