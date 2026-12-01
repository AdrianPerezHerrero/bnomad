"""CalMS21 Task 1 video frames and frame-aligned behavior annotations."""
from dataclasses import dataclass
from itertools import islice
from pathlib import Path, PurePosixPath
import re
from zipfile import ZipFile

import numpy as np


CALMS21_BEHAVIORS = ('attack', 'investigation', 'mount', 'other')
_VIDEO_ID = re.compile(r'mouse(\d{3})_task1_annotator1')


@dataclass(frozen=True)
class CalMS21Frames:
    images: np.ndarray
    frame_indices: np.ndarray
    native_annotations: np.ndarray
    fps: float
    video: str

    @property
    def values(self):
        return self.images.reshape(len(self.images), -1, 1)

    @property
    def seconds(self):
        return self.frame_indices / self.fps

    @property
    def annotations(self):
        return self.native_annotations[self.frame_indices]

    @property
    def evaluation_mask(self):
        return np.ones(len(self.images), dtype=bool)


def calms21_videos(directory, split='train'):
    """Index officially named MP4s in an extracted Task 1 release."""
    if split not in ('train', 'test'):
        raise ValueError('CalMS21 Task 1 split must be train or test')
    index = {}
    for path in Path(directory).rglob('*.mp4'):
        match = _VIDEO_ID.fullmatch(path.stem)
        if match is None or path.parent.name != split:
            continue
        if path.stem in index:
            raise ValueError(f'Duplicate CalMS21 video {path.stem!r} under {directory}')
        index[path.stem] = path
    if not index:
        raise FileNotFoundError(f'No CalMS21 Task 1 MP4 files found in a {split}/ folder under {directory}. '
                                'Extract task1_videos_mp4.zip under --data-dir.')
    return dict(sorted(index.items()))


def calms21_annotations(directory, split, videos, annotations=None):
    """Read requested Task 1 references from JSON or the official ZIP, one video at a time."""
    try:
        import ijson
    except ImportError as error:
        raise ImportError("Install hdpgpc with the 'video' extra to load CalMS21 annotations") from error

    root = Path(directory)
    filename = f'calms21_task1_{split}.json'
    if annotations is None:
        candidates = sorted(root.rglob(filename))
        if len(candidates) > 1:
            raise ValueError(f'Multiple copies of {filename} under {root}; choose one with --annotations')
        path = candidates[0] if candidates else root / 'task1_classic_classification.zip'
    else:
        path = Path(annotations)
    if not path.is_file():
        raise FileNotFoundError(f'CalMS21 annotations missing at {path}; place the Task 1 classification ZIP '
                                'under --data-dir or supply --annotations.')

    expected = {f'task1/{split}/{video}': video for video in videos}

    def read(stream):
        result = {}
        for key, entry in ijson.kvitems(stream, 'annotator-id_0', use_float=True):
            if key not in expected:
                continue
            video = expected[key]
            codes = np.asarray(entry['annotations'])
            if (codes.ndim != 1 or not len(codes) or codes.dtype.kind not in 'iu'
                    or np.any((codes < 0) | (codes >= len(CALMS21_BEHAVIORS)))):
                raise ValueError(f'Invalid CalMS21 Task 1 behavior IDs for {key!r} in {path}')
            vocab = entry.get('metadata', {}).get('vocab')
            if vocab is not None and vocab != dict(zip(CALMS21_BEHAVIORS, range(len(CALMS21_BEHAVIORS)))):
                raise ValueError(f'Unexpected CalMS21 Task 1 behavior vocabulary for {key!r}')
            result[video] = np.asarray(CALMS21_BEHAVIORS)[codes]
            if len(result) == len(expected):
                break
        missing = set(expected.values()) - result.keys()
        if missing:
            raise ValueError(f'CalMS21 Task 1 {split} annotations missing in {path} for {sorted(missing)}')
        return result

    if path.suffix == '.zip':
        with ZipFile(path) as archive:
            names = [name for name in archive.namelist() if PurePosixPath(name).name == filename]
            if len(names) != 1:
                raise ValueError(f'{path} must contain exactly one {filename}')
            with archive.open(names[0]) as stream:
                return read(stream)
    with path.open('rb') as stream:
        return read(stream)


def load_calms21_frames(path, annotations, *, image_size=(32, 32), crop=None,
                       frame_step=1, max_frames=None):
    """Decode sampled grayscale frames and verify their alignment to native frame labels."""
    try:
        import av
        from PIL import Image
    except ImportError as error:
        raise ImportError("Install hdpgpc with the 'video' extra to decode CalMS21 MP4 files") from error

    height, width = image_size
    if min(image_size) < 2 or frame_step < 1 or (max_frames is not None and max_frames < 2):
        raise ValueError('Invalid CalMS21 image dimensions, frame step, or sample limit')
    path = Path(path)
    annotations = np.asarray(annotations)
    limit = (max_frames - 1) * frame_step + 1 if max_frames is not None else None
    images = []
    with av.open(str(path)) as container:
        if not container.streams.video:
            raise ValueError(f'No video stream in {path}')
        stream = container.streams.video[0]
        fps = float(stream.average_rate or 0)
        if not np.isfinite(fps) or fps <= 0:
            raise ValueError(f'No valid video frame rate in {path}')
        if stream.frames and stream.frames != len(annotations):
            raise ValueError(f'{path.name}: MP4 has {stream.frames} frames but the reference has '
                             f'{len(annotations)} annotations')
        if crop is not None and (len(crop) != 4 or not (0 <= crop[0] < crop[2] <= stream.width
                                                      and 0 <= crop[1] < crop[3] <= stream.height)):
            raise ValueError(f'Crop must be a nonempty (left, top, right, bottom) box inside {path.name}')
        decoded = container.decode(stream)
        if limit is not None:
            decoded = islice(decoded, limit)
        count = 0
        for count, frame in enumerate(decoded, 1):
            index = count - 1
            if index == 0:
                start = frame.time
            if (start is None or frame.time is None
                    or abs((frame.time - start) * fps - index) > .5):
                raise ValueError(f'{path.name}: video timestamps are inconsistent with frame labels at index {index}')
            if index >= len(annotations):
                raise ValueError(f'{path.name}: decoded more video frames than annotations')
            if index % frame_step == 0:
                image = frame.to_image()
                if crop is not None:
                    image = image.crop(tuple(crop))
                image = image.convert('L').resize((width, height), Image.Resampling.LANCZOS)
                images.append(np.asarray(image, dtype=np.float64) / 255.)
    expected_count = len(annotations) if limit is None else min(limit, len(annotations))
    if count != expected_count:
        raise ValueError(f'{path.name}: decoded {count} frames, expected {expected_count} for the reference')
    if len(images) < 2:
        raise ValueError(f'{path.name} has fewer than two frames at the requested sampling stride')
    frame_indices = np.arange(len(images)) * frame_step
    return CalMS21Frames(np.stack(images), frame_indices, annotations[:frame_indices[-1] + 1], fps, path.stem)
