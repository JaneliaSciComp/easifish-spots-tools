import numpy as np
import pytest
import zarr

from pathlib import Path

from easifish_spots_tools.io_utils import write_utils
from easifish_spots_tools.io_utils.write_utils import (
    _group_spots_by_chunk,
    _render_spots,
    _spot_voxels,
    write_spots_image,
)


def _dense_reference(spots_zyx, shape):
    """Straightforward dense rendering: a centered 3x3x3 cube per spot, clipped to the image."""
    img = np.zeros(shape, dtype=np.int64)
    for z, y, x in np.floor(spots_zyx[:, :3]).astype(int):
        img[max(z - 1, 0):max(z + 2, 0),
            max(y - 1, 0):max(y + 2, 0),
            max(x - 1, 0):max(x + 2, 0)] += 1
    return img.astype(np.uint16)


def _random_spots(rng, shape, n):
    spots = rng.uniform(0, 1, size=(n, 3)) * np.array(shape)
    # add spots exactly on the image borders and chunk borders
    edges = np.array([
        [0, 0, 0],
        [shape[0] - 1, shape[1] - 1, shape[2] - 1],
        [7, 8, 15.5],
        [8, 7.9, 16],
        [0.2, shape[1] - 0.5, 4],
    ], dtype=float)
    return np.concatenate((spots, edges))


def _ome_attrs(ndim=3):
    return {
        'ome': {
            'version': '0.5',
            'multiscales': [{
                'axes': [{'name': n, 'type': 'space', 'unit': 'micrometer'} for n in 'zyx'][-ndim:],
                'datasets': [{'path': '0', 'coordinateTransformations': [
                    {'type': 'scale', 'scale': [1.0] * ndim},
                ]}],
            }],
        },
        'array_transforms': {'scale': [1.0] * ndim, 'translation': [0.0] * ndim},
    }


@pytest.mark.parametrize('seed', [0, 1, 2])
def test_chunked_rendering_matches_dense_reference(seed):
    rng = np.random.default_rng(seed)
    shape = (21, 30, 37)  # not a multiple of the chunk size
    chunks = (8, 8, 16)
    spots = _random_spots(rng, shape, 300)

    voxels = _spot_voxels(spots, shape)
    result = np.zeros(shape, dtype=np.uint16)
    seen = set()
    for chunk_index, chunk_spots in _group_spots_by_chunk(voxels, shape, chunks):
        assert chunk_index not in seen
        seen.add(chunk_index)
        origin = tuple(i * c for i, c in zip(chunk_index, chunks))
        chunk_shape = tuple(min(c, s - o) for c, s, o in zip(chunks, shape, origin))
        result[tuple(slice(o, o + s) for o, s in zip(origin, chunk_shape))] = \
            _render_spots(chunk_spots, origin, chunk_shape)

    np.testing.assert_array_equal(result, _dense_reference(spots, shape))


def test_spots_are_centered_and_clipped():
    shape = (5, 5, 5)
    img = _render_spots(_spot_voxels(np.array([[2, 2, 2], [0, 0, 0]]), shape), (0, 0, 0), shape)
    # the centered spot covers the full 3x3x3 cube around (2,2,2)
    assert img[1:4, 1:4, 1:4].sum() == 27 + 1  # + overlap with the origin spot at (1,1,1)
    assert img[2, 2, 2] == 1
    assert img[1, 1, 1] == 2
    assert img[0, 0, 0] == 1
    assert img[4, 4, 4] == 0
    # a spot at the origin is clipped to a 2x2x2 cube
    assert img[:2, :2, :2].sum() == 8 + 1
    assert img.sum() == 27 + 8


def test_spots_outside_image_are_ignored():
    shape = (4, 4, 4)
    voxels = _spot_voxels(np.array([[-5, 0, 0], [10, 1, 1], [1, 1, 1], [-1, 0, 0]]), shape)
    # [-1,0,0] still overlaps the image with its cube
    assert len(voxels) == 2


def test_counts_saturate_instead_of_overflowing(monkeypatch):
    monkeypatch.setattr(write_utils, 'SPOTS_IMAGE_DTYPE', np.uint8)
    spots = np.tile([[1, 1, 1]], (300, 1))
    img = _render_spots(_spot_voxels(spots, (3, 3, 3)), (0, 0, 0), (3, 3, 3))
    assert img.dtype == np.uint8
    assert img[1, 1, 1] == 255


@pytest.mark.parametrize('suffix,zarr_format', [('.zarr', 3), ('.zarr2', 2)])
def test_write_spots_image_zarr(tmp_path: Path, suffix, zarr_format):
    rng = np.random.default_rng(42)
    shape = (20, 40, 50)
    # spots only in one corner, so most chunks should not be written
    spots = rng.uniform(0, 10, size=(50, 3))
    out = tmp_path / f'spots{suffix}'

    write_spots_image(spots, (1, 2) + shape, out,
                      spots_dataset_reference='r0/0',
                      reference_image_attrs=_ome_attrs(),
                      chunks=(8, 16, 16))

    arr = zarr.open_array(store=str(out), path='r0/0', mode='r', zarr_format=zarr_format)
    assert arr.shape == shape
    assert arr.chunks == (8, 16, 16)
    assert arr.dtype == np.uint16
    np.testing.assert_array_equal(arr[:], _dense_reference(spots, shape))

    # only chunks touched by spots are stored
    metadata_files = {'zarr.json', '.zarray', '.zattrs', '.zgroup'}
    written = [f for f in (out / 'r0' / '0').rglob('*') if f.is_file() and f.name not in metadata_files]
    total_chunks = np.prod([-(-s // c) for s, c in zip(shape, (8, 16, 16))])
    assert 0 < len(written) < total_chunks


def test_write_spots_image_without_spots(tmp_path: Path):
    out = tmp_path / 'spots.zarr'
    write_spots_image(np.empty((0, 3)), (10, 10, 10), out,
                      spots_dataset_reference='r0/0',
                      reference_image_attrs=_ome_attrs())
    arr = zarr.open_array(store=str(out), path='r0/0', mode='r')
    assert arr.shape == (10, 10, 10)
    assert not arr[:].any()


def test_large_sparse_image_uses_little_memory(tmp_path: Path):
    """The image would be ~13 GB as a dense uint16 array; chunked writing must not allocate it."""
    import resource
    rng = np.random.default_rng(0)
    shape = (400, 4000, 4000)
    spots = rng.uniform(0, 1, size=(20000, 3)) * np.array(shape)
    before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    write_spots_image(spots, shape, tmp_path / 'big.zarr',
                      spots_dataset_reference='r0/0',
                      reference_image_attrs=_ome_attrs())
    after = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # ru_maxrss is in bytes on macOS and in KB on Linux; 2 GB covers both
    import sys
    growth_bytes = (after - before) * (1 if sys.platform == 'darwin' else 1024)
    assert growth_bytes < 2 * 1024**3
