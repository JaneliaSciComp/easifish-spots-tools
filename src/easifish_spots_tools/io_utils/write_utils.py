import itertools
import logging
import os
import numpy as np

from pathlib import Path

from typing import Optional, Tuple

from zarr_tools.ngff.ngff_utils import create_ome_metadata, get_axes
from zarr_tools.io.zarr_io import create_zarr_array


logger = logging.getLogger(__name__)

SPOTS_IMAGE_DTYPE = np.uint16
DEFAULT_SPOTS_IMAGE_CHUNKS = (128, 128, 128)
# each spot is rendered as a (2*SPOT_RADIUS+1)^3 cube centered at the spot voxel
SPOT_RADIUS = 1


def write_spots_image(voxel_spots_zyx:np.ndarray,
                      image_shape:tuple,
                      output_path: Path,
                      spots_dataset_reference:Optional[str]=None,
                      reference_image_attrs:dict={},
                      chunks:Optional[Tuple[int, ...]]=None,
                      compressor:Optional[str]='zstd'):
    """Create a spots density image from voxel coordinates and write it to disk.

    Every spot is rendered as a small cube centered at the spot's voxel; each voxel
    value is the number of spots whose cube covers that voxel.

    Supports .zarr (with OME metadata) and other formats via nrrd.
    The zarr output is written chunk by chunk, so memory usage is proportional
    to the chunk size and the number of spots, not to the image size.
    Chunks that contain no spots are never written (they read back as 0).
    """
    spatial_shape = tuple(int(s) for s in image_shape[-3:])
    spot_voxels = _spot_voxels(voxel_spots_zyx, spatial_shape)

    logger.info(f'Writing {len(spot_voxels)} spots to {spatial_shape} image to {output_path}')
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if output_path.suffix == '.zarr2' or output_path.suffix == '.zarr' or output_path.suffix == '.zarr3':
        zarr_format = 2 if output_path.suffix == '.zarr2' else 3
        _write_spots_as_ome_zarr(
            spot_voxels,
            spatial_shape,
            output_path,
            spots_dataset_reference,
            reference_image_attrs,
            zarr_format=zarr_format,
            chunks=chunks,
            compressor=compressor,
        )
    else:
        # nrrd has no chunking so the full image must be rendered in memory
        import nrrd
        spots_image = _render_spots(spot_voxels, (0, 0, 0), spatial_shape)
        nrrd.write(str(output_path), spots_image.transpose(2,1,0), compression_level=2)


def _spot_voxels(voxel_spots_zyx:np.ndarray, spatial_shape:tuple) -> np.ndarray:
    """Return the integer (z,y,x) voxel of each spot whose cube intersects the image."""
    if voxel_spots_zyx is None or len(voxel_spots_zyx) == 0:
        return np.empty((0, 3), dtype=np.int64)
    coords = np.floor(np.asarray(voxel_spots_zyx)[:, :3]).astype(np.int64)
    shape = np.array(spatial_shape, dtype=np.int64)
    in_bounds = np.all((coords + SPOT_RADIUS >= 0) & (coords - SPOT_RADIUS < shape), axis=1)
    n_dropped = len(coords) - np.count_nonzero(in_bounds)
    if n_dropped > 0:
        logger.warning(f'{n_dropped} spots are outside of the {spatial_shape} image and are ignored')
    return coords[in_bounds]


def _render_spots(spot_voxels:np.ndarray, origin:tuple, shape:tuple) -> np.ndarray:
    """Render the spots that fall in the box [origin, origin+shape) into a new array.

    Spot cubes are clipped to the box, so a spot that is outside the box
    but whose cube overlaps it is partially rendered.
    """
    shape = tuple(int(s) for s in shape)
    counts = np.zeros(shape, dtype=np.uint32)
    if len(spot_voxels) == 0:
        return counts.astype(SPOTS_IMAGE_DTYPE)
    local = spot_voxels - np.asarray(origin, dtype=np.int64)
    upper = np.array(shape, dtype=np.int64)
    offsets = range(-SPOT_RADIUS, SPOT_RADIUS + 1)
    for dz, dy, dx in itertools.product(offsets, offsets, offsets):
        p = local + np.array([dz, dy, dx], dtype=np.int64)
        inside = np.all((p >= 0) & (p < upper), axis=1)
        if np.any(inside):
            p = p[inside]
            np.add.at(counts, (p[:, 0], p[:, 1], p[:, 2]), 1)
    # saturate instead of wrapping around
    return np.minimum(counts, np.iinfo(SPOTS_IMAGE_DTYPE).max).astype(SPOTS_IMAGE_DTYPE)


def _group_spots_by_chunk(spot_voxels:np.ndarray, spatial_shape:tuple, chunks:tuple):
    """Yield (chunk_index, spot_voxels) for every chunk touched by at least one spot cube.

    A spot near a chunk border is assigned to all the chunks its cube overlaps.
    """
    if len(spot_voxels) == 0:
        return
    chunks_arr = np.array(chunks, dtype=np.int64)
    grid = -(-np.array(spatial_shape, dtype=np.int64) // chunks_arr)  # ceil division
    max_chunk = grid - 1
    lo = np.clip((spot_voxels - SPOT_RADIUS) // chunks_arr, 0, max_chunk)
    hi = np.clip((spot_voxels + SPOT_RADIUS) // chunks_arr, 0, max_chunk)

    # SPOT_RADIUS < chunk size, so a cube overlaps at most 2 chunks per axis
    spot_ids = []
    chunk_ids = []
    all_ids = np.arange(len(spot_voxels))
    for corner in itertools.product((0, 1), repeat=3):
        chunk_idx = np.where(np.array(corner, dtype=bool), hi, lo)
        spot_ids.append(all_ids)
        chunk_ids.append(np.ravel_multi_index(chunk_idx.T, grid))
    spot_ids = np.concatenate(spot_ids)
    chunk_ids = np.concatenate(chunk_ids)
    # drop duplicate (spot, chunk) pairs created when lo == hi on some axis
    pairs = np.unique(np.stack((chunk_ids, spot_ids), axis=1), axis=0)
    unique_chunks, starts = np.unique(pairs[:, 0], return_index=True)
    ends = np.append(starts[1:], len(pairs))
    for chunk_id, start, end in zip(unique_chunks, starts, ends):
        chunk_index = np.unravel_index(chunk_id, grid)
        yield tuple(int(i) for i in chunk_index), spot_voxels[pairs[start:end, 1]]


def _write_spots_as_ome_zarr(spot_voxels:np.ndarray,
                             spatial_shape:tuple,
                             output_path:Path,
                             dataset_subpath:Optional[str],
                             reference_image_attrs:dict,
                             zarr_format:int=2,
                             chunks:Optional[Tuple[int, ...]]=None,
                             compressor:Optional[str]='zstd'):
    ndim = len(spatial_shape)
    logger.debug(f'Extract OME axes and transforms from {reference_image_attrs}')
    axes = get_axes(reference_image_attrs)
    image_transforms = reference_image_attrs.get('array_transforms', {})
    scale = image_transforms.get('scale')
    translation = image_transforms.get('translation')

    ome_metadata = create_ome_metadata(
        os.path.basename(str(output_path)),
        dataset_subpath,
        axes,
        scale if scale[-len(axes):] else [1.0] * ndim,
        translation if translation[-len(axes):] else [0.0] * ndim,
        ndim,
        ome_version='0.4' if zarr_format == 2 else '0.5',
    )

    chunks = tuple(int(min(c, s)) for c, s in zip(chunks or DEFAULT_SPOTS_IMAGE_CHUNKS, spatial_shape))

    logger.info(f'Writing OME-ZARR spots image to {output_path}:{dataset_subpath} with chunks {chunks} and metadata {ome_metadata}')

    zarray = create_zarr_array(
        str(output_path),
        dataset_subpath,
        spatial_shape,
        chunks,
        np.dtype(SPOTS_IMAGE_DTYPE).name,
        compressor=compressor,
        overwrite=True,
        parent_array_attrs=ome_metadata,
        zarr_format=zarr_format,
    )

    n_chunks = 0
    for chunk_index, chunk_spots in _group_spots_by_chunk(spot_voxels, spatial_shape, chunks):
        origin = tuple(i * c for i, c in zip(chunk_index, chunks))
        chunk_shape = tuple(min(c, s - o) for c, s, o in zip(chunks, spatial_shape, origin))
        block = _render_spots(chunk_spots, origin, chunk_shape)
        zarray[tuple(slice(o, o + s) for o, s in zip(origin, chunk_shape))] = block
        n_chunks += 1

    logger.info(f'Wrote {n_chunks} non-empty chunks for {len(spot_voxels)} spots to {output_path}:{dataset_subpath}')
