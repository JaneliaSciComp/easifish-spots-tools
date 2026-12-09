import argparse
import functools
import logging
import numpy as np
import pandas as pd

from dask.distributed import (Client, LocalCluster, as_completed)
from glob import glob
from pathlib import Path

from .cli import floattuple, inttuple
from .io_utils.read_utils import open_array
from .utils.configure_dask import (ConfigureWorkerPlugin, load_dask_config)
from .utils.configure_logging import configure_logging
from .utils.tools_utils import get_labels_voxel_spacing


logger = logging.getLogger(__name__)


def _define_args():
    args_parser = argparse.ArgumentParser(
        description='Assign each spot to the label it falls in. The output has '
                    'the same columns as the input plus a label_id column '
                    '(0 - background - when no label was found).')
    args_parser.add_argument('--image-container', dest='image_container', type=str,
                             help="image container")
    args_parser.add_argument('--image-subpath', '--image-dataset', dest='image_dataset', type=str,
                             help="image subpath")

    args_parser.add_argument('--labels-container', dest='labels_container', type=str,
                             required=True, help="path to the labels container")
    args_parser.add_argument('--labels-subpath', '--labels-dataset', dest='labels_dataset', type=str,
                             required=False, help="labels subpath")
    args_parser.add_argument('--labels-voxel-spacing', '--labels_voxel_spacing',
                             dest='labels_voxel_spacing',
                             type=floattuple,
                             metavar="SX,SY,SZ",
                             help="Labels voxel spacing")
    args_parser.add_argument('--expansion-factor', '--expansion_factor',
                             dest='expansion_factor',
                             type=float, default=1, help='Sample expansion factor')

    args_parser.add_argument('--mask', dest='mask', type=str, help="Mask directory")
    args_parser.add_argument('--mask-subpath', '--mask_subpath', dest='mask_subpath', type=str,
                             help="mask subpath")
    args_parser.add_argument('--roi', dest='roi', type=inttuple,
                             metavar='xmin,ymin,zmin,xmax,ymax,zmax',
                             help='Volume ROI as 6 integers: xmin ymin zmin xmax ymax zmax')

    args_parser.add_argument('--spots-pattern', dest='spots_pattern', type=str, required=True,
                             help='Glob pattern for spots files')
    args_parser.add_argument('--timeindex', dest='labels_timeindex', type=int,
                             help='Time index from the labels OME ZARR')
    args_parser.add_argument('--channel', dest='labels_channel', type=int,
                             help='Channel index from the labels OME ZARR')

    args_parser.add_argument('--dask-scheduler', dest='dask_scheduler', type=str, default=None,
                             help='Run with distributed scheduler')
    args_parser.add_argument('--dask-config', dest='dask_config', type=str, default=None,
                             help='YAML file containing dask configuration')
    args_parser.add_argument('--local-dask-workers', '--local_dask_workers',
                             dest='local_dask_workers', type=int,
                             help='Number of workers when using a local cluster')
    args_parser.add_argument('--worker-cpus', dest='worker_cpus', type=int, default=1,
                             help='Number of cpus allocated to a dask worker')
    args_parser.add_argument('--processing-blocksize', dest='processing_blocksize',
                             metavar='X,Y,Z', type=inttuple, help='Block processing size')

    args_parser.add_argument('-o', '--output-dir', '--output', dest='output_dir', type=str,
                             required=True,
                             help='Output directory; each input file is written there under the same name')
    args_parser.add_argument('--label-column', dest='label_column', type=str, default='label_id',
                             help='Name of the added column (default: label_id)')

    args_parser.add_argument('--logging-config', dest='logging_config', type=str,
                             help='python log file configuration')
    args_parser.add_argument('--verbose', action='store_true',
                             help="save debug level information to the log")
    return args_parser


def _read_spots(f):
    """Read a spots csv (x,y,z,... columns). Returns (dataframe, has_header)."""
    df = pd.read_csv(f, header='infer')
    try:
        # header-less file: the column names parse as numbers (first row was data)
        [float(c) for c in df.columns[:3]]
    except ValueError:
        return df, True
    return pd.read_csv(f, header=None), False


def _process_block(block_index, start, stop, spot_rows, timeindex_and_channel=[], labels_zarr=None):
    """Look up the labels of the spots (zyx voxel coords) that fall in [start, stop).

    spot_rows: {file_index: (row_indices, voxel_coords)}
    Returns (block_index, {file_index: (row_indices, label_ids)})
    """
    block_coords = tuple(timeindex_and_channel
                         + [slice(int(s), int(e)) for s, e in zip(start, stop)])
    logger.info(f'Reading labels block {block_index}: {block_coords}')
    block_labels = np.asarray(labels_zarr[block_coords])
    block_labels = block_labels.reshape(block_labels.shape[-3:])

    result = {}
    for file_index, (rows, voxels) in spot_rows.items():
        local = voxels - start
        result[file_index] = (rows, block_labels[local[:, 0], local[:, 1], local[:, 2]].astype(np.int64))
    return block_index, result


def _assign_spots(args):
    load_dask_config(args.dask_config)

    spots_files = sorted(glob(args.spots_pattern))
    if not spots_files:
        logger.warning('No spot files found; nothing to process.')
        return

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for f in spots_files:
        if (output_dir / Path(f).name).resolve() == Path(f).resolve():
            raise ValueError(f'Output directory {output_dir} would overwrite input {f}')

    if args.dask_scheduler:
        dask_client = Client(address=args.dask_scheduler)
    else:
        dask_client = Client(LocalCluster(n_workers=args.local_dask_workers,
                                          threads_per_worker=args.worker_cpus))
    dask_client.register_plugin(ConfigureWorkerPlugin(args.logging_config,
                                                      args.verbose,
                                                      worker_cpus=args.worker_cpus),
                                name='WorkerConfig')

    spots_spacing = get_labels_voxel_spacing(args)
    labels_zarr = open_array(args.labels_container, args.labels_dataset)
    spatial_shape = np.array(labels_zarr.shape[-3:])
    blocksize = (np.array(args.processing_blocksize[::-1])
                 if args.processing_blocksize else spatial_shape)
    nblocks = np.ceil(spatial_shape / blocksize).astype(int)
    logger.info(f'Split {spatial_shape} labels image into {nblocks} blocks of size {blocksize}')

    timeindex_and_channel = []
    if args.labels_timeindex is not None:
        timeindex_and_channel.append(args.labels_timeindex)
    if args.labels_channel is not None:
        timeindex_and_channel.append(args.labels_channel)
    if len(timeindex_and_channel) + 3 < labels_zarr.ndim:
        logger.warning('Timeindex or channel not specified - using the 0 hyperplane for missing dimensions')
        timeindex_and_channel = [0] * (labels_zarr.ndim - 3)

    mask = None
    if args.mask and Path(args.mask).exists():
        logger.info(f'Read foreground mask from {args.mask}:{args.mask_subpath}')
        mask = open_array(args.mask, args.mask_subpath)
        mask_stride = np.round(blocksize * np.array(mask.shape) / spatial_shape).astype(int)

    roi = None
    if args.roi is not None:
        r = args.roi
        if len(r) != 6:
            raise ValueError(f'ROI ({args.roi}) expected to have 6 values xmin,ymin,zmin,xmax,ymax,zmax')
        roi_start = np.array([r[2], r[1], r[0]])
        roi_stop = np.array([r[5], r[4], r[3]])
        roi = (roi_start, roi_stop)

    # read spots, compute their voxel coordinates and the block each one falls in
    dataframes = []
    has_headers = []
    label_ids = []   # per file: int64 array initialised to 0 (background)
    per_block = {}   # block_index -> {file_index: (rows, voxels)}
    for file_index, f in enumerate(spots_files):
        logger.info(f'Reading {f}')
        df, has_header = _read_spots(f)
        dataframes.append(df)
        has_headers.append(has_header)
        label_ids.append(np.zeros(len(df), dtype=np.int64))

        xyz = df.iloc[:, :3].to_numpy(dtype=float)
        zyx = xyz[:, ::-1]
        valid = np.all(np.isfinite(zyx), axis=1)
        voxels = np.zeros(zyx.shape, dtype=np.int64)
        voxels[valid] = np.round(zyx[valid] / spots_spacing).astype(np.int64)
        valid &= np.all((voxels >= 0) & (voxels < spatial_shape), axis=1)
        rows = np.flatnonzero(valid)
        if len(rows) == 0:
            continue
        spot_block = voxels[rows] // blocksize
        flat_block = np.ravel_multi_index(tuple(spot_block.T), tuple(nblocks))
        order = np.argsort(flat_block, kind='stable')
        rows, voxels_in = rows[order], voxels[rows][order]
        flat_block = flat_block[order]
        boundaries = np.flatnonzero(np.diff(flat_block)) + 1
        for g_rows, g_vox, g_block in zip(np.split(rows, boundaries),
                                          np.split(voxels_in, boundaries),
                                          flat_block[np.r_[0, boundaries]]):
            block_index = tuple(int(i) for i in np.unravel_index(g_block, tuple(nblocks)))
            per_block.setdefault(block_index, {})[file_index] = (g_rows, g_vox)

    # submit only blocks that contain spots and are not excluded by mask / roi
    block_indices, starts, stops, spot_rows = [], [], [], []
    for block_index, rows_by_file in per_block.items():
        start = blocksize * np.array(block_index)
        stop = np.minimum(spatial_shape, start + blocksize)
        if mask is not None:
            mo = (mask_stride * np.array(block_index)).astype(int)
            if not np.any(mask[tuple(slice(x, x + y) for x, y in zip(mo, mask_stride))]):
                continue
        if roi is not None:
            if not (np.all(start < roi[1]) and np.all(stop > roi[0])):
                continue
        block_indices.append(block_index)
        starts.append(start)
        stops.append(stop)
        spot_rows.append(rows_by_file)

    logger.info(f'Submitting {len(block_indices)} block tasks to dask '
                f'({len(per_block) - len(block_indices)} of {len(per_block)} blocks with spots skipped)')

    process_fn = functools.partial(_process_block,
                                   timeindex_and_channel=timeindex_and_channel,
                                   labels_zarr=labels_zarr)
    tasks = dask_client.map(process_fn, block_indices, starts, stops, spot_rows)

    completed = 0
    for future, (block_index, result) in as_completed(tasks, with_results=True):
        for file_index, (rows, labels) in result.items():
            label_ids[file_index][rows] = labels
        completed += 1
        if completed % 500 == 0:
            logger.info(f'Completed {completed} blocks out of {len(tasks)}')
    logger.info(f'Completed all {completed} blocks')

    for f, df, has_header, ids in zip(spots_files, dataframes, has_headers, label_ids):
        df = df.copy()
        df[args.label_column] = ids
        out = output_dir / Path(f).name
        logger.info(f'Writing {out}')
        df.to_csv(out, index=False, header=has_header)

    dask_client.close()


def _main():
    args = _define_args().parse_args()
    global logger
    logger = configure_logging(args.logging_config, args.verbose)
    logger.info(f'Invoked assign spots with: {args}')
    _assign_spots(args)


if __name__ == '__main__':
    _main()
