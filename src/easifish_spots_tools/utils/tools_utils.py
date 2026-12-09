import logging
import numpy as np

from zarr_tools.ngff.ngff_utils import get_spatial_dataset_voxel_spacing

from ..io_utils.read_utils import read_array_attrs


logger = logging.getLogger(__name__)


def get_labels_voxel_spacing(args):
    """Labels voxel spacing (zyx order as stored) adjusted for the expansion factor."""
    labels_attrs = read_array_attrs(args.labels_container, args.labels_dataset)
    labels_shape = labels_attrs['array_shape']
    logger.info(f'Labels image {args.labels_container} {args.labels_dataset} shape: {labels_shape}')

    if args.labels_voxel_spacing:
        labels_voxel_spacing = np.array(args.labels_voxel_spacing)
        logger.info(f'Labels voxel spacing from arg: {labels_voxel_spacing}')
    else:
        # get label voxel spacing from labels image attributes
        labels_voxel_spacing = get_spatial_dataset_voxel_spacing(labels_attrs, args.labels_dataset)
        logger.info((
            f'Labels voxel spacing from labels container {args.labels_container} '
            f'and labels dataset {args.labels_dataset}: {labels_voxel_spacing}'
        ))

    if labels_voxel_spacing is None:
        # the segmentation image does not have information about the voxel spacing
        # try to get that info from the image
        image_attrs = read_array_attrs(args.image_container, args.image_dataset)
        image_voxel_spacing = np.array(get_spatial_dataset_voxel_spacing(image_attrs, args.image_dataset))
        logger.info((
            f'Spots source voxel spacing from image container {args.image_container} '
            f'and labels dataset {args.image_dataset}: {image_voxel_spacing}'
        ))
        image_shape = np.array(image_attrs['array_shape'])
        labels_voxel_spacing = image_voxel_spacing  * image_shape / np.array(labels_shape)
        logger.info((
            f'Labels voxel spacing from image and labels shapes {image_shape} / {labels_shape} '
            f'is {labels_voxel_spacing} '
        ))

    if labels_voxel_spacing is not None:
        if args.expansion_factor > 0:
            labels_voxel_spacing = np.array(labels_voxel_spacing) / args.expansion_factor
    else:
        labels_voxel_spacing = np.array((1,) * 3)

    logger.info(f'Labels voxel spacing at {args.labels_dataset}: {labels_voxel_spacing}')
    return labels_voxel_spacing
