# SPDX-FileCopyrightText: Aresys S.r.l. <info@aresys.it>
# SPDX-License-Identifier: MIT

"""NISAR product format reader."""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np

import eo_products.nisar.utilities as support
from eo_products.common.utilities import BurstInfo, SARRadiometricQuantity


def read_channel_metadata(
    file_path: str | Path,
    channel_id: str,
) -> support.NISARChannelMetadata:
    """Read NISAR product metadata.

    Parameters
    ----------
    file_path : Path | str
        Path to the .h5 file
    channel_id : str
        selected channel id

    Returns
    -------
    support.NISARChannelMetadata
        NISARChannelMetadata metadata dataclass
    """
    with h5py.File(file_path, "r") as root:
        general_info = support.NISARGeneralChannelInfo.from_metadata(root=root, channel_id=channel_id)
        state_vectors = support.state_vectors_from_metadata(root=root)
        sampling_constants = support.sampling_constants_from_metadata(root=root, channel_id=channel_id)
        raster_info = support.raster_info_from_metadata(root=root, channel_id=channel_id)
        # SLC, stripmap like
        burst_info = BurstInfo(
            num=1,
            lines_per_burst=raster_info.lines.length,
            samples_per_burst=raster_info.samples.length,
            azimuth_start_times=np.array([raster_info.lines.start]),
            range_start_times=np.array([raster_info.samples.start]),
        )
        dataset_info = support.dataset_info_from_metadata(root=root, channel_id=channel_id)
        swath_info = support.swath_info_from_metadata(root=root, channel_id=channel_id)
        doppler_centroid_poly = support.doppler_centroid_poly_from_metadata(root=root, channel_id=channel_id)
        doppler_rate_poly = None  # NOTE: not provided
        coordinate_conversions = support.coordinates_conversions_from_orbit(
            orbit=state_vectors.orbit, raster_info=raster_info, look_direction=dataset_info.side_looking
        )
        # check it's beta nought
        assert root["/science/LSAR/RSLC/metadata/calibrationInformation/geometry/beta0"][:].mean() == 1, (
            "product not in beta nought"
        )
        calibration_constant = 1

    return support.NISARChannelMetadata(
        general_info=general_info,
        image_radiometric_quantity=SARRadiometricQuantity.BETA_NOUGHT,
        state_vectors=state_vectors,
        orbit=state_vectors.orbit,
        sampling_constants=sampling_constants,
        raster_info=raster_info,
        burst_info=burst_info,
        dataset_info=dataset_info,
        swath_info=swath_info,
        doppler_centroid_poly=doppler_centroid_poly,
        doppler_rate_poly=doppler_rate_poly,
        coordinate_conversions=coordinate_conversions,
        image_calibration_factor=calibration_constant,
    )


def read_channel_data(
    raster_file: str | Path, channel_id: str, block_to_read: list[int] = None, scaling_conversion: float = 1
) -> np.ndarray:
    """Reading NISAR data file. It can be a GeoTiff .tif file (for GRD products) or an HDF5 .h5 file (for SLC).

    Parameters
    ----------
    raster_file : str | Path
        Path to GeoTiff .tif or HDF5 .h5 file
    channel_id : str
        channel id
    block_to_read : list[int] | None, optional
        data block to be read, to be specified as a list of 4 integers, in the form:

            0. first line to be read
            1. first sample to be read
            2. total number of lines to be read
            3. total number of samples to be read

        if None, the whole raster is read, by default None
    scaling_conversion : float, optional
        scaling conversion to be applied to the data read

    Returns
    -------
    np.ndarray
        numpy array containing the data read from raster file, with shape (lines, samples)
    """
    raster_file = Path(raster_file)
    swath, polarization = channel_id.split("_")

    with h5py.File(raster_file, "r") as root:
        if block_to_read is None:
            target_area = root[f"/science/LSAR/RSLC/swaths/{swath}/{polarization}"][:]
        else:
            target_area = root[f"/science/LSAR/RSLC/swaths/{swath}/{polarization}"][
                block_to_read[0] : block_to_read[0] + block_to_read[2],
                block_to_read[1] : block_to_read[1] + block_to_read[3],
            ]

    # applying input scaling factor
    return target_area * scaling_conversion


def open_product(pf_path: str | Path) -> support.NISARProduct:
    """Open a NISAR product.

    Parameters
    ----------
    pf_path : str | Path
        Path to the NISAR product

    Returns
    -------
    NISARProduct
        NISARProduct object corresponding to the input NISAR product
    """

    if not support.is_nisar_product(product=pf_path):
        raise support.InvalidNISARProduct(f"{pf_path}")

    return support.NISARProduct(path=pf_path)
