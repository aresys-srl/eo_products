# SPDX-FileCopyrightText: Aresys S.r.l. <info@aresys.it>
# SPDX-License-Identifier: MIT

"""NISAR reader support module."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from pathlib import Path

import h5py
import numpy as np
from numpy.polynomial import Polynomial
from perseo_core.geometry.geocoding import direct_geocoding_monostatic
from perseo_core.geometry.navigation import Trajectory
from perseo_core.timing import PreciseDateTime
from scipy.constants import speed_of_light
from scipy.interpolate import CubicSpline

from eo_products.common.utilities import (
    BurstInfo,
    ConversionFunction,
    CoordinatesConversions,
    DatasetInfo,
    DopplerEvaluator,
    OrbitDirection,
    RasterInfo,
    RasterInfoAxis,
    SARPolarization,
    SARProjection,
    SARRadiometricQuantity,
    SARSamplingFrequencies,
    StandardSARAcquisitionMode,
    StateVectors,
    SwathInfo,
)

LAT_LON_EPSG_CODE = 4326

PRODUCT_EXTENSION = ".h5"


class InvalidNISARProduct(RuntimeError):
    """Invalid NISAR product"""


class NISARAcquisitionMode(Enum):
    """NISAR acquisition mode"""

    SWEEPSAR = "SWEEPSAR"


class NISARProductType(Enum):
    """NISAR L1 product types"""

    SLC = "RSLC"  # stripmap, single look, complex, slant range


def raster_info_from_metadata(
    root: h5py.File,
    channel_id: str,
) -> RasterInfo:
    """Creating a RasterInfo metadata object from metadata file.

    Parameters
    ----------
    root : h5py.File
        metadata root object
    channel_id : str
        channel id

    Returns
    -------
    RasterInfo
        RasterInfo metadata object
    """
    swath, _ = channel_id.split("_")
    reference_utc = PreciseDateTime.from_utc_string(
        root["/science/LSAR/identification/zeroDopplerStartTime"][()].decode("utf-8")
    )

    raster_lines = RasterInfoAxis(
        length=root["/science/LSAR/RSLC/swaths/zeroDopplerTime"].size,
        start=reference_utc,
        step=root["/science/LSAR/RSLC/swaths/zeroDopplerTimeSpacing"][()],
        step_unit="s",
    )
    raster_samples = RasterInfoAxis(
        length=root[f"/science/LSAR/RSLC/swaths/{swath}/slantRange"].size,
        start=2 * root[f"/science/LSAR/RSLC/swaths/{swath}/slantRange"][0] / speed_of_light,
        step=2 * root[f"/science/LSAR/RSLC/swaths/{swath}/slantRangeSpacing"][()] / speed_of_light,
        step_unit="s",
    )

    return RasterInfo(
        lines=raster_lines,
        samples=raster_samples,
        data_type="FLOAT_COMPLEX",
        raster_name=Path(root.filename).name,
    )


def dataset_info_from_metadata(root: h5py.File, channel_id: str) -> DatasetInfo:
    """Creating a DatasetInfo metadata object from metadata file.

    Parameters
    ----------
    root : h5py.File
        metadata root object
    channel_id : str
        channel id

    Returns
    -------
    DatasetInfo
        DatasetInfo metadata object
    """
    swath, _ = channel_id.split("_")

    return DatasetInfo(
        fc_hz=float(root[f"/science/LSAR/RSLC/swaths/{swath}/processedCenterFrequency"][()]),
        acquisition_mode=NISARAcquisitionMode.SWEEPSAR,
        image_type="AZIMUTH FOCUSED RANGE COMPENSATED",
        projection="SLANT RANGE",
        sensor_name="NISAR",
        side_looking=root["/science/LSAR/identification/lookDirection"][()].decode("utf-8").upper(),
    )


def swath_info_from_metadata(root: h5py.File, channel_id: str) -> SwathInfo:
    """Creating a SwathInfo metadata object from metadata file.

    Parameters
    ----------
    root : h5py.File
        metadata root object
    channel_id : str
        channel id

    Returns
    -------
    SwathInfo
        SwathInfo metadata object
    """
    swath, _ = channel_id.split("_")
    return SwathInfo(
        swath=channel_id,
        rank=1,  # not provided
        azimuth_steering_rate_poly=(0, 0, 0),  # TODO: check this for spotlight
        prf=float(root[f"/science/LSAR/RSLC/swaths/{swath}/nominalAcquisitionPRF"][()]),
    )


def state_vectors_from_metadata(root: h5py.File) -> StateVectors:
    """Generating StateVectors object directly from product metadata.

    Parameters
    ----------
    root : etree._Element | h5py.File
        metadata root object

    Returns
    -------
    StateVectors
        orbit's state vectors dataclass
    """
    orbit_ref_start_time = PreciseDateTime.fromisoformat(
        root["/science/LSAR/RSLC/metadata/orbit/time"].attrs["units"].decode("utf-8").split()[-1]
    )
    positions = root["/science/LSAR/RSLC/metadata/orbit/position"][:]
    velocities = root["/science/LSAR/RSLC/metadata/orbit/velocity"][:]
    time_axis = root["/science/LSAR/RSLC/metadata/orbit/time"][:] + orbit_ref_start_time
    assert positions.shape[0] == velocities.shape[0] == time_axis.size
    return StateVectors(
        num=time_axis.size,
        positions=positions,
        velocities=velocities,
        time_axis=time_axis,
        time_step=time_axis[1] - time_axis[0],
        orbit_direction=OrbitDirection[
            root["/science/LSAR/identification/orbitPassDirection"][()].decode("utf-8").upper()
        ],
    )


def sampling_constants_from_metadata(root: h5py.File, channel_id: str) -> SARSamplingFrequencies:
    """Creating a SARSamplingFrequencies metadata object from metadata file.

    Parameters
    ----------
    root : h5py.File
        metadata root object
    channel_id : str
        channel id

    Returns
    -------
    SARSamplingFrequencies
        SARSamplingFrequencies metadata object
    """
    swath, _ = channel_id.split("_")
    return SARSamplingFrequencies(
        azimuth_freq_hz=1 / float(root["/science/LSAR/RSLC/swaths/zeroDopplerTimeSpacing"][()]),
        azimuth_bandwidth_freq_hz=float(root[f"/science/LSAR/RSLC/swaths/{swath}/processedAzimuthBandwidth"][()]),
        range_freq_hz=1
        / (float(root[f"/science/LSAR/RSLC/swaths/{swath}/slantRangeSpacing"][()]) * 2 / speed_of_light),
        range_bandwidth_freq_hz=float(root[f"/science/LSAR/RSLC/swaths/{swath}/processedRangeBandwidth"][()]),
    )


def doppler_centroid_poly_from_metadata(root: h5py.File, channel_id: str) -> DopplerEvaluator:
    """Creating a DopplerEvaluator doppler centroid polynomial wrapper from metadata.

    Parameters
    ----------
    root : h5py.File
        metadata root object
    channel_id : str
        channel id

    Returns
    -------
    DopplerEvaluator
        DopplerEvaluator dataclass for Doppler Centroid polynomial
    """
    swath, _ = channel_id.split("_")
    reference_utc = PreciseDateTime.from_utc_string(
        root["/science/LSAR/identification/zeroDopplerStartTime"][()].decode("utf-8")
    )
    # averaging the whole 2D LUT along azimuth
    doppler_centroid = root[f"/science/LSAR/RSLC/metadata/processingInformation/parameters/{swath}/dopplerCentroid"][
        :
    ].mean(axis=0)
    slant_range = (
        2 * root[f"/science/LSAR/RSLC/metadata/processingInformation/parameters/{swath}/slantRange"][:] / speed_of_light
    )
    dc_poly = Polynomial.fit(slant_range, doppler_centroid, deg=3)
    doppler_poly_list = [ConversionFunction(azimuth_reference_time=reference_utc, origin=0, function=dc_poly)]
    return DopplerEvaluator(functions=doppler_poly_list, azimuth_reference_times=np.array([reference_utc]))


def coordinates_conversions_from_orbit(
    orbit: Trajectory, raster_info: RasterInfo, look_direction: str
) -> CoordinatesConversions:
    """Generating CoordinatesConversions object from orbit and direct geocoding grid.

    Parameters
    ----------
    orbit : Trajectory
        sensor orbit
    raster_info : RasterInfo
        product raster info metadata object
    look_direction : str
        look direction

    Returns
    -------
    CoordinatesConversions
        polynomial for coordinate conversion dataclass
    """
    mid_azimuth = raster_info.lines.start + raster_info.lines.length * raster_info.lines.step / 2
    ground_points = direct_geocoding_monostatic(
        sensor_positions=orbit.position(mid_azimuth),
        sensor_velocities=orbit.velocity(mid_azimuth),
        range_times=raster_info.samples.axis,
        doppler_frequencies=0,
        wavelength=1,
        look_direction=look_direction,
        altitude=0,
    )
    ground_points_distances = np.linalg.norm(np.diff(ground_points, axis=0), axis=1)
    ground_range_axis = np.r_[[0], np.cumsum(ground_points_distances)]
    slant_to_ground_poly = CubicSpline(raster_info.samples.axis, ground_range_axis)
    ground_to_slant_poly = CubicSpline(ground_range_axis, raster_info.samples.axis)
    return CoordinatesConversions(
        azimuth_reference_times=np.array(raster_info.lines.start),
        ground_to_slant=ConversionFunction(
            azimuth_reference_time=raster_info.lines.start, origin=0, function=ground_to_slant_poly
        ),
        slant_to_ground=ConversionFunction(
            azimuth_reference_time=raster_info.lines.start, origin=0, function=slant_to_ground_poly
        ),
    )


def get_basic_info_from_metadata(
    mtd: str | Path | h5py.File,
) -> tuple[PreciseDateTime, PreciseDateTime, NISARProductType, list[str], tuple[float, float, float, float]]:
    """Retrieving basic info from NISAR metadata file.

    Parameters
    ----------
    mtd : str | Path | h5py.File
        path to NISAR metadata file or h5py.File object

    Returns
    -------
    PreciseDateTime
        acquisition start time
    PreciseDateTime
        acquisition stop time
    NISARProductType
        product type
    list[str]
        list of channels names
    tuple[float, float, float, float]
        product footprint (min lat, max lat, min lon, max lon)

    Raises
    ------
    InvalidNISARProduct
        if no channels are found in product
    """
    if isinstance(mtd, h5py.File):
        to_close = False
        f = mtd
    else:
        to_close = True
        f = h5py.File(mtd, "r")
    acq_start_time = PreciseDateTime.from_utc_string(
        f["/science/LSAR/identification/zeroDopplerStartTime"][()].decode("utf-8")
    )
    acq_stop_time = PreciseDateTime.from_utc_string(
        f["/science/LSAR/identification/zeroDopplerEndTime"][()].decode("utf-8")
    )
    acq_type = NISARProductType(f["/science/LSAR/identification/productType"][()].decode("utf-8"))
    channel_list = _get_channel_names(f["/science/LSAR/RSLC/swaths"])
    if not channel_list:
        raise InvalidNISARProduct("no channels found in product")
    assert int(f["/science/LSAR/RSLC/metadata/geolocationGrid/epsg"][()]) == LAT_LON_EPSG_CODE, "unknown epsg code"
    footprint = (
        f["/science/LSAR/RSLC/metadata/geolocationGrid/coordinateY"][:].min(),
        f["/science/LSAR/RSLC/metadata/geolocationGrid/coordinateY"][:].max(),
        f["/science/LSAR/RSLC/metadata/geolocationGrid/coordinateX"][:].min(),
        f["/science/LSAR/RSLC/metadata/geolocationGrid/coordinateX"][:].max(),
    )  # min lat, max lat, min lon, max lon
    if to_close:
        f.close()
    return acq_start_time, acq_stop_time, acq_type, channel_list, footprint


def _get_channel_names(swaths: h5py.Group) -> list[str]:
    """Generating channel names from swaths.

    Parameters
    ----------
    swaths : h5py.Group
        swath hdf5 group

    Returns
    -------
    list[str]
        list of channel names like "frequencyXXX_POLARIZATION"
    """
    valid_swaths = [s for s in swaths.keys() if "frequency" in s]
    channels_names = []
    for swath in valid_swaths:
        polarizations = [s for s in swaths[swath].keys() if s in SARPolarization.__members__]
        channels_names.extend([f"{swath}_{p}" for p in polarizations])
    return channels_names


@dataclass
class NISARGeneralChannelInfo:
    """NISAR general channel info dataclass"""

    product_name: str
    channel_id: str
    swath: str
    product_type: NISARProductType
    polarization: SARPolarization
    projection: SARProjection
    acquisition_mode: NISARAcquisitionMode
    acquisition_mode_std: StandardSARAcquisitionMode
    orbit_direction: OrbitDirection
    signal_frequency: float
    acq_start_time: PreciseDateTime
    acq_stop_time: PreciseDateTime

    @classmethod
    def from_metadata(cls, root: h5py.File, channel_id: str) -> NISARGeneralChannelInfo:
        """Generating NISARGeneralChannelInfo object directly from metadata.

        Parameters
        ----------
        root : h5py.File
            metadata h5py.File root object
        channel_id : str
            channel id

        Returns
        -------
        NISARGeneralChannelInfo
            general channel info dataclass
        """
        acq_start_time, acq_stop_time, product_type, _, _ = get_basic_info_from_metadata(mtd=root)
        swath, polarization = channel_id.split("_")
        return cls(
            product_name=Path(root.filename).name.split(".")[0],
            channel_id=channel_id,
            swath=swath,
            product_type=product_type,
            polarization=SARPolarization[polarization],
            projection=SARProjection.SLANT_RANGE,
            acquisition_mode=NISARAcquisitionMode.SWEEPSAR,
            acquisition_mode_std=StandardSARAcquisitionMode.STRIPMAP,
            orbit_direction=OrbitDirection[
                root["/science/LSAR/identification/orbitPassDirection"][()].decode("utf-8").upper()
            ],
            signal_frequency=float(root[f"/science/LSAR/RSLC/swaths/{swath}/acquiredCenterFrequency"][()]),
            acq_start_time=acq_start_time,
            acq_stop_time=acq_stop_time,
        )


@dataclass
class NISARChannelMetadata:
    """NISAR channel metadata dataclass"""

    general_info: NISARGeneralChannelInfo
    orbit: Trajectory
    image_calibration_factor: float
    image_radiometric_quantity: SARRadiometricQuantity
    burst_info: BurstInfo
    raster_info: RasterInfo
    dataset_info: DatasetInfo
    swath_info: SwathInfo
    sampling_constants: SARSamplingFrequencies
    doppler_centroid_poly: DopplerEvaluator
    doppler_rate_poly: DopplerEvaluator
    coordinate_conversions: CoordinatesConversions
    state_vectors: StateVectors


class NISARProduct:
    """NISAR product object"""

    def __init__(self, path: str | Path) -> None:
        """NISAR Product init from directory path.

        Parameters
        ----------
        path : str | Path
            path to NISAR product
        """
        self._product_path = Path(path)
        self._product_name = self._product_path.name

        # extracting full path to raster and metadata files
        self._acq_start_time, _, self._product_type, self._channel_list_by_swath_id, self._footprint = (
            get_basic_info_from_metadata(mtd=self._product_path)
        )

    @property
    def acquisition_time(self) -> PreciseDateTime:
        """Acquisition start time for this product"""
        return self._acq_start_time

    @property
    def channels_number(self) -> int:
        """Returning the number of channels of NISAR product"""
        return len(self._channel_list_by_swath_id)

    @property
    def channels_list(self) -> list[str]:
        """Returning the list of channels in terms of SwathID (swath-polarization)"""
        return self._channel_list_by_swath_id

    @property
    def product_type(self) -> ...:
        """Returning the product type"""
        return self._product_type

    @property
    def footprint(self) -> tuple[float, float, float, float]:
        """Product footprint as tuple of (min lat, max lat, min lon, max lon)"""
        return self._footprint


def is_nisar_product(product: str | Path) -> bool:
    """Check if input path corresponds to a valid NISAR product, basic version.

    Conditions to be met for basic validity:
        - path exists
        - path is a .h5 file
        - basic info from metadata file can be read

    Parameters
    ----------
    product : str | Path
        path to the product to be checked

    Returns
    -------
    bool
        True if it is a valid product, else False
    """
    product = Path(product)

    if not product.exists() or not str(product).endswith(PRODUCT_EXTENSION):
        return False

    try:
        get_basic_info_from_metadata(product)
    except Exception:
        return False

    return True
