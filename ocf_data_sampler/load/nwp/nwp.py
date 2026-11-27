"""Module for opening NWP data."""

from collections.abc import Callable
from functools import partial

import numpy as np
import xarray as xr

from ocf_data_sampler.load.nwp.loaders import (
    open_cloudcasting,
    open_gfs,
    open_icon_eu,
    open_schema_nwp,
    open_standard_lat_long_grid,
    open_ukv,
)
from ocf_data_sampler.select.geospatial import find_coord_system

_OPEN_NWP_FUNCTIONS: dict[str, Callable[..., xr.DataArray]] = {
    "ukv": open_ukv,
    "ecmwf": open_standard_lat_long_grid,
    "mo_global": open_standard_lat_long_grid,
    "icon-eu": open_icon_eu,
    "gencast": partial(open_standard_lat_long_grid, time_dim="init_time_utc"),
    "fgn": partial(open_standard_lat_long_grid, time_dim="init_time_utc"),
    "gfs": open_gfs,
    "cloudcasting": open_cloudcasting,
}


def _validate_nwp_data(data_array: xr.DataArray, provider: str | None = None) -> None:
    """Validates the structure and data types of a loaded NWP DataArray.

    This helper function is extracted to keep the main `open_nwp` function clean.

    Args:
        data_array: The xarray.DataArray to validate.
        provider: Optional NWP provider name (used for error context).

    Raises:
        TypeError: If the data or any coordinate has an unexpected dtype.
        ValueError: If a required coordinate is missing.
    """
    provider_label = provider or "nwp"
    if not np.issubdtype(data_array.dtype, np.number):
        raise TypeError(
            f"NWP data for {provider_label} should be numeric, not {data_array.dtype}",
        )

    common_expected_dtypes = {
        "init_time_utc": np.datetime64,
        "step": np.timedelta64,
    }

    coord_system, _, _ = find_coord_system(data_array)
    coord_system_spatial_dtypes = {
        "lon_lat": {
            "latitude": np.floating,
            "longitude": np.floating,
        },
        "osgb": {
            "x_osgb": np.number,
            "y_osgb": np.number,
        },
        "geostationary": {
            "x_geostationary": np.floating,
            "y_geostationary": np.floating,
        },
    }

    expected_dtypes = {
        **common_expected_dtypes,
        **coord_system_spatial_dtypes[coord_system],
    }

    for coord, expected_dtype in expected_dtypes.items():
        if coord not in data_array.coords:
            raise ValueError(f"Coordinate '{coord}' missing for provider '{provider_label}'")

        actual_dtype = data_array.coords[coord].dtype

        if not np.issubdtype(actual_dtype, expected_dtype):
            if isinstance(expected_dtype, tuple):
                expected_name_str = " or ".join([t.__name__ for t in expected_dtype])
            else:
                expected_name_str = expected_dtype.__name__

            err_msg = (
                f"'{coord}' for {provider_label} should be {expected_name_str}, "
                f"not {actual_dtype.name}"
            )
            raise TypeError(err_msg)


def open_nwp(
    zarr_path: str | list[str],
    provider: str | None = None,
    public: bool = False,
) -> xr.DataArray:
    """Opens NWP zarr and validates its structure and data types.

    Args:
        zarr_path: path to the zarr file
        provider: Optional NWP provider name
        public: Whether the data is public or private
    """
    normalized_provider = provider.lower() if provider is not None else None

    if normalized_provider in _OPEN_NWP_FUNCTIONS:
        opener = _OPEN_NWP_FUNCTIONS[normalized_provider]
        kwargs: dict = {"zarr_path": zarr_path}
        if normalized_provider == "gfs" and public:
            kwargs["public"] = True
        data_array = opener(**kwargs)
    else:
        data_array = open_schema_nwp(zarr_path=zarr_path, public=public)

    _validate_nwp_data(data_array, normalized_provider)
    return data_array
