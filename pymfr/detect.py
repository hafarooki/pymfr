import math
from collections.abc import Sequence
from functools import partial

import numpy as np
import torch
import torch.nn.functional as F
import tqdm
import xarray
from beartype import beartype
from jaxtyping import Bool, Float, Integer, Real, Shaped, jaxtyped
from tensordict import TensorDict
from torch import Tensor

from pymfr.frame import flux_rope_rotation
from pymfr.gradients import minrmsdd
from pymfr.reconstruct import ReconstructedMap, reconstruct_map
from pymfr.residue import (
    _calculate_folding_differences,
    _calculate_residue_diff,
)

# TODO google-style docstrings

@jaxtyped(typechecker=beartype)
def detect_flux_ropes(
    *,
    magnetic_field: Real[np.ndarray | Tensor, "n 3"],
    velocity: Real[np.ndarray | Tensor, "n 3"],
    density: Real[np.ndarray | Tensor, " n"],
    gas_pressure: Real[np.ndarray | Tensor, " n"],
    batch_size: int,
    window_lengths: Sequence[int] | Integer[np.ndarray | Tensor, " _"],
    window_steps: Sequence[int] | Integer[np.ndarray | Tensor, " _"],
    sample_spacing: float,
    magnetic_field_gradient: Real[np.ndarray | Tensor, "n 3 3"] | None = None,
    interpolated: Bool[np.ndarray | Tensor, " n"] | None = None,
    max_interpolated_fraction: float = 0.1,
    threshold_frame_quality: float = 0.95,
    threshold_diff: float = 0.3,
    threshold_fit: float = 0.3,
    threshold_walen_slope: float = 0.3,
    threshold_flow_field_alignment: float | None = 0.8,
    n_trial_axes: int = 256,
    max_minrmsdd_angle: float = 10.0,
    max_processing_resolution: int | None = 32,
    map_resolution: int = 11,
    device: str | torch.device | None = None,
    progress_bar: bool = True,
) -> xarray.Dataset:
    """
    MFR detection based on the Grad-Shafranov automated detection algorithm.

    Parameters
    ----------
    magnetic_field : array_like, shape (N, 3)
        Magnetic field vectors in nT.
    velocity : array_like, shape (N, 3)
        Proton velocity vectors in km/s.
    density : array_like, shape (N,)
        Proton number density in cm^-3.
    gas_pressure : array_like, shape (N,)
        Plasma pressure in nPa.
    batch_size : int
        Number of windows to process per batch.
    window_lengths : sequence of int
        A range of sliding window sizes.
    window_steps : sequence of int
        A range of sliding window strides.
    sample_spacing : float
        Spacing between samples in seconds.
    magnetic_field_gradient : array_like, shape (N, 3, 3), optional
        Magnetic field gradient tensors in nT/km. If not given, the output
        ``minrmsdd`` is NaN.
    interpolated : array_like of bool, shape (N,), optional
        Which samples were missing and filled in (e.g. by interpolation) before
        detection. Windows with ``max_interpolated_fraction`` or more of these
        samples are skipped, so that they cannot block overlapping shorter windows.
        The fraction is evaluated after downsampling, so it is approximate; filter
        the output again with the exact fraction if needed.
    max_interpolated_fraction : float, default 0.1
        See ``interpolated``.
    threshold_frame_quality : float, default 0.95
        Minimum correlation coefficient for the HT frame (Khabrov and Sonnerup,
        1998).
    threshold_diff : float, default 0.3
        The maximum allowable R_diff.
    threshold_fit : float, default 0.3
        The maximum allowable R_fit.
    threshold_walen_slope : float, default 0.3
        The threshold for <M_A> (calculated using Walen slope) to determine if the
        remaining flow is significant.
    threshold_flow_field_alignment : float or None, default 0.8
        The threshold for the correlation between v and v_A (validates that v is
        field aligned with constant M_A). If flux ropes with field aligned flows are
        not desired, then set to None.
    n_trial_axes : int, default 256
        The number of evenly spaced guess orientations used for the axis
        determination algorithm. Odd number is desirable so that one of the trial
        axes includes the previous iteration's best orientation (starting with avg
        field direction).
    max_minrmsdd_angle : float, default 10
        If ``magnetic_field_gradient`` is given, only trial axes within this many
        degrees of the minrmsdd are considered.
    max_processing_resolution : int or None, default 32
        Scale sliding window data down to approximately this size (if larger)
        before generating sliding windows to reduce memory usage. If None, windows
        are processed at full resolution.
    map_resolution : int, default 11
        Width and height in pixels of the reconstructed cross section maps.
        This determines the resolution used for GS reconstruction and the size
        of the ``y`` and ``x`` dims of the output ``map_*`` variables.
        It is recommended to leave this at its default value, which was chosen
        carefully after extensive analysis of many example events.
        A value too low would have too little detail and excessive smoothing,
        whereas a value too high can result in an unstable and meaningless reconstruction.
    device : str, torch.device, or None, default None
        Device to run on. None uses CUDA if available, then MPS, then CPU.
    progress_bar : bool, default True
        Whether to show a progress bar over window lengths.

    Returns
    -------
    xarray.Dataset
        Properties of the detected flux ropes, one entry along ``event`` each
        (zero entries if none were found). See the attributes for more details.

    References
    ----------
    Q. Hu, J. Zheng, Y. Chen, J. le Roux and L. Zhao, 2018, Automated detection of
    small-scale magnetic flux ropes in the solar wind: First results from the Wind
    spacecraft measurements, Astrophys. J. Supp., 239, 12,
    http://iopscience.iop.org/article/10.3847/1538-4365/aae57d
    """

    if device is None:
        if torch.cuda.is_available():
            device = "cuda"
        elif torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"

    # convert all arrays to tensor so that numpy arrays can be given
    data = (
        TensorDict(
            magnetic_field=magnetic_field,
            velocity=velocity,
            density=density,
            gas_pressure=gas_pressure,
            batch_size=[len(magnetic_field)],
        )
        .float()  # convert to float32 explicitly also, for consistent behavior regardless of input dtype
        .to(device)
    )

    if magnetic_field_gradient is not None:
        data["magnetic_field_gradient"] = torch.as_tensor(
            magnetic_field_gradient, device=data.device, dtype=data.dtype
        )

    assert not any(torch.isnan(field).any() for field in data.values()), (
        "Data contains missing values (nan). PyMFR does not automatically handle missing values. Instead, please keep track of which data points contain nans beforehand, interpolate or fill, and then remove flux ropes with intervals containing too many NaNs."
    )

    # Claude: a float copy so that downsampling averages it into the window's interpolated fraction
    interpolated_fraction = (
        torch.zeros(len(magnetic_field), dtype=data.dtype, device=data.device)
        if interpolated is None
        else torch.as_tensor(interpolated, device=data.device).to(data.dtype)
    )

    # contains_existing keeps track of samples that were already confirmed as MFRs
    # for longer window lengths so that shorter windows do not attempt to overwrite them
    # initialized to all 0
    contains_existing = torch.zeros(
        len(magnetic_field), dtype=torch.bool, device=data.device
    )

    # accumulates across window sizes: one for each window size, then combined
    output_datasets: list[xarray.Dataset] = []

    # convert to plain ints
    window_lengths = [int(length) for length in window_lengths]
    window_steps = [int(step) for step in window_steps]

    assert len(set(window_lengths)) == len(window_lengths), (
        "window lengths must be unique"
    )
    # use sliding windows sorted by longest window length to shortest
    # because the algorithm gives preference to longer MFRs candidates over shorter ones
    # since long MFRs tend to show up as a bunch of small MFRs (especially ICMEs)
    for nominal_window_length, nominal_window_step in tqdm.tqdm(
        sorted(zip(window_lengths, window_steps, strict=True), reverse=True),
        disable=not progress_bar,
    ):
        output = _detect_for_window_length(
            data=data,
            contains_existing=contains_existing,
            interpolated_fraction=interpolated_fraction,
            max_interpolated_fraction=max_interpolated_fraction,
            nominal_window_length=nominal_window_length,
            nominal_window_step=nominal_window_step,
            batch_size=batch_size,
            sample_spacing=sample_spacing,
            threshold_frame_quality=threshold_frame_quality,
            threshold_diff=threshold_diff,
            threshold_fit=threshold_fit,
            threshold_walen_slope=threshold_walen_slope,
            threshold_flow_field_alignment=threshold_flow_field_alignment,
            n_trial_axes=n_trial_axes,
            max_minrmsdd_angle=max_minrmsdd_angle,
            max_processing_resolution=max_processing_resolution,
            map_resolution=map_resolution,
        )

        output_datasets.append(output)

        # Claude: each window length allocates differently shaped tensors, so the
        # Claude: MPS allocator's cache keeps growing (past physical RAM, by default)
        # Claude: unless it is released between window lengths
        if data.device.type == "mps":
            torch.mps.empty_cache()

    return xarray.concat(output_datasets, dim="event")


@jaxtyped(typechecker=beartype)
def _detect_for_window_length(
    *,
    data: TensorDict,
    contains_existing: Bool[Tensor, " n"],
    interpolated_fraction: Float[Tensor, " n"],
    max_interpolated_fraction: float,
    nominal_window_length: int,
    nominal_window_step: int,
    batch_size: int,
    sample_spacing: float,
    threshold_frame_quality: float,
    threshold_diff: float,
    threshold_fit: float,
    threshold_walen_slope: float,
    threshold_flow_field_alignment: float | None,
    n_trial_axes: int,
    max_minrmsdd_angle: float,
    max_processing_resolution: int | None,
    map_resolution: int,
) -> xarray.Dataset:
    # detect flux ropes using sliding windows of a single nominal length
    # bundle these together so they can be downsampled and windowed together
    original_timeseries = TensorDict(
        data=data,
        smooth_angles=_calculate_smooth_angles(
            magnetic_field=data["magnetic_field"], window_length=nominal_window_length
        ),
        overlaps=contains_existing.to(data.dtype),
        interpolated_fraction=interpolated_fraction,
        batch_size=data.batch_size,
        device=data.device,
    )
    scaled, window_length, window_step, windows = _downsample_and_window(
        original_timeseries=original_timeseries,
        nominal_window_length=nominal_window_length,
        nominal_window_step=nominal_window_step,
        max_processing_resolution=max_processing_resolution,
    )

    # one row per candidate window. each batch processing stage can drop
    # some rows if they need to be filtered out.
    # the results of each stage are added as new fields.
    # to avoid loading all of the windows into memory, this dict
    # contains the indices of the windowed samples.
    remaining_sliding_windows = TensorDict(
        window_index=torch.arange(len(windows), device=windows["start"].device),
        window_start=windows["start"],
        batch_size=windows.batch_size,
        device=data.device,
    )

    # estimate the HT frames
    remaining_sliding_windows["frame"] = _sliding_frames(
        magnetic_field=scaled["data", "magnetic_field"],
        velocity=scaled["data", "velocity"],
        window_length=window_length,
        window_step=window_step,
    )

    # first, filter out windows
    # where there is overlap with already-detected events,
    # the magnetic field is not smooth enough,
    # or too much of the data was filled in
    window_overlaps = windows["samples", "overlaps"].amax(dim=1) > 0
    window_smoothness = windows["samples", "smooth_angles"].mean(dim=1)
    window_interpolated = windows["samples", "interpolated_fraction"].mean(dim=1)
    remaining_sliding_windows = remaining_sliding_windows[
        (~window_overlaps)
        & (window_smoothness >= 0.98)
        & (window_interpolated < max_interpolated_fraction)
    ]

    # stages of expensive batch processing,
    # which are performed on batches
    # to reduce memory usage. the later stages are more expensive,
    # hence this approach.
    stages = [
        lambda batch, batch_data: _find_and_check_vertical_directions(
            frame=batch["frame"],
            magnetic_field=batch_data["magnetic_field"],
            magnetic_field_gradient=batch_data.get("magnetic_field_gradient"),
            batch_size=batch_size,
            n_trial_axes=n_trial_axes,
            max_minrmsdd_angle=max_minrmsdd_angle,
        ),
        lambda batch, batch_data: _get_frame_quality_mask(
            frame=batch["frame"],
            magnetic_field=batch_data["magnetic_field"],
            velocity=batch_data["velocity"],
            threshold_frame_quality=threshold_frame_quality,
        ),
        lambda batch, batch_data: _find_axes(
            frame=batch["frame"],
            vertical_direction=batch["vertical_direction"],
            magnetic_field=batch_data["magnetic_field"],
            velocity=batch_data["velocity"],
            density=batch_data["density"],
            gas_pressure=batch_data["gas_pressure"],
            magnetic_field_gradient=batch_data.get("magnetic_field_gradient"),
            threshold_diff=threshold_diff,
            threshold_walen_slope=threshold_walen_slope,
            threshold_flow_field_alignment=threshold_flow_field_alignment,
            n_trial_axes=n_trial_axes,
            max_minrmsdd_angle=max_minrmsdd_angle,
        ),
        lambda batch, batch_data: _validate_map(
            axis=batch["axis"],
            frame=batch["frame"],
            walen_slope=batch["walen_slope"],
            magnetic_field=batch_data["magnetic_field"],
            gas_pressure=batch_data["gas_pressure"],
            nominal_window_length=nominal_window_length,
            sample_spacing=sample_spacing,
            threshold_fit=threshold_fit,
            map_resolution=map_resolution,
        ),
    ]
    for stage in stages:
        passed = []
        for batch in remaining_sliding_windows.split(batch_size):
            batch_data = windows["samples", "data"][batch["window_index"]]
            mask, results = stage(batch, batch_data)
            batch.update(results)
            passed.append(batch[mask])
        remaining_sliding_windows = TensorDict.cat(passed)

    is_new = torch.zeros(
        len(remaining_sliding_windows), dtype=torch.bool, device=windows["start"].device
    )
    for i in torch.argsort(remaining_sliding_windows["residue_diff"], descending=False):
        start = remaining_sliding_windows["window_start"][i]

        if torch.any(contains_existing[start : start + nominal_window_length]):
            continue

        contains_existing[start : start + nominal_window_length] = True
        is_new[i] = True

    remaining_sliding_windows = remaining_sliding_windows[is_new]

    temporal_scale = (
        torch.ones_like(remaining_sliding_windows["window_start"], dtype=torch.float32)
        * nominal_window_length
        * sample_spacing
    )
    frames = remaining_sliding_windows["frame"]
    axes = remaining_sliding_windows["axis"]

    dx_dt = torch.linalg.norm(
        frames - (frames * axes).sum(dim=-1, keepdim=True) * axes,
        dim=-1,
    )
    remaining_sliding_windows["window_length"] = torch.full_like(
        remaining_sliding_windows["window_start"], nominal_window_length
    )
    remaining_sliding_windows["temporal_scale"] = temporal_scale
    remaining_sliding_windows["spatial_scale"] = dx_dt * temporal_scale

    return _to_dataset(remaining_sliding_windows)


@jaxtyped(typechecker=beartype)
def _to_dataset(windows: TensorDict) -> xarray.Dataset:
    # convert the detected windows, a TensorDict with batch size (event,), into
    # the output dataset of detect_flux_ropes
    data = windows.cpu().numpy()
    data["velocity"] = data["frame"]

    variables = {
        "window_start": (
            ["event"],
            {
                "long_name": "Window start",
                "comment": "Index of the window's first sample in the input data",
            },
        ),
        "window_length": (
            ["event"],
            {
                "long_name": "Window length",
                "comment": "Approximate number of samples used from the input data",
            },
        ),
        "temporal_scale": (
            ["event"],
            {
                "long_name": "Duration",
                "comment": "Window duration",
                "units": "s",
            },
        ),
        "spatial_scale": (
            ["event"],
            {
                "long_name": "Size",
                "comment": "Distance traversed across the cross section",
                "units": "km",
            },
        ),
        "residue_diff": (
            ["event"],
            {
                "long_name": "R_diff",
                "comment": "RMS difference of the transverse pressure between "
                "the two branches of P_t(A), normalized by the range of P_t",
                "units": "1",
            },
        ),
        "residue_fit": (
            ["event"],
            {
                "long_name": "R_fit",
                "comment": "RMS residual of the polynomial fit of P_t(A) used for "
                "the reconstructed map, normalized by the range of the fit",
                "units": "1",
            },
        ),
        "walen_slope": (
            ["event"],
            {
                "long_name": "Walen slope",
                "comment": "Walen slope of the remaining flow in the HT frame",
                "units": "1",
            },
        ),
        "frame_quality": (
            ["event"],
            {
                "long_name": "HT frame quality",
                "comment": "HT frame correlation coefficient",
                "units": "1",
            },
        ),
        "flow_field_alignment": (
            ["event"],
            {
                "long_name": "Flow-field alignment",
                "comment": "Correlation between the HT-frame velocity and the "
                "magnetic field in Alfven units",
                "units": "1",
            },
        ),
        "axis": (
            ["event", "component"],
            {
                "long_name": "Axis",
                "comment": "Flux rope axis unit vector, in input coordinates",
                "units": "1",
            },
        ),
        "velocity": (
            ["event", "component"],
            {
                "long_name": "HT frame velocity",
                "comment": "HT frame velocity, in input coordinates",
                "units": "km/s",
            },
        ),
        "minrmsdd": (
            ["event", "component"],
            {
                "long_name": "MinRMSDD direction",
                "comment": "Minimum root-mean-square directional derivative "
                "unit vector, in input coordinates",
                "units": "1",
            },
        ),
        "map_Az": (
            ["event", "y", "x"],
            {
                "long_name": "A_z",
                "comment": "Magnetic flux function",
                "units": "nT km",
            },
        ),
        "map_B": (
            ["event", "y", "x", "component"],
            {
                "long_name": "B",
                "comment": "Magnetic field, in flux rope frame",
                "units": "nT",
            },
        ),
        "map_J": (
            ["event", "y", "x", "component"],
            {
                "long_name": "J",
                "comment": "Current density, in flux rope frame",
                "units": "pA/m^2",
            },
        ),
        "map_core_mask": (
            ["event", "y", "x"],
            {
                "long_name": "is_core",
                "comment": "Whether the pixel is inside the flux rope core "
                "(closed field lines)",
            },
        ),
    }

    return xarray.Dataset(
        data_vars={
            name: (dims, data[name], attrs) for name, (dims, attrs) in variables.items()
        },
    )


@jaxtyped(typechecker=beartype)
def _calculate_smooth_angles(
    *, magnetic_field: Float[Tensor, "time 3"], window_length: int
) -> Float[Tensor, " time"]:
    kernel_size = max(window_length // 10, 1)

    if kernel_size % 2 == 0:
        kernel_size += 1

    # simple moving average
    smoothed = F.avg_pool1d(
        magnetic_field.T,
        kernel_size=kernel_size,
        padding=kernel_size // 2,
        count_include_pad=False,
        stride=1,
    ).T

    return (F.normalize(smoothed, dim=1) * F.normalize(magnetic_field)).sum(dim=1)


@jaxtyped(typechecker=beartype)
def _downsample_and_window(
    *,
    original_timeseries: TensorDict,
    nominal_window_length: int,
    nominal_window_step: int,
    max_processing_resolution: int | None,
) -> tuple[TensorDict, int, int, TensorDict]:
    """
    downsample timeseries so that a window of nominal_window_length
    samples spans at most max_processing_resolution samples, then split it
    into sliding windows.

    :param original_timeseries: TensorDict of fields with shape (time, ...), at full resolution.
    :param nominal_window_length: Window length in full resolution samples.
    :param nominal_window_step: Window step in full resolution samples.
    :param max_processing_resolution: Maximum window length after downsampling,
        or None to keep full resolution.
    :return: A tuple ``(series, window_length, window_step, windows)``:

        - ``series``: the downsampled series, shape (downsampled_time, ...).
        - ``window_length``: window length in downsampled samples.
        - ``window_step``: window step in downsampled samples.
        - ``windows``: TensorDict with batch size (window,) holding

          - ``start``: each window's start as a full resolution sample index.
          - ``samples``: lazy view of the series, shape
            (window, window_length, ...), where window_length is in
            downsampled samples. Indexing it with a tensor of window indices
            copies just those windows.
    """
    if (
        max_processing_resolution is not None
        and nominal_window_length > max_processing_resolution
    ):
        downsample_factor = nominal_window_length / max_processing_resolution

        # first, bring within a factor of 2 to max_processing_resolution
        kernel_size = math.floor(downsample_factor)

        # at this point, the window length is still the following factor above max processing resolution
        remaining_factor = (
            nominal_window_length / kernel_size
        ) / max_processing_resolution

        # apply downsample
        downsampled_timeseries = original_timeseries.apply(
            partial(
                _downsample, kernel_size=kernel_size, scale_factor=1 / remaining_factor
            ),
            batch_size=[],
        )
        # apply only returns None when called with inplace=True
        assert downsampled_timeseries is not None

        # the new length isn't known before the op runs, so apply it
        # unbatched and then take the batch size from the first dim
        downsampled_timeseries = downsampled_timeseries.auto_batch_size_(batch_dims=1)
        window_length = max_processing_resolution
    else:
        downsample_factor = 1
        downsampled_timeseries = original_timeseries
        window_length = nominal_window_length

    window_step = max(1, math.floor(nominal_window_step / downsample_factor))

    # window i covers downsampled samples i * window_step to
    # i * window_step + window_length
    n_window = (len(downsampled_timeseries) - window_length) // window_step + 1
    # full-resolution sample indices
    window_starts = (
        torch.arange(n_window, device=downsampled_timeseries.device)
        * window_step
        * downsample_factor
    ).to(torch.long)

    # generate the sliding windows as a tensor view, which is only actually loaded into memory when copied on demand
    window_samples = downsampled_timeseries.apply(
        lambda field: (
            field
            # puts each window's samples last: (window, ..., size)
            .unfold(0, window_length, window_step)
            # move them next to the window axis: (window, size, ...)
            .movedim(-1, 1)
        ),
        batch_size=[n_window, window_length],
    )
    windows = TensorDict(
        start=window_starts,
        samples=window_samples,
        batch_size=[n_window],
    )

    return downsampled_timeseries, window_length, window_step, windows


@jaxtyped(typechecker=beartype)
def _downsample(
    field: Float[Tensor, " time *channel"], *, kernel_size: int, scale_factor: float
) -> Float[Tensor, " new_time *channel"]:
    """
    average field, shape (time, ...), over blocks of kernel_size samples, then
    linearly resample the result by scale_factor
    """
    # torch 1D operations require input of shape (batch, channel, time)
    n_time = field.shape[0]
    # (time,) or (time, 3) -> (1, channel, time)
    channels_first = field.reshape(n_time, -1).T.unsqueeze(0)

    pooled = F.avg_pool1d(channels_first, kernel_size, kernel_size)

    # interpolate to bring window length down to max_processing_resolution
    resampled = F.interpolate(
        pooled,
        scale_factor=scale_factor,
        mode="linear",
        align_corners=True,
    )

    # (1, channel, new_time) -> (new_time, channel)
    time_first = resampled.squeeze(0).T
    # -> (new_time,) or (new_time, 3)
    return time_first.reshape(time_first.shape[0], *field.shape[1:])


@jaxtyped(typechecker=beartype)
def _sliding_frames(
    *,
    magnetic_field: Float[Tensor, "time 3"],
    velocity: Float[Tensor, "time 3"],
    window_length: int,
    window_step: int,
) -> Float[Tensor, "window 3"]:
    electric_field = -torch.cross(velocity, magnetic_field, dim=-1)

    Bx, By, Bz = magnetic_field[..., 0], magnetic_field[..., 1], magnetic_field[..., 2]
    coefficients = [
        [By**2 + Bz**2, -Bx * By, -Bx * Bz],
        [-Bx * By, Bx**2 + Bz**2, -By * Bz],
        [-Bx * Bz, -By * Bz, Bx**2 + By**2],
    ]
    coefficient_matrix = torch.zeros(
        (
            *magnetic_field.shape[:-2],
            math.floor((magnetic_field.shape[-2] - window_length) / window_step + 1),
            3,
            3,
        ),
        device=magnetic_field.device,
        dtype=magnetic_field.dtype,
    )
    for i in range(3):
        for j in range(3):
            coefficient_matrix[..., i, j] = F.avg_pool1d(
                coefficients[i][j].unsqueeze(-2), window_length, window_step
            ).squeeze(-2)

    dependent_values = torch.cross(electric_field, magnetic_field, dim=-1)
    dependent_values = F.avg_pool1d(dependent_values.T, window_length, window_step).T

    try:
        frames = torch.linalg.lstsq(coefficient_matrix, dependent_values).solution
    except RuntimeError:
        # lstsq appears to be buggy on GPU so do it on CPU if it fails
        frames = torch.linalg.lstsq(
            coefficient_matrix.cpu(), dependent_values.cpu()
        ).solution.to(magnetic_field.device)

    return frames


@jaxtyped(typechecker=beartype)
def _find_and_check_vertical_directions(
    *,
    frame: Float[Tensor, "batch 3"],
    magnetic_field: Float[Tensor, "batch time 3"],
    batch_size: int,
    n_trial_axes: int,
    max_minrmsdd_angle: float,
    magnetic_field_gradient: Float[Tensor, "batch time 3 3"] | None,
) -> tuple[Bool[Tensor, " batch"], dict[str, Float[Tensor, "batch 3"]]]:
    """
    estimate the flux rope y-axis of each window, and keep only the windows
    where the field component along it changes sign exactly once
    """
    if len(frame) == 0:
        # avg_pool1d rejects an empty batch, so return empty results
        return torch.zeros(0, dtype=torch.bool, device=frame.device), {
            "vertical_direction": torch.zeros_like(frame)
        }

    window_avg_field_strength = torch.norm(magnetic_field, dim=-1).mean(dim=-1)

    # trapezoid-integral mean of each window's field
    # L samples -> L - 1 gaps
    window_avg_field = torch.trapezoid(magnetic_field, dim=-2) / (
        magnetic_field.shape[-2] - 1
    )

    avg_field_direction = F.normalize(window_avg_field, dim=-1)
    path_direction = -F.normalize(frame, dim=-1)
    cross_product = torch.cross(avg_field_direction, path_direction, dim=-1)
    vertical_directions = F.normalize(cross_product, dim=-1)

    # compare ratio of average along guessed vertical direction and the one perpendicular. if less than 10x difference, not well determined
    perpendicular_direction = F.normalize(
        torch.cross(path_direction, vertical_directions, dim=-1), dim=-1
    )
    ratio = (window_avg_field * perpendicular_direction).sum(
        dim=-1
    ) / window_avg_field_strength
    too_close = (ratio < 0.1) | (
        torch.norm(vertical_directions, dim=-1) == 0
    )  # also too close if norm of vertical direction is 0

    too_close_indices = torch.nonzero(too_close).flatten()

    if len(too_close_indices) > 0:
        too_close_field = magnetic_field[too_close_indices]
        too_close_gradient = (
            None
            if magnetic_field_gradient is None
            else magnetic_field_gradient[too_close_indices]
        )
        too_close_mean_directions = avg_field_direction.index_select(
            0, too_close_indices
        )
        too_close_frames = frame.index_select(0, too_close_indices)
        too_close_path_directions = path_direction.index_select(0, too_close_indices)

        # basis vectors will be the ones with the lowest component value in too_close_path_direction,
        # effectively the one with the lowest dot product and thus most perpendicular
        basis_vectors = torch.zeros_like(too_close_path_directions)
        basis_vectors.scatter_(
            dim=1,
            index=too_close_path_directions.abs().argmin(dim=-1, keepdim=True),
            value=1,
        )

        # guaranteed perpendicular to too_close_path_directions and nonzero as long as velocity is nonzero
        arbitrary_perpendicular_directions = F.normalize(
            torch.cross(basis_vectors, too_close_path_directions, dim=-1), dim=-1
        )

        # to be used for linear combinations for vertical trials
        alternative_directions = F.normalize(
            torch.cross(
                arbitrary_perpendicular_directions, too_close_path_directions, dim=-1
            ),
            dim=-1,
        )

        n_vertical_trials = 180

        angle = torch.linspace(
            -np.pi / 2,
            np.pi / 2,
            n_vertical_trials,
            device=arbitrary_perpendicular_directions.device,
        ).reshape(1, n_vertical_trials, 1)
        possible_vertical_directions = F.normalize(
            arbitrary_perpendicular_directions.unsqueeze(1) * torch.cos(angle)
            + alternative_directions.unsqueeze(1) * torch.sin(angle),
            dim=-1,
        )

        # ensure that x unit points opposite direction of frames
        x_unit = F.normalize(
            torch.cross(
                possible_vertical_directions,
                too_close_mean_directions.unsqueeze(1),
                dim=-1,
            ),
            dim=-1,
        )
        x_unit_sign = -torch.sign(
            (x_unit * too_close_frames.unsqueeze(1)).sum(dim=-1, keepdim=True)
        )
        possible_vertical_directions *= x_unit_sign

        n_too_close = len(too_close_indices)

        # number processed = n in vertical axis batch * n too close
        # -> n in axis batch = number processed / n too close
        # max number processed (ideal for batch processing) would be
        # total number of trial vertical axes * n too close
        # but it cant be more than batch size
        # also must have minimum axis batch size 1 to get anywhere
        # hence the following line of code makes sense
        axis_batch_step = max(
            1, min(n_vertical_trials * n_too_close, batch_size) // n_too_close
        )

        minimum_residues = []  # best residue attainable for each vertical axis

        for axis_batch_directions in possible_vertical_directions.split(
            axis_batch_step, dim=1
        ):
            # broadcast view pairing each field with each trial direction
            axis_batch_field = too_close_field.unsqueeze(1).expand(
                -1, axis_batch_directions.shape[1], -1, -1
            )
            axis_batch_potential = _calculate_normalized_potential(
                magnetic_field=axis_batch_field,
                vertical_directions=axis_batch_directions,
            )
            axis_batch_inflection_mask = (
                _is_good_vertical_component(
                    magnetic_field=axis_batch_field,
                    vertical_directions=axis_batch_directions,
                )
            ) & (
                torch.abs(axis_batch_potential[..., -1])
                < torch.abs(axis_batch_potential).amax(dim=-1) * 0.1
            )
            axis_batch_min_residue = torch.full(
                axis_batch_inflection_mask.shape,
                torch.inf,
                dtype=axis_batch_directions.dtype,
                device=axis_batch_directions.device,
            )

            if torch.any(axis_batch_inflection_mask):
                axis_batch_gradient = None
                if too_close_gradient is not None:
                    axis_batch_gradient = (
                        too_close_gradient.unsqueeze(1).expand(
                            -1, axis_batch_directions.shape[1], -1, -1, -1
                        )
                    )[axis_batch_inflection_mask]
                axis_batch_min_residue[axis_batch_inflection_mask] = (
                    _minimize_axis_residue(
                        magnetic_field=axis_batch_field[axis_batch_inflection_mask],
                        vertical_directions=axis_batch_directions[
                            axis_batch_inflection_mask
                        ],
                        potential=axis_batch_potential[axis_batch_inflection_mask],
                        n_trial_axes=n_trial_axes,
                        magnetic_field_gradient=axis_batch_gradient,
                        max_minrmsdd_angle=max_minrmsdd_angle,
                    )[1]
                )

            minimum_residues.append(axis_batch_min_residue)

        # looks like [[residue1a, ..., residue1z], [residue2a, ..., residue2z]]
        min_residue = torch.concat(minimum_residues, dim=1)
        assert min_residue.shape == (n_too_close, n_vertical_trials)
        argmin = min_residue.argmin(dim=-1)
        best = torch.take_along_dim(
            possible_vertical_directions, argmin[:, None, None], dim=1
        ).squeeze(1)
        vertical_directions[too_close_indices] = best

    return _is_good_vertical_component(
        magnetic_field=magnetic_field, vertical_directions=vertical_directions
    ), {"vertical_direction": vertical_directions}


@jaxtyped(typechecker=beartype)
def _calculate_normalized_potential(
    *,
    magnetic_field: Float[Tensor, "*batch time 3"],
    vertical_directions: Float[Tensor, "*batch 3"],
) -> Float[Tensor, "*batch time"]:
    # calculate the A array/magnetic flux function/potential using $A(x) = -\int_{x_0}^x B_y dx$
    magnetic_field_y = (magnetic_field @ vertical_directions.unsqueeze(-1)).squeeze(-1)
    unscaled_potential = torch.zeros(
        magnetic_field_y.shape, device=magnetic_field_y.device
    )
    unscaled_potential[..., 1:] = torch.cumulative_trapezoid(magnetic_field_y)

    # use the potential peaks as the inflection points
    inflection_points = unscaled_potential[..., 1:-1].abs().argmax(dim=-1) + 1

    peak_values = unscaled_potential.gather(-1, inflection_points.unsqueeze(-1))
    normalized_potential = unscaled_potential / peak_values

    return normalized_potential


@jaxtyped(typechecker=beartype)
def _is_good_vertical_component(
    *,
    magnetic_field: Float[Tensor, "*batch time 3"],
    vertical_directions: Float[Tensor, "*batch 3"],
) -> Bool[Tensor, "*batch"]:
    magnetic_field_y = torch.einsum(
        "...tc,...c->...t", magnetic_field, vertical_directions
    )

    kernel_size = max(magnetic_field_y.shape[-1] // 10, 1)

    if kernel_size % 2 == 0:
        kernel_size += 1

    # simple moving average
    smoothed = F.avg_pool1d(
        magnetic_field_y,
        kernel_size=kernel_size,
        padding=kernel_size // 2,
        count_include_pad=False,
        stride=1,
    )

    is_sign_change = (torch.diff(torch.sign(smoothed)) != 0).to(torch.long)

    single_stationary_point = torch.sum(is_sign_change, dim=-1) == 1

    return single_stationary_point


@jaxtyped(typechecker=beartype)
def _minimize_axis_residue(
    *,
    magnetic_field: Float[Tensor, "batch time 3"],
    vertical_directions: Float[Tensor, "batch 3"],
    potential: Float[Tensor, "batch time"],
    n_trial_axes: int,
    magnetic_field_gradient: Float[Tensor, "batch time 3 3"] | None,
    max_minrmsdd_angle: float,
) -> tuple[Float[Tensor, "batch 3"], Float[Tensor, " batch"], Float[Tensor, "batch 3"]]:
    """
    returns (optimal_axes, residue, minrmsdd); if magnetic_field_gradient is given,
    only trial axes within max_minrmsdd_angle degrees of the minrmsdd are considered
    (minrmsdd is NaN otherwise)
    """
    # use avg magnetic field as initial guess
    initial_guess = magnetic_field.mean(dim=-2)
    # ensure perpendicular to vertical direction
    initial_guess = (
        initial_guess
        - (initial_guess * vertical_directions).sum(dim=-1, keepdim=True)
        * vertical_directions
    )
    initial_axes = F.normalize(initial_guess, dim=-1)
    # generate trial axes by rotating <B> around the vertical axis (we expect z to be <B> +- 90 degrees around y, since <Bz> should be positive)
    alternative_directions = F.normalize(
        torch.cross(vertical_directions, initial_axes, dim=-1), dim=-1
    )
    angle = torch.linspace(
        -np.pi / 2, np.pi / 2, n_trial_axes, device=initial_axes.device
    ).reshape(1, n_trial_axes, 1)
    trial_axes = F.normalize(
        initial_axes.unsqueeze(1) * torch.cos(angle)
        + alternative_directions.unsqueeze(1) * torch.sin(angle),
        dim=-1,
    )

    # For determining the axis we only use magnetic field data, not gas pressure
    # This is because gas pressure error diff is not affected by rotations about the y axis
    # unlike Bz, which depends on the axis orientation
    # Bz itself is conserved along field lines, and this way we can compare the SIGN of Bz as well
    error_diff_axis = _calculate_residue_map(
        magnetic_field=magnetic_field, trial_axes=trial_axes, potential=potential
    )

    if magnetic_field_gradient is not None:
        axis_minrmsdd = minrmsdd(magnetic_field_gradient)
        # exclude trial axes too far from the minrmsdd
        # abs() since the minrmsdd is only defined up to sign
        cos_angle = torch.abs((trial_axes * axis_minrmsdd.unsqueeze(1)).sum(dim=-1))
        error_diff_axis = torch.where(
            cos_angle >= math.cos(math.radians(max_minrmsdd_angle)),
            error_diff_axis,
            torch.inf,
        )
    else:
        axis_minrmsdd = torch.full_like(initial_axes, torch.nan)

    # select the best orientation
    residue, argmin = error_diff_axis.min(dim=-1)
    index = argmin.view((*argmin.shape, 1, 1)).expand((*argmin.shape, 1, 3))
    optimal_axes = trial_axes.gather(-2, index).squeeze(-2)

    return optimal_axes, residue, axis_minrmsdd


@jaxtyped(typechecker=beartype)
def _calculate_residue_map(
    *,
    magnetic_field: Float[Tensor, "batch time 3"],
    trial_axes: Float[Tensor, "batch trial 3"],
    potential: Float[Tensor, "batch time"],
) -> Float[Tensor, "batch trial"]:
    difference_vectors = torch.stack(
        [
            _calculate_folding_differences(potential, magnetic_field[:, :, i])
            for i in range(3)
        ],
        dim=-1,
    )

    differences = torch.einsum("bsc,bkc->bsk", difference_vectors, trial_axes)
    axial = torch.einsum("btc,bkc->btk", magnetic_field, trial_axes)

    min_axial, max_axial = torch.aminmax(axial, dim=1)
    axial_range = max_axial - min_axial
    error_diff = torch.mean(differences**2, dim=1) ** 0.5 / axial_range

    return error_diff


@jaxtyped(typechecker=beartype)
def _get_frame_quality_mask(
    *,
    frame: Float[Tensor, "batch 3"],
    magnetic_field: Float[Tensor, "batch time 3"],
    velocity: Float[Tensor, "batch time 3"],
    threshold_frame_quality: float,
) -> tuple[Bool[Tensor, " batch"], dict[str, Float[Tensor, " batch"]]]:
    frame_quality = _calculate_frame_quality(
        frame=frame, magnetic_field=magnetic_field, velocity=velocity
    )
    return frame_quality > threshold_frame_quality, {"frame_quality": frame_quality}


@jaxtyped(typechecker=beartype)
def _calculate_frame_quality(
    *,
    frame: Float[Tensor, "batch 3"],
    magnetic_field: Float[Tensor, "batch time 3"],
    velocity: Float[Tensor, "batch time 3"],
) -> Float[Tensor, " batch"]:
    electric_field = -torch.cross(velocity, magnetic_field, dim=-1)

    remaining_electric_field = -torch.cross(
        velocity - frame.unsqueeze(1), magnetic_field, dim=2
    )

    frame_error = (remaining_electric_field**2).sum(dim=2).mean(dim=1) / (
        electric_field**2
    ).sum(dim=2).mean(dim=1)
    frame_quality = torch.sqrt(1 - frame_error)

    return frame_quality


@jaxtyped(typechecker=beartype)
def _find_axes(
    *,
    frame: Float[Tensor, "batch 3"],
    vertical_direction: Float[Tensor, "batch 3"],
    magnetic_field: Float[Tensor, "batch time 3"],
    velocity: Float[Tensor, "batch time 3"],
    density: Float[Tensor, "batch time"],
    gas_pressure: Float[Tensor, "batch time"],
    magnetic_field_gradient: Float[Tensor, "batch time 3 3"] | None,
    threshold_walen_slope: float,
    threshold_flow_field_alignment: float | None,
    threshold_diff: float,
    n_trial_axes: int,
    max_minrmsdd_angle: float,
) -> tuple[
    Bool[Tensor, " batch"],
    dict[str, Float[Tensor, " batch"] | Float[Tensor, "batch 3"]],
]:
    normalized_potential = _calculate_normalized_potential(
        magnetic_field=magnetic_field, vertical_directions=vertical_direction
    )

    axes, axis_residue, minrmsdd_directions = _minimize_axis_residue(
        magnetic_field=magnetic_field,
        vertical_directions=vertical_direction,
        potential=normalized_potential,
        n_trial_axes=n_trial_axes,
        magnetic_field_gradient=magnetic_field_gradient,
        max_minrmsdd_angle=max_minrmsdd_angle,
    )

    axial_component = (magnetic_field * axes[:, None]).sum(-1)

    walen_slope, flow_field_alignment = _calculate_walen_slope(
        frame=frame, magnetic_field=magnetic_field, density=density, velocity=velocity
    )
    walen_slope_mask = torch.abs(walen_slope) <= threshold_walen_slope

    if threshold_flow_field_alignment is not None:
        walen_slope_mask = walen_slope_mask | (
            (torch.abs(flow_field_alignment) >= threshold_flow_field_alignment)
            & (torch.abs(walen_slope) < 0.9)
        )

    alpha = torch.where(
        torch.abs(walen_slope) < threshold_walen_slope, 0, walen_slope**2
    ).unsqueeze(1)

    transverse_pressure = _calculate_transverse_pressure(
        B_magnitude=torch.linalg.norm(magnetic_field, dim=-1),
        B_transverse=axial_component,
        Pgas=gas_pressure,
        alpha=alpha,
    )

    error_diff = _calculate_residue_diff(normalized_potential, transverse_pressure)
    Bz_fluctuation = axial_component - axial_component.mean(dim=-1, keepdim=True)
    pressure_fluctuation = transverse_pressure - transverse_pressure.mean(
        dim=-1, keepdim=True
    )
    potential_fluctuation = normalized_potential - normalized_potential.mean(
        dim=-1, keepdim=True
    )
    Bz_sign = torch.sign(
        (Bz_fluctuation * potential_fluctuation).sum(dim=-1)
        / (potential_fluctuation**2).sum(dim=-1)
    )
    transverse_pressure_sign = torch.sign(
        (pressure_fluctuation * potential_fluctuation).sum(dim=-1)
        / (potential_fluctuation**2).sum(dim=-1)
    )

    # combine all the masks
    mask = (
        walen_slope_mask
        & (axis_residue <= threshold_diff)
        & (error_diff <= threshold_diff)
        & (transverse_pressure_sign == 1)
        & (Bz_sign == 1)
    )

    return mask, {
        "axis": axes,
        "minrmsdd": minrmsdd_directions,
        "residue_diff": error_diff,
        "walen_slope": walen_slope,
        "flow_field_alignment": flow_field_alignment,
    }


@jaxtyped(typechecker=beartype)
def _calculate_walen_slope(
    *,
    frame: Float[Tensor, "batch 3"],
    magnetic_field: Float[Tensor, "batch time 3"],
    density: Float[Tensor, "batch time"],
    velocity: Float[Tensor, "batch time 3"],
) -> tuple[Float[Tensor, " batch"], Float[Tensor, " batch"]]:
    # alfven velocity is calculated based on v_A = |B|/sqrt(n_p m_p mu_0)
    # constant factor 21.8114 assumes B in nT, n_p in cm^-3, v_A in km/s
    alfven_velocity = (magnetic_field / torch.sqrt(density.unsqueeze(-1))) * 21.8114
    alfven_velocity = torch.where(density[:, :, None] == 0, torch.inf, alfven_velocity)

    remaining_flow = velocity - frame.unsqueeze(1)

    # simple linear regression slope with y intercept fixed at 0
    walen_slope = (remaining_flow.flatten(1) * alfven_velocity.flatten(1)).sum(
        dim=1
    ) / (alfven_velocity.flatten(1) ** 2).sum(dim=1)

    field_alignment = (
        F.normalize(
            remaining_flow.flatten(1)
            - remaining_flow.flatten(1).mean(dim=1, keepdim=True),
            dim=1,
        )
        * F.normalize(
            alfven_velocity.flatten(1)
            - alfven_velocity.flatten(1).mean(dim=1, keepdim=True),
            dim=1,
        )
    ).sum(dim=1)

    return walen_slope, field_alignment


@jaxtyped(typechecker=beartype)
def _calculate_transverse_pressure(
    *,
    B_magnitude: Float[Tensor, "batch time"],
    B_transverse: Float[Tensor, "batch time"],
    Pgas: Float[Tensor, "batch time"],
    alpha: Float[Tensor, "batch 1"],
) -> Float[Tensor, "batch time"]:
    transverse_magnetic_pressure = (
        (B_transverse * 1e-9) ** 2 / (2 * 1.25663706212e-6) * 1e9
    )
    isotropic_magnetic_pressure = (
        (B_magnitude * 1e-9) ** 2 / (2 * 1.25663706212e-6) * 1e9
    )
    # calculate $p_t = B_z^2/2mu_0 + p/(1-alpha) + (alpha/(1-alpha)) B^2/2mu_0$
    # since alpha is constant, no need for extra factor of (1 - alpha) used in Chen et al
    # because \del^2 A' = \del^2 ((1 - alpha) A) = (1 - alpha) \del^2 A
    # and dPt'/dA' = (1/(1-alpha))dPt'/dA
    # also, \del^2 A = -\mu_0 j_z for any 2D field, field aligned flow or not,
    # so \del^2 A version of Pt is more useful than the one for \del^2 A'
    transverse_pressure = transverse_magnetic_pressure + (
        Pgas + alpha * isotropic_magnetic_pressure
    ) / (1 - alpha)
    return transverse_pressure


@jaxtyped(typechecker=beartype)
def _validate_map(
    *,
    axis: Float[Tensor, "batch 3"],
    frame: Float[Tensor, "batch 3"],
    walen_slope: Float[Tensor, " batch"],
    magnetic_field: Float[Tensor, "batch time 3"],
    gas_pressure: Float[Tensor, "batch time"],
    nominal_window_length: int,
    sample_spacing: float,
    threshold_fit: float,
    map_resolution: int,
) -> tuple[Bool[Tensor, " batch"], dict[str, Shaped[Tensor, "batch ..."]]]:
    if len(axis) == 0:
        # the reconstruction can't handle an empty batch, so explicitly define the empty-case result
        empty_map = torch.zeros((0, map_resolution, map_resolution), device=axis.device)
        empty_vector_map = torch.zeros(
            (0, map_resolution, map_resolution, 3), device=axis.device
        )
        return torch.zeros(0, dtype=torch.bool, device=axis.device), {
            "map_Az": empty_map,
            "map_B": empty_vector_map,
            "map_J": empty_vector_map,
            "map_core_mask": empty_map.to(torch.bool),
            "residue_fit": torch.zeros(0, device=axis.device),
        }

    reconstructed_map = _generate_map(
        magnetic_field=magnetic_field,
        gas_pressure=gas_pressure,
        axis=axis,
        frame=frame,
        walen_slope=walen_slope,
        nominal_window_length=nominal_window_length,
        sample_spacing=sample_spacing,
        map_resolution=map_resolution,
    )

    y_observed = reconstructed_map.magnetic_potential.shape[-2] // 2

    sign = torch.sign(
        reconstructed_map.magnetic_potential[:, y_observed, :].mean(dim=1)
    )

    mask_fit = reconstructed_map.error_fit <= threshold_fit

    closed_values = torch.abs(
        torch.where(
            reconstructed_map.core_mask,
            reconstructed_map.magnetic_potential * sign[:, None, None],
            torch.nan,
        )
    )
    peak_closed = torch.nan_to_num(closed_values, -torch.inf).flatten(-2).max(dim=-1)
    peak_observed_value = torch.nan_to_num(closed_values, -torch.inf)[
        :, y_observed, :
    ].amax(dim=-1)
    minimum_closed = torch.nan_to_num(closed_values, torch.inf).flatten(-2).min(dim=-1)

    height = torch.any(reconstructed_map.core_mask, dim=-1).sum(dim=-1)
    width = torch.any(reconstructed_map.core_mask, dim=-2).sum(dim=-1)

    closed_current_values = torch.abs(
        torch.where(
            reconstructed_map.core_mask,
            reconstructed_map.current_density_z * sign[:, None, None],
            torch.nan,
        )
    )
    current_at_peak = (
        closed_current_values.flatten(-2)
        .gather(-1, peak_closed.indices.unsqueeze(-1))
        .squeeze(-1)
    )
    current_at_minimum = (
        closed_current_values.flatten(-2)
        .gather(-1, minimum_closed.indices.unsqueeze(-1))
        .squeeze(-1)
    )
    minimum_current = (
        torch.nan_to_num(closed_current_values, torch.inf).flatten(-2).amin(dim=-1)
    )
    maximum_current = (
        torch.nan_to_num(closed_current_values, -torch.inf).flatten(-2).amax(dim=-1)
    )

    mask_current = (current_at_minimum <= minimum_current) & (
        current_at_peak >= maximum_current
    )

    mask_closed = (
        (width >= 5) & (height >= 5) & (minimum_closed.values <= peak_observed_value)
    )

    mask_valid = ~torch.any(
        (
            torch.isnan(reconstructed_map.magnetic_potential)
            | torch.isinf(reconstructed_map.magnetic_potential)
        ).flatten(-2),
        dim=-1,
    )

    return mask_fit & mask_valid & mask_current & mask_closed, {
        "map_Az": reconstructed_map.magnetic_potential,
        "map_B": torch.stack(
            [
                reconstructed_map.magnetic_field_x,
                reconstructed_map.magnetic_field_y,
                reconstructed_map.magnetic_field_z,
            ],
            dim=-1,
        ),
        "map_J": torch.stack(
            [
                reconstructed_map.current_density_x,
                reconstructed_map.current_density_y,
                reconstructed_map.current_density_z,
            ],
            dim=-1,
        ),
        "map_core_mask": reconstructed_map.core_mask,
        "residue_fit": reconstructed_map.error_fit,
    }


@jaxtyped(typechecker=beartype)
def _generate_map(
    *,
    magnetic_field: Float[Tensor, "batch time 3"],
    gas_pressure: Float[Tensor, "batch time"],
    axis: Float[Tensor, "batch 3"],
    frame: Float[Tensor, "batch 3"],
    walen_slope: Float[Tensor, " batch"],
    nominal_window_length: int,
    sample_spacing: float,
    map_resolution: int,
) -> ReconstructedMap:
    alpha = walen_slope**2

    time_elapsed = nominal_window_length * sample_spacing
    dx_dt = torch.linalg.norm(
        frame - (frame * axis).sum(dim=-1, keepdim=True) * axis, dim=-1
    )

    dt = time_elapsed / magnetic_field.shape[-2]
    dx = dx_dt * dt

    rotation = flux_rope_rotation(axis, frame)

    input_B = torch.einsum("bxi,bti->btx", rotation, magnetic_field)

    reconstructed_map = reconstruct_map(
        input_B,
        gas_pressure,
        alpha=alpha,
        sample_spacing=dx,
        poly_order=3,
        resolution=map_resolution,
        pad=0,
    )

    return reconstructed_map
