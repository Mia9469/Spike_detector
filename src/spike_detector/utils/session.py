import os
import glob
import json
import re
import numpy as np
import pandas as pd


_MAX_RELATIVE_TIME_JITTER = 0.05
_MAX_TRACE_MISSING_FRACTION = 0.05


def _npz_scalar_text(npz, key):
    """Read an optional scalar text field from an open NPZ archive."""
    if key not in npz.files:
        return None
    value = np.asarray(npz[key])
    if value.size != 1:
        raise ValueError(f'NPZ field {key!r} must contain exactly one value.')
    scalar = value.reshape(-1)[0]
    if isinstance(scalar, bytes):
        try:
            scalar = scalar.decode('utf-8')
        except UnicodeDecodeError as exc:
            raise ValueError(f'NPZ field {key!r} is not valid UTF-8 text.') from exc
    return str(scalar)


def _list_table_files_in_dir(folder_path):
    files = []
    try:
        for name in os.listdir(folder_path):
            fp = os.path.join(folder_path, name)
            if not os.path.isfile(fp):
                continue
            ext = os.path.splitext(name)[1].lower()
            if ext in {'.xlsx', '.csv'}:
                files.append(fp)
    except Exception:
        return []
    return sorted(files)


def _canonical_time_unit(time_unit):
    unit = 'auto' if time_unit is None else str(time_unit).strip().lower()
    aliases = {
        'auto': 'auto',
        's': 'seconds',
        'sec': 'seconds',
        'secs': 'seconds',
        'second': 'seconds',
        'seconds': 'seconds',
        'ms': 'milliseconds',
        'msec': 'milliseconds',
        'msecs': 'milliseconds',
        'millisecond': 'milliseconds',
        'milliseconds': 'milliseconds',
    }
    if unit not in aliases:
        raise ValueError(
            f'Unsupported time unit {time_unit!r}; expected "auto", "seconds", or "ms".'
        )
    return aliases[unit]


def _time_unit_hint_from_column_name(column_name):
    """Return a canonical unit when a table header contains an explicit hint."""
    text = str(column_name).strip().lower().replace('µ', 'u').replace('μ', 'u')
    tokens = re.findall(r'[a-z]+', text)
    millisecond_tokens = {'ms', 'msec', 'msecs', 'millisecond', 'milliseconds'}
    second_tokens = {'s', 'sec', 'secs', 'second', 'seconds'}
    if any(token in millisecond_tokens for token in tokens):
        return 'milliseconds'
    if any(token in second_tokens for token in tokens):
        return 'seconds'
    return None


def normalize_time_and_fs(
    time_vec_raw,
    default_fs=1000.0,
    time_unit='auto',
    return_provenance=False,
    time_unit_source=None,
    max_relative_jitter=_MAX_RELATIVE_TIME_JITTER,
):
    """Validate a time axis, convert it to milliseconds, and infer sampling rate.

    ``time_unit`` can be explicit (``seconds``/``s`` or ``milliseconds``/``ms``).
    In ``auto`` mode, both interpretations are evaluated and the sampling rate
    closest to ``default_fs`` on a multiplicative (log) scale is selected.

    The historical four-value return signature is retained.  Set
    ``return_provenance=True`` to append a fifth dictionary describing the unit
    decision and time-axis validation.
    """
    requested_unit = _canonical_time_unit(time_unit)
    try:
        expected_fs = float(default_fs)
    except Exception as exc:
        raise ValueError(f'Invalid default sampling rate: {default_fs!r}.') from exc
    if not np.isfinite(expected_fs) or expected_fs <= 0:
        raise ValueError(
            f'Default sampling rate must be finite and positive, got {default_fs!r}.'
        )

    raw = np.asarray(time_vec_raw, dtype=float).ravel()
    mask_valid = np.isfinite(raw)
    if raw.size < 2:
        raise ValueError('Time axis must contain at least 2 samples.')
    if not np.all(mask_valid):
        bad_count = int(np.sum(~mask_valid))
        raise ValueError(f'Time axis contains {bad_count} non-finite sample(s).')

    diffs = np.diff(raw)
    if np.any(diffs <= 0):
        if np.any(diffs == 0):
            raise ValueError(
                'Time axis must be strictly increasing; duplicate timestamps were found.'
            )
        raise ValueError(
            'Time axis must be strictly increasing; decreasing timestamps were found.'
        )

    median_dt_input = float(np.median(diffs))
    if not np.isfinite(median_dt_input) or median_dt_input <= 0:
        raise ValueError('Time axis has an invalid median sampling interval.')

    try:
        jitter_limit = float(max_relative_jitter)
    except Exception as exc:
        raise ValueError(
            f'Invalid maximum relative time jitter: {max_relative_jitter!r}.'
        ) from exc
    if not np.isfinite(jitter_limit) or jitter_limit < 0:
        raise ValueError('Maximum relative time jitter must be finite and non-negative.')

    # Include a scale-aware floating-point tolerance so large non-zero time
    # origins do not turn harmless representation error into apparent jitter.
    fp_atol = max(
        abs(median_dt_input) * 1e-9,
        np.finfo(float).eps * max(1.0, float(np.max(np.abs(raw)))) * 16.0,
    )
    deviations = np.abs(diffs - median_dt_input)
    relative_jitter = deviations / max(abs(median_dt_input), fp_atol)
    max_observed_jitter = float(np.max(relative_jitter))
    if np.any(deviations > (jitter_limit * abs(median_dt_input) + fp_atol)):
        largest_dt = float(np.max(diffs))
        if largest_dt >= 1.5 * median_dt_input:
            raise ValueError(
                'Time axis contains a gap or dropped sample: '
                f'maximum interval is {largest_dt:.9g}, median is {median_dt_input:.9g}.'
            )
        raise ValueError(
            'Time axis is too irregular: '
            f'maximum relative interval jitter is {100.0 * max_observed_jitter:.3g}% '
            f'(allowed {100.0 * jitter_limit:.3g}%).'
        )

    candidate_fs = {
        'seconds': 1.0 / median_dt_input,
        'milliseconds': 1000.0 / median_dt_input,
    }
    if requested_unit == 'auto':
        scores = {
            unit: abs(float(np.log(fs_candidate / expected_fs)))
            for unit, fs_candidate in candidate_fs.items()
        }
        resolved_unit = min(scores, key=scores.get)
        resolved_source = time_unit_source or 'auto_default_fs'
    else:
        scores = None
        resolved_unit = requested_unit
        resolved_source = time_unit_source or 'explicit_argument'

    scale_to_ms = 1000.0 if resolved_unit == 'seconds' else 1.0
    time_vec_ms = raw * scale_to_ms
    fs = float(candidate_fs[resolved_unit])
    provenance = {
        'requested_unit': requested_unit,
        'resolved_unit': resolved_unit,
        'unit_source': resolved_source,
        'default_fs_hz': expected_fs,
        'candidate_fs_hz': {key: float(value) for key, value in candidate_fs.items()},
        'auto_log_distance': (
            None if scores is None else {key: float(value) for key, value in scores.items()}
        ),
        'median_dt_input': median_dt_input,
        'median_dt_ms': float(median_dt_input * scale_to_ms),
        'max_relative_jitter': max_observed_jitter,
        'allowed_relative_jitter': jitter_limit,
        'n_samples': int(raw.size),
    }

    # Both historical time-vector outputs now consistently carry milliseconds.
    result = (time_vec_ms, time_vec_ms, fs, mask_valid)
    if return_provenance:
        return result + (provenance,)
    return result


def load_table_session_file(file_path, default_fs=1000.0, time_unit='auto'):
    if file_path.lower().endswith('.xlsx'):
        try:
            df = pd.read_excel(file_path, sheet_name='Sheet1', engine='openpyxl')
        except Exception:
            # Fallback to first sheet when Sheet1 is absent or malformed.
            df = pd.read_excel(file_path, engine='openpyxl')
    elif file_path.lower().endswith('.csv'):
        df = pd.read_csv(file_path)
    else:
        raise ValueError(f'Unsupported file type: {file_path}')

    if df is None or int(df.shape[1]) < 2:
        raise ValueError(
            f'Invalid table format in {os.path.basename(file_path)}: '
            'expected at least 2 columns (time + >=1 cell trace).'
        )

    time_column_name = str(df.columns[0])
    time_unit_hint = _time_unit_hint_from_column_name(time_column_name)
    requested_time_unit = _canonical_time_unit(time_unit)
    if requested_time_unit != 'auto':
        resolved_request = requested_time_unit
        unit_source = 'explicit_argument'
    elif time_unit_hint:
        resolved_request = time_unit_hint
        unit_source = 'column_header'
    else:
        resolved_request = 'auto'
        unit_source = 'auto_default_fs'
    time_vec_raw = pd.to_numeric(df.iloc[:, 0], errors='coerce').to_numpy(dtype=float)
    cell_names = [str(name) for name in df.columns[1:].tolist()]
    if any(not name.strip() for name in cell_names):
        raise ValueError(
            f'Invalid table format in {os.path.basename(file_path)}: '
            'cell trace columns must have non-empty names.'
        )
    if len(set(cell_names)) != len(cell_names):
        raise ValueError(
            f'Invalid table format in {os.path.basename(file_path)}: '
            'cell trace column names must be unique.'
        )
    raw_matrix_full = (
        df.iloc[:, 1:].apply(pd.to_numeric, errors='coerce').to_numpy(dtype=float)
    )
    try:
        _, time_vec_ms, fs, mask_valid, time_provenance = normalize_time_and_fs(
            time_vec_raw,
            default_fs=default_fs,
            time_unit=resolved_request,
            return_provenance=True,
            time_unit_source=unit_source,
        )
    except ValueError as exc:
        raise ValueError(
            f'Invalid time column in {os.path.basename(file_path)} ({time_column_name!r}): {exc}'
        ) from exc
    time_provenance['column_name'] = time_column_name

    if raw_matrix_full.ndim != 2 or raw_matrix_full.shape[1] < 1:
        raise ValueError(
            f'Invalid table format in {os.path.basename(file_path)}: '
            'no valid cell trace columns were found.'
        )

    if np.sum(mask_valid) < 2:
        raise ValueError(
            f'Invalid time column in {os.path.basename(file_path)}: '
            'need at least 2 valid numeric time samples.'
        )

    raw_matrix_full = raw_matrix_full[mask_valid, :]

    # Reject nonnumeric or substantially incomplete traces instead of silently
    # turning them into plausible-looking zero-event cells. Median filling is
    # restricted to sparse gaps and is recorded for downstream audit.
    finite_mask = np.isfinite(raw_matrix_full)
    finite_counts = np.sum(finite_mask, axis=0)
    invalid_columns = np.flatnonzero(finite_counts == 0)
    if invalid_columns.size:
        names = ', '.join(cell_names[int(index)] for index in invalid_columns[:10])
        if invalid_columns.size > 10:
            names += f', ... and {invalid_columns.size - 10} more'
        raise ValueError(
            f'Invalid cell trace data in {os.path.basename(file_path)}: '
            f'no finite numeric samples for {names}.'
        )

    insufficient_columns = np.flatnonzero(finite_counts < 2)
    if insufficient_columns.size:
        names = ', '.join(
            cell_names[int(index)] for index in insufficient_columns[:10]
        )
        if insufficient_columns.size > 10:
            names += f', ... and {insufficient_columns.size - 10} more'
        raise ValueError(
            f'Invalid cell trace data in {os.path.basename(file_path)}: '
            f'fewer than 2 finite numeric samples for {names}.'
        )

    imputation_counts = np.sum(~finite_mask, axis=0).astype(int)
    missing_fractions = imputation_counts.astype(float) / float(raw_matrix_full.shape[0])
    excessive_missing = np.flatnonzero(
        missing_fractions > (_MAX_TRACE_MISSING_FRACTION + 1e-12)
    )
    if excessive_missing.size:
        descriptions = []
        for index in excessive_missing[:10]:
            descriptions.append(
                f'{cell_names[int(index)]} '
                f'({int(imputation_counts[index])}/{raw_matrix_full.shape[0]}, '
                f'{100.0 * missing_fractions[index]:.1f}%)'
            )
        if excessive_missing.size > 10:
            descriptions.append(f'... and {excessive_missing.size - 10} more')
        raise ValueError(
            f'Invalid cell trace data in {os.path.basename(file_path)}: '
            f'missing fraction exceeds {100.0 * _MAX_TRACE_MISSING_FRACTION:.1f}% for '
            + ', '.join(descriptions)
            + '. Select a cleaner source file rather than imputing most of a trace.'
        )
    if np.any(imputation_counts > 0):
        finite_only = np.where(finite_mask, raw_matrix_full, np.nan)
        col_med = np.nanmedian(finite_only, axis=0)
        bad = ~finite_mask
        raw_matrix_full[bad] = col_med[np.where(bad)[1]]
    trace_imputation = {
        'method': 'column_median',
        'total_replaced': int(np.sum(imputation_counts)),
        'counts_by_cell': {
            name: int(count)
            for name, count in zip(cell_names, imputation_counts)
        },
        'missing_fraction_by_cell': {
            name: float(fraction)
            for name, fraction in zip(cell_names, missing_fractions)
        },
        'policy_max_missing_fraction': float(_MAX_TRACE_MISSING_FRACTION),
    }

    return {
        'time_ms': time_vec_ms,
        'raw_data': raw_matrix_full,
        'cell_names': cell_names,
        'fs': fs,
        'time_unit': time_provenance['resolved_unit'],
        'time_unit_source': time_provenance['unit_source'],
        'time_provenance': time_provenance,
        'trace_imputation': trace_imputation,
        'session_path': file_path,
    }


def _load_npz_session_file(file_path, default_fs=1000.0):
    with np.load(file_path, allow_pickle=True) as npz:
        required = {'time_ms', 'raw_data', 'cell_names', 'fs'}
        missing = sorted(required.difference(npz.files))
        if missing:
            raise ValueError(
                f'Invalid analyzed NPZ {os.path.basename(file_path)}: '
                f'missing required field(s): {", ".join(missing)}.'
            )
        time_raw = np.asarray(npz['time_ms'], dtype=float).ravel()
        raw_data = np.asarray(npz['raw_data'], dtype=float)
        cell_names = list(npz['cell_names'])
        stored_fs = float(npz['fs'])
        stored_source_unit = _npz_scalar_text(npz, 'source_time_unit')
        stored_source = _npz_scalar_text(npz, 'source_time_unit_source')
        stored_provenance_json = _npz_scalar_text(npz, 'time_provenance_json')
        stored_trace_imputation_json = _npz_scalar_text(npz, 'trace_imputation_json')

    stored_provenance = None
    if stored_provenance_json is not None:
        try:
            stored_provenance = json.loads(stored_provenance_json)
        except json.JSONDecodeError as exc:
            raise ValueError(
                f'Invalid time provenance in {os.path.basename(file_path)}: '
                'time_provenance_json is not valid JSON.'
            ) from exc
        if not isinstance(stored_provenance, dict):
            raise ValueError(
                f'Invalid time provenance in {os.path.basename(file_path)}: '
                'time_provenance_json must encode an object.'
            )

    trace_imputation = {}
    if stored_trace_imputation_json is not None:
        try:
            trace_imputation = json.loads(stored_trace_imputation_json)
        except json.JSONDecodeError as exc:
            raise ValueError(
                f'Invalid trace imputation provenance in {os.path.basename(file_path)}: '
                'trace_imputation_json is not valid JSON.'
            ) from exc
        if not isinstance(trace_imputation, dict):
            raise ValueError(
                f'Invalid trace imputation provenance in {os.path.basename(file_path)}: '
                'trace_imputation_json must encode an object.'
            )

    provenance_unit = (
        stored_provenance.get('resolved_unit')
        if stored_provenance is not None
        else None
    )
    source_unit = stored_source_unit or provenance_unit or 'milliseconds'
    try:
        source_unit = _canonical_time_unit(source_unit)
    except ValueError as exc:
        raise ValueError(
            f'Invalid source time unit in {os.path.basename(file_path)}: {source_unit!r}.'
        ) from exc
    if source_unit == 'auto':
        raise ValueError(
            f'Invalid source time unit in {os.path.basename(file_path)}: '
            'saved provenance must contain a resolved unit.'
        )
    if stored_source_unit is not None and provenance_unit is not None:
        try:
            canonical_provenance_unit = _canonical_time_unit(provenance_unit)
        except ValueError as exc:
            raise ValueError(
                f'Invalid source time unit in {os.path.basename(file_path)}: '
                f'{provenance_unit!r}.'
            ) from exc
        if canonical_provenance_unit != source_unit:
            raise ValueError(
                f'Inconsistent source time provenance in {os.path.basename(file_path)}: '
                f'source_time_unit={stored_source_unit!r}, '
                f'time_provenance_json resolved_unit={provenance_unit!r}.'
            )
    source = (
        stored_source
        or (
            stored_provenance.get('unit_source')
            if stored_provenance is not None
            else None
        )
        or 'npz_time_ms_key'
    )

    try:
        _, time_ms, inferred_fs, _, time_provenance = normalize_time_and_fs(
            time_raw,
            default_fs=stored_fs if np.isfinite(stored_fs) and stored_fs > 0 else default_fs,
            time_unit='milliseconds',
            return_provenance=True,
            time_unit_source='npz_time_ms_key',
        )
    except ValueError as exc:
        raise ValueError(
            f'Invalid time_ms in {os.path.basename(file_path)}: {exc}'
        ) from exc

    if not np.isfinite(stored_fs) or stored_fs <= 0:
        raise ValueError(
            f'Invalid sampling rate in {os.path.basename(file_path)}: {stored_fs!r}.'
        )
    fs_relative_error = abs(inferred_fs - stored_fs) / stored_fs
    if fs_relative_error > _MAX_RELATIVE_TIME_JITTER:
        raise ValueError(
            f'Inconsistent sampling rate in {os.path.basename(file_path)}: '
            f'saved fs={stored_fs:.9g} Hz, timestamps imply {inferred_fs:.9g} Hz.'
        )
    if raw_data.ndim != 2 or raw_data.shape[1] < 1:
        raise ValueError(
            f'Invalid raw_data in {os.path.basename(file_path)}: '
            'expected a 2-D samples-by-cells array.'
        )
    if not np.all(np.isfinite(raw_data)):
        raise ValueError(
            f'Invalid raw_data in {os.path.basename(file_path)}: '
            'analyzed traces must contain only finite numeric samples.'
        )
    if raw_data.shape[0] != time_ms.size:
        raise ValueError(
            f'Length mismatch in {os.path.basename(file_path)}: '
            f'{time_ms.size} timestamps for {raw_data.shape[0]} raw-data rows.'
        )
    if len(cell_names) != raw_data.shape[1]:
        raise ValueError(
            f'Cell-name mismatch in {os.path.basename(file_path)}: '
            f'{len(cell_names)} names for {raw_data.shape[1]} raw-data columns.'
        )
    normalized_cell_names = [str(name) for name in cell_names]
    if any(not name.strip() for name in normalized_cell_names):
        raise ValueError(
            f'Invalid cell names in {os.path.basename(file_path)}: '
            'names must be non-empty.'
        )
    if len(set(normalized_cell_names)) != len(normalized_cell_names):
        raise ValueError(
            f'Invalid cell names in {os.path.basename(file_path)}: '
            'names must be unique.'
        )
    cell_names = normalized_cell_names

    reload_validation = dict(time_provenance)
    reload_validation.update({
        'stored_fs_hz': stored_fs,
        'stored_fs_relative_error': float(fs_relative_error),
    })
    if stored_provenance is None:
        time_provenance = reload_validation
    else:
        time_provenance = dict(stored_provenance)
        time_provenance['npz_reload_validation'] = reload_validation
    return {
        'time_ms': time_ms,
        'raw_data': raw_data,
        'cell_names': cell_names,
        'fs': inferred_fs,
        'time_unit': source_unit,
        'time_unit_source': source,
        'time_provenance': time_provenance,
        'trace_imputation': trace_imputation,
        'session_path': file_path,
    }


def load_session_path(session_path, default_fs=1000.0, time_unit='auto'):
    if os.path.isfile(session_path):
        if session_path.lower().endswith('.npz'):
            return _load_npz_session_file(session_path, default_fs=default_fs)
        if session_path.lower().endswith('.xlsx') or session_path.lower().endswith('.csv'):
            return load_table_session_file(
                session_path,
                default_fs=default_fs,
                time_unit=time_unit,
            )
        raise ValueError(f'Unsupported file: {session_path}')

    npz_files = sorted(glob.glob(os.path.join(session_path, '*_analyzed.npz')))
    # Also check the centralised spike_detection/ folder in the parent directory
    if not npz_files:
        parent = os.path.dirname(session_path)
        sd_dir = os.path.join(parent, 'spike_detection')
        folder_name = os.path.basename(session_path)
        candidate = os.path.join(sd_dir, folder_name + '_analyzed.npz')
        if os.path.isfile(candidate):
            npz_files = [candidate]
        else:
            # try any matching prefix in spike_detection/
            npz_files = sorted(glob.glob(os.path.join(sd_dir, folder_name + '*_analyzed.npz')))
    if len(npz_files) > 1:
        names = ', '.join(os.path.basename(path) for path in npz_files[:10])
        if len(npz_files) > 10:
            names += f', ... and {len(npz_files) - 10} more'
        raise ValueError(
            f'Multiple analyzed NPZ files found for {session_path}: {names}. '
            'Select the exact NPZ file instead of the containing directory.'
        )
    if len(npz_files) == 1:
        return _load_npz_session_file(npz_files[0], default_fs=default_fs)

    table_files = _list_table_files_in_dir(session_path)
    if not table_files:
        raise FileNotFoundError(f'No .npz, .xlsx, or .csv found in {session_path}')

    data = load_table_session_file(
        table_files[0],
        default_fs=default_fs,
        time_unit=time_unit,
    )
    data['session_path'] = session_path
    return data
