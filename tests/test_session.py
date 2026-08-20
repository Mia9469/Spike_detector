import json

import numpy as np
import pandas as pd
import pytest

from spike_detector.utils.session import (
    load_session_path,
    load_table_session_file,
    normalize_time_and_fs,
)


@pytest.mark.parametrize('sampling_rate_hz', [50.0, 100.0, 370.0])
def test_auto_detects_seconds_for_slow_and_population_recordings(sampling_rate_hz):
    time_seconds = np.arange(int(30.0 * sampling_rate_hz), dtype=float) / sampling_rate_hz

    time_legacy, time_ms, fs, mask, provenance = normalize_time_and_fs(
        time_seconds,
        default_fs=1000.0,
        return_provenance=True,
    )

    np.testing.assert_allclose(time_legacy, time_ms)
    np.testing.assert_allclose(time_ms, time_seconds * 1000.0)
    assert fs == pytest.approx(sampling_rate_hz)
    assert np.all(mask)
    assert provenance['resolved_unit'] == 'seconds'
    assert provenance['unit_source'] == 'auto_default_fs'


def test_auto_detects_milliseconds():
    sampling_rate_hz = 50.0
    time_ms_input = np.arange(1500, dtype=float) * (1000.0 / sampling_rate_hz)

    _, time_ms, fs, _, provenance = normalize_time_and_fs(
        time_ms_input,
        default_fs=1000.0,
        return_provenance=True,
    )

    np.testing.assert_allclose(time_ms, time_ms_input)
    assert fs == pytest.approx(sampling_rate_hz)
    assert provenance['resolved_unit'] == 'milliseconds'


@pytest.mark.parametrize(
    ('unit', 'time_values', 'expected_time_ms'),
    [
        (
            'seconds',
            np.array([100.0, 100.0005, 100.0010]),
            np.array([100000.0, 100000.5, 100001.0]),
        ),
        ('ms', np.array([100.0, 100.5, 101.0]), np.array([100.0, 100.5, 101.0])),
    ],
)
def test_explicit_unit_preserves_nonzero_time_origin(unit, time_values, expected_time_ms):
    _, time_ms, fs, _ = normalize_time_and_fs(
        time_values,
        default_fs=1_000_000.0,
        time_unit=unit,
    )

    np.testing.assert_allclose(time_ms, expected_time_ms)
    assert fs == pytest.approx(2000.0)


@pytest.mark.parametrize(
    ('column_name', 'time_values', 'expected_unit', 'expected_fs'),
    [
        ('Time (s)', np.arange(100, dtype=float) / 50.0, 'seconds', 50.0),
        ('elapsed_time_ms', np.arange(100, dtype=float) * 20.0, 'milliseconds', 50.0),
    ],
)
def test_table_loader_uses_time_column_unit_hint(
    tmp_path,
    column_name,
    time_values,
    expected_unit,
    expected_fs,
):
    input_path = tmp_path / 'session.csv'
    pd.DataFrame({column_name: time_values, 'cell_1': np.arange(time_values.size)}).to_csv(
        input_path,
        index=False,
    )

    # This deliberately misleading default proves that the explicit header wins.
    data = load_table_session_file(input_path.as_posix(), default_fs=50_000.0)

    assert data['fs'] == pytest.approx(expected_fs)
    assert data['time_unit'] == expected_unit
    assert data['time_unit_source'] == 'column_header'
    assert data['time_provenance']['column_name'] == column_name


def test_small_timestamp_jitter_is_accepted():
    intervals_seconds = np.array([0.0200, 0.0202, 0.0198, 0.0201, 0.0199])
    time_seconds = np.concatenate(([10.0], 10.0 + np.cumsum(intervals_seconds)))

    _, _, fs, _, provenance = normalize_time_and_fs(
        time_seconds,
        default_fs=50.0,
        time_unit='seconds',
        return_provenance=True,
    )

    assert fs == pytest.approx(50.0)
    assert provenance['max_relative_jitter'] < 0.02


def test_duplicate_timestamps_are_rejected():
    with pytest.raises(ValueError, match='duplicate timestamps'):
        normalize_time_and_fs(
            [0.0, 0.001, 0.001, 0.002],
            time_unit='seconds',
        )


@pytest.mark.parametrize(
    'time_values',
    [
        [0.0, 0.001, 0.002, 0.004, 0.005],
        [0.0, 0.001, 0.0021, 0.0030, 0.0040],
    ],
)
def test_gaps_and_severely_irregular_timestamps_are_rejected(time_values):
    with pytest.raises(ValueError, match='gap|irregular'):
        normalize_time_and_fs(time_values, time_unit='seconds')


def test_nonfinite_timestamps_are_rejected():
    with pytest.raises(ValueError, match='non-finite'):
        normalize_time_and_fs([0.0, 0.001, np.nan, 0.003], time_unit='seconds')


def test_table_loader_rejects_decreasing_time_instead_of_sorting(tmp_path):
    input_path = tmp_path / 'nonmonotonic.csv'
    pd.DataFrame(
        {
            'Time (s)': [0.0, 0.001, 0.003, 0.002],
            'cell_1': [1.0, 2.0, 3.0, 4.0],
        }
    ).to_csv(input_path, index=False)

    with pytest.raises(ValueError, match='decreasing timestamps'):
        load_table_session_file(input_path.as_posix())


def test_table_loader_rejects_wholly_nonnumeric_cell_trace(tmp_path):
    input_path = tmp_path / 'invalid_cell.csv'
    pd.DataFrame(
        {
            'Time (s)': np.arange(100, dtype=float) / 100.0,
            'cell_bad': ['not-a-number'] * 100,
        }
    ).to_csv(input_path, index=False)

    with pytest.raises(ValueError, match='no finite numeric samples for cell_bad'):
        load_table_session_file(input_path.as_posix())


def test_table_loader_records_partial_trace_imputation(tmp_path):
    input_path = tmp_path / 'partial_cell.csv'
    values = np.arange(20, dtype=float)
    values[5] = np.nan
    pd.DataFrame(
        {
            'Time (s)': np.arange(20, dtype=float) / 1000.0,
            'cell_1': values,
        }
    ).to_csv(input_path, index=False)

    data = load_table_session_file(input_path.as_posix())

    expected = np.arange(20, dtype=float)
    expected[5] = 10.0
    np.testing.assert_allclose(data['raw_data'][:, 0], expected)
    assert data['trace_imputation'] == {
        'method': 'column_median',
        'total_replaced': 1,
        'counts_by_cell': {'cell_1': 1},
        'missing_fraction_by_cell': {'cell_1': 0.05},
        'policy_max_missing_fraction': 0.05,
    }


def test_table_loader_rejects_trace_with_only_one_finite_sample(tmp_path):
    input_path = tmp_path / 'one_finite.csv'
    values = np.full(100, np.nan)
    values[17] = 7.0
    pd.DataFrame(
        {
            'Time (s)': np.arange(100, dtype=float) / 100.0,
            'cell_bad': values,
        }
    ).to_csv(input_path, index=False)

    with pytest.raises(ValueError, match='fewer than 2 finite numeric samples for cell_bad'):
        load_table_session_file(input_path.as_posix())


def test_table_loader_rejects_trace_above_missing_fraction_policy(tmp_path):
    input_path = tmp_path / 'too_many_missing.csv'
    values = np.arange(100, dtype=float)
    values[:6] = np.nan
    pd.DataFrame(
        {
            'Time (s)': np.arange(100, dtype=float) / 100.0,
            'cell_bad': values,
        }
    ).to_csv(input_path, index=False)

    with pytest.raises(ValueError, match='missing fraction exceeds 5.0% for cell_bad'):
        load_table_session_file(input_path.as_posix())


def test_npz_loader_preserves_time_origin_and_validates_saved_fs(tmp_path):
    input_path = tmp_path / 'session_analyzed.npz'
    time_ms = 125.0 + np.arange(16, dtype=float) * 0.5
    raw_data = np.column_stack((np.arange(16, dtype=float), np.arange(16, dtype=float) + 1))
    source_provenance = {
        'resolved_unit': 'seconds',
        'unit_source': 'column_header',
        'column_name': 'Time (s)',
    }
    trace_imputation = {
        'method': 'column_median',
        'total_replaced': 1,
        'counts_by_cell': {'cell_1': 1, 'cell_2': 0},
    }
    np.savez_compressed(
        input_path,
        time_ms=time_ms,
        raw_data=raw_data,
        cell_names=np.array(['cell_1', 'cell_2']),
        fs=2000.0,
        source_time_unit=np.asarray('seconds'),
        source_time_unit_source=np.asarray('column_header'),
        time_provenance_json=json.dumps(source_provenance),
        trace_imputation_json=json.dumps(trace_imputation),
    )

    data = load_session_path(input_path.as_posix())

    np.testing.assert_array_equal(data['time_ms'], time_ms)
    np.testing.assert_array_equal(data['raw_data'], raw_data)
    assert data['fs'] == pytest.approx(2000.0)
    assert data['time_unit'] == 'seconds'
    assert data['time_unit_source'] == 'column_header'
    assert data['time_provenance']['column_name'] == 'Time (s)'
    reload_validation = data['time_provenance']['npz_reload_validation']
    assert reload_validation['resolved_unit'] == 'milliseconds'
    assert reload_validation['unit_source'] == 'npz_time_ms_key'
    assert reload_validation['stored_fs_hz'] == pytest.approx(2000.0)
    assert data['trace_imputation'] == trace_imputation


def test_npz_loader_rejects_timestamp_fs_mismatch(tmp_path):
    input_path = tmp_path / 'bad_fs_analyzed.npz'
    np.savez_compressed(
        input_path,
        time_ms=np.arange(16, dtype=float),
        raw_data=np.zeros((16, 1), dtype=float),
        cell_names=np.array(['cell_1']),
        fs=2000.0,
    )

    with pytest.raises(ValueError, match='Inconsistent sampling rate'):
        load_session_path(input_path.as_posix())


def test_npz_loader_rejects_nonfinite_raw_trace(tmp_path):
    input_path = tmp_path / 'bad_trace_analyzed.npz'
    raw_data = np.zeros((16, 1), dtype=float)
    raw_data[5, 0] = np.nan
    np.savez_compressed(
        input_path,
        time_ms=np.arange(16, dtype=float),
        raw_data=raw_data,
        cell_names=np.array(['cell_1']),
        fs=1000.0,
    )

    with pytest.raises(ValueError, match='only finite numeric samples'):
        load_session_path(input_path.as_posix())


def test_directory_loader_rejects_multiple_analyzed_npz_candidates(tmp_path):
    for name, value in (('z_analyzed.npz', 9.0), ('a_analyzed.npz', 1.0)):
        np.savez_compressed(
            tmp_path / name,
            time_ms=np.arange(16, dtype=float),
            raw_data=np.full((16, 1), value, dtype=float),
            cell_names=np.array(['cell_1']),
            fs=1000.0,
        )

    with pytest.raises(ValueError, match='Multiple analyzed NPZ files found'):
        load_session_path(tmp_path.as_posix())
