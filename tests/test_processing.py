import numpy as np
import pytest

from spike_detector.utils.processing import (
    _compute_llr_from_template_bank,
    apply_filter,
    process_cell_simple,
    process_cell_template_matching,
)


@pytest.mark.parametrize(
    ('low', 'high'),
    [
        (None, None),
        (0.0, 0.0),
        (-1.0, 0.0),
        (None, -5.0),
    ],
)
def test_filter_passthrough_requires_both_cutoffs_disabled(low, high):
    trace = np.linspace(-1.0, 1.0, 128)

    filtered = apply_filter(trace, fs=1000.0, low=low, high=high, order=3)

    np.testing.assert_array_equal(filtered, trace)


@pytest.mark.parametrize(
    ('low', 'high'),
    [
        (500.0, None),
        (700.0, 0.0),
        (None, 500.0),
        (0.0, 700.0),
        (100.0, 100.0),
        (200.0, 100.0),
        (np.nan, None),
        (None, np.inf),
        ('not-a-number', None),
    ],
)
def test_invalid_filter_configuration_raises_instead_of_passing_through(low, high):
    trace = np.linspace(-1.0, 1.0, 128)

    with pytest.raises(ValueError):
        apply_filter(trace, fs=1000.0, low=low, high=high, order=3)


@pytest.mark.parametrize('fs', [0.0, -1000.0, np.nan, np.inf, 'not-a-number'])
def test_enabled_filter_requires_valid_sampling_frequency(fs):
    trace = np.linspace(-1.0, 1.0, 128)

    with pytest.raises(ValueError):
        apply_filter(trace, fs=fs, low=10.0, high=100.0, order=3)


def test_valid_filter_is_applied():
    fs = 1000.0
    time_s = np.arange(0.0, 1.0, 1.0 / fs)
    trace = np.sin(2.0 * np.pi * 10.0 * time_s) + np.sin(2.0 * np.pi * 200.0 * time_s)

    filtered = apply_filter(trace, fs=fs, low=5.0, high=100.0, order=3)

    assert filtered.shape == trace.shape
    assert np.all(np.isfinite(filtered))
    assert not np.allclose(filtered, trace)


def test_template_score_has_no_nine_to_ten_template_discontinuity():
    rng = np.random.default_rng(17)
    fs = 5000.0
    offsets = np.arange(41, dtype=float) - 20.0
    template = 5.0 * np.exp(-0.5 * (offsets / 3.0) ** 2)
    trace = rng.normal(0.0, 1.0, 5000)
    event_index = 2500
    trace[event_index - 20:event_index + 21] += template

    score_nine = _compute_llr_from_template_bank(
        trace,
        [template.copy() for _ in range(9)],
        [fs] * 9,
        fs,
    )
    score_ten = _compute_llr_from_template_bank(
        trace,
        [template.copy() for _ in range(10)],
        [fs] * 10,
        fs,
    )

    np.testing.assert_allclose(score_nine, score_ten, rtol=1e-12, atol=1e-12)
    assert np.isfinite(score_ten[event_index])


def test_template_result_distinguishes_missing_ss_templates_from_zero_detections():
    rng = np.random.default_rng(23)
    trace = rng.normal(0.0, 1.0, 1000)
    fs = 1000.0
    offsets = np.arange(21, dtype=float) - 10.0
    cs_template = np.exp(-0.5 * (offsets / 3.0) ** 2)

    result = process_cell_template_matching(
        trace,
        fs,
        template_cs_bank=[cs_template],
        template_ss_bank=[],
        template_cs_fs_bank=[fs],
        template_ss_fs_bank=[],
        negative_going=False,
        cs_low_cut=0.0,
        cs_high_cut=0.0,
        ss_low_cut=0.0,
        ss_high_cut=0.0,
        cs_min_fwhm_ms=0.0,
    )

    assert result['cs_detection_attempted'] is True
    assert result['cs_detection_status'] == 'completed'
    assert result['ss_detection_attempted'] is False
    assert result['ss_detection_status'] == 'not_attempted_missing_template'
    assert result['ss_peaks'].size == 0
    assert np.isnan(result['ss_threshold_used'])


def test_template_result_marks_both_missing_template_channels_not_attempted():
    trace = np.zeros(256, dtype=float)

    result = process_cell_template_matching(
        trace,
        fs=1000.0,
        template_cs_bank=None,
        template_ss_bank=None,
        cs_low_cut=0.0,
        cs_high_cut=0.0,
        ss_low_cut=0.0,
        ss_high_cut=0.0,
        cs_min_fwhm_ms=0.0,
    )

    assert result['cs_detection_attempted'] is False
    assert result['ss_detection_attempted'] is False
    assert result['cs_detection_status'] == 'not_attempted_missing_template'
    assert result['ss_detection_status'] == 'not_attempted_missing_template'
    assert result['cs_peaks'].size == 0
    assert result['ss_peaks'].size == 0


def test_ss_only_template_run_ignores_invalid_unused_cs_filter():
    fs = 200.0
    trace = np.zeros(400, dtype=float)
    ss_template = np.exp(-0.5 * ((np.arange(9, dtype=float) - 4.0) / 1.5) ** 2)

    result = process_cell_template_matching(
        trace,
        fs=fs,
        template_cs_bank=[],
        template_ss_bank=[ss_template],
        template_cs_fs_bank=[],
        template_ss_fs_bank=[fs],
        negative_going=False,
        # This is above the 100-Hz Nyquist limit, but CS is not being run.
        cs_low_cut=0.0,
        cs_high_cut=150.0,
        ss_low_cut=0.0,
        ss_high_cut=0.0,
        cs_min_fwhm_ms=0.0,
    )

    assert result['cs_detection_attempted'] is False
    assert result['ss_detection_attempted'] is True
    assert result['cs_detection_status'] == 'not_attempted_missing_template'
    assert result['ss_detection_status'] == 'completed'


def test_threshold_result_reports_both_channels_completed():
    trace = np.zeros(256, dtype=float)

    result = process_cell_simple(
        trace,
        fs=1000.0,
        negative_going=False,
        cs_low_cut=0.0,
        cs_high_cut=0.0,
        ss_low_cut=0.0,
        ss_high_cut=0.0,
        cs_min_fwhm_ms=0.0,
    )

    assert result['cs_detection_attempted'] is True
    assert result['ss_detection_attempted'] is True
    assert result['cs_detection_status'] == 'completed'
    assert result['ss_detection_status'] == 'completed'


def test_disabled_cs_channel_cannot_filter_or_blank_ss_detection():
    fs = 200.0
    trace = np.zeros(400, dtype=float)
    trace[250] = 10.0

    result = process_cell_simple(
        trace,
        fs=fs,
        negative_going=False,
        # Invalid for this sampling rate, but CS is explicitly disabled.
        cs_low_cut=0.0,
        cs_high_cut=150.0,
        cs_thresh_sigma=1.0,
        cs_min_fwhm_ms=0.0,
        ss_low_cut=0.0,
        ss_high_cut=0.0,
        ss_thresh_sigma=1.0,
        ss_blank_ms=18.0,
        use_preprocessed=True,
        pre_detrended=trace,
        pre_detrended_cs=trace,
        pre_detrended_ss=trace,
        pre_baseline=np.ones_like(trace),
        detect_cs=False,
        detect_ss=True,
    )

    assert result['cs_detection_attempted'] is False
    assert result['cs_detection_status'] == 'not_attempted_disabled'
    assert result['cs_peaks'].size == 0
    assert result['ss_detection_attempted'] is True
    assert 250 in result['ss_peaks']


def test_disabled_ss_channel_ignores_invalid_filter_and_reports_not_attempted():
    fs = 200.0
    trace = np.zeros(400, dtype=float)
    trace[250] = 10.0

    result = process_cell_simple(
        trace,
        fs=fs,
        negative_going=False,
        cs_low_cut=0.0,
        cs_high_cut=0.0,
        cs_thresh_sigma=1.0,
        cs_min_fwhm_ms=0.0,
        # Invalid for this sampling rate, but SS is explicitly disabled.
        ss_low_cut=0.0,
        ss_high_cut=150.0,
        use_preprocessed=True,
        pre_detrended=trace,
        pre_detrended_cs=trace,
        pre_detrended_ss=trace,
        pre_baseline=np.ones_like(trace),
        detect_cs=True,
        detect_ss=False,
    )

    assert result['cs_detection_attempted'] is True
    assert 250 in result['cs_peaks']
    assert result['ss_detection_attempted'] is False
    assert result['ss_detection_status'] == 'not_attempted_disabled'
    assert result['ss_peaks'].size == 0
