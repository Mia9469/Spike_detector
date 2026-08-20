"""
GUI for preprocessing and inspecting voltage imaging sessions.
Cross-platform (Mac/Windows) PyQt GUI that loads session folders containing
either analyzed NPZ files (created by your notebook) or raw Excel traces.

Features:
- Select master folder containing session files
- List and load sessions (npz or xlsx)
- Visualize raw traces, baseline, CS/SS streams, and detected spikes
- Adjustable detection parameters (thresholds, filter bands, smoothing)
- Compute and show simple spike statistics (rates, SNR, FWHM summary)
- Export current figure as vector image (SVG or PDF)

Dependencies:
- PyQt5 (or PySide6 as fallback)
- numpy, scipy, pandas, matplotlib

Install with pip if needed:
pip install pyqt5 numpy scipy pandas matplotlib

Run:
python gui_preprocess.py

"""

import copy
import hashlib
import os
import sys
import glob
import json
import tempfile
from datetime import datetime
import numpy as np
import pandas as pd
from scipy.ndimage import percentile_filter
import matplotlib
matplotlib.use('QtAgg')
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure

# PyQt6-only target for packaging/release
from PyQt6 import QtWidgets, QtCore, QtGui
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QFileDialog, QMessageBox, QColorDialog
from PyQt6.QtGui import QColor

from .utils.processing import (
    TEMPLATE_TARGET_FS,
    _build_parallel_template_banks,
    _filter_peaks_by_reference,
    _resample_template_to_fs,
    apply_filter,
    apply_frame_processing,
    compute_event_snrs,
    get_interpolated_wave,
    get_wave_stats,
    process_cell_simple,
    process_cell_template_matching,
    _select_event_bank,
)
from .utils.denoise import default_denoise_config, adaptive_wavelet_denoise
from .utils.session import load_session_path
from .utils.export import save_figure_with_dialog
from .utils.stats import mean_std_count

APP_VERSION = '3.5.46'

# Orientation compatibility helper (works across PyQt6 / PySide6)
try:
    # PyQt6/PySide6: prefer Qt.Orientation.Horizontal
    ORIENT_HORIZONTAL = Qt.Orientation.Horizontal
except Exception:
    try:
        ORIENT_HORIZONTAL = QtCore.Qt.Orientation.Horizontal
    except Exception:
        try:
            ORIENT_HORIZONTAL = QtCore.Qt.Horizontal
        except Exception:
            # fallback integer (least preferred)
            ORIENT_HORIZONTAL = 1

# Alignment compatibility (AlignTop)
try:
    ALIGN_TOP = Qt.AlignTop
except Exception:
    try:
        ALIGN_TOP = QtCore.Qt.AlignTop
    except Exception:
        try:
            ALIGN_TOP = QtCore.Qt.AlignmentFlag.AlignTop
        except Exception:
            # fallback integer
            ALIGN_TOP = 1


def _get_screen_scale():
    """Return a scale factor based on the primary screen devicePixelRatio or logical DPI.
    Falls back to 1.0 when information is unavailable. This helps adapt sizes across
    different display resolutions and Windows scaling settings.
    """
    try:
        app = QtWidgets.QApplication.instance()
        if app is None:
            return 1.0
        screen = app.primaryScreen()
        if screen is None:
            return 1.0

        try:
            logical_dpi = float(screen.logicalDotsPerInch())
        except Exception:
            logical_dpi = 96.0
        try:
            dpr = float(screen.devicePixelRatio())
        except Exception:
            dpr = 1.0

        if sys.platform == 'darwin':
            # Keep macOS behavior unchanged (already tuned visually).
            return 1.0

        # Windows/Linux: account for OS display scaling from logical DPI.
        dpi_scale = logical_dpi / 96.0 if logical_dpi > 0 else 1.0
        scale = max(dpi_scale, dpr, 1.0)
        return float(max(0.9, min(2.0, scale)))
    except Exception:
        return 1.0

# QSizePolicy compatibility: resolve Expanding/Fixed across bindings
try:
    SIZEPOLICY_EXPANDING = QtWidgets.QSizePolicy.Expanding
    SIZEPOLICY_FIXED = QtWidgets.QSizePolicy.Fixed
except Exception:
    try:
        SIZEPOLICY_EXPANDING = QtWidgets.QSizePolicy.Policy.Expanding
        SIZEPOLICY_FIXED = QtWidgets.QSizePolicy.Policy.Fixed
    except Exception:
        try:
            SIZEPOLICY_EXPANDING = QtWidgets.QSizePolicy.Policy.Expanding.value
            SIZEPOLICY_FIXED = QtWidgets.QSizePolicy.Policy.Fixed.value
        except Exception:
            SIZEPOLICY_EXPANDING = 1
            SIZEPOLICY_FIXED = 0


def _scaled_size(px_w, px_h):
    """Scale a (width,height) pair by the detected screen scale factor and return ints."""
    try:
        # Keep top-level window sizes in logical pixels and let Qt handle DPI scaling.
        # This avoids oversized windows on Windows high-DPI displays.
        return max(1, int(round(float(px_w)))), max(1, int(round(float(px_h))))
    except Exception:
        return px_w, px_h


def _make_figure(width, height, dpi=100):
    """Create a matplotlib Figure with reduced font sizes (approx. 4x smaller)
    to avoid overly large text on high-DPI displays. Uses a temporary rc_context
    so global rcParams are not permanently changed.
    """
    # Create a standard Figure and rely on native Qt6 font/DPI handling.
    return Figure(figsize=(width, height), dpi=dpi)


def _get_linewidth(base=1.0):
    """Return an adaptive line width scaled with screen DPI.
    Ensures lines are thicker on high-DPI displays and not too thin on low-DPI.
    """
    try:
        s = _get_screen_scale()
        user_scale = float(globals().get('_USER_LINEWIDTH_SCALE', 1.0))
        lw = float(base) * user_scale * (1.0 + 0.20 * max(0.0, s - 1.0))
        return float(max(0.5, lw))
    except Exception:
        return float(1.0)


_USER_LINEWIDTH_SCALE = 1.0


def _set_user_linewidth_scale(scale):
    try:
        globals()['_USER_LINEWIDTH_SCALE'] = float(max(0.2, min(5.0, float(scale))))
    except Exception:
        globals()['_USER_LINEWIDTH_SCALE'] = 1.0


def _scale_font(base=10):
    """Scale font size mildly on high-DPI displays while keeping macOS unchanged."""
    try:
        s = _get_screen_scale()
        return int(round(float(base) * (1.0 + 0.15 * max(0.0, s - 1.0))))
    except Exception:
        return base


def _stats_window_ms(spike_type):
    """Per-type waveform window used for SNR/FWHM statistics.

    Keep this centralized so summary text and Spike Statistics viewer stay aligned.
    """
    return 100.0 if str(spike_type).upper() == 'CS' else 50.0


def _set_frame_hline(frame):
    """Set a QFrame to horizontal line shape in a binding-compatible way."""
    try:
        frame.setFrameShape(QtWidgets.QFrame.HLine)
        return
    except Exception:
        pass
    try:
        frame.setFrameShape(QtWidgets.QFrame.Shape.HLine)
        return
    except Exception:
        pass
    try:
        # PySide/PyQt variants where enum has .value
        frame.setFrameShape(QtWidgets.QFrame.HLine.value)
        return
    except Exception:
        pass
    try:
        # fallback: set a thin line by adjusting frame style
        frame.setLineWidth(1)
    except Exception:
        pass


_DETECTION_CONTROL_BINDINGS = (
    ('CS_LOW_CUT_HZ', 'spin_cs_low', 'value', 'setValue', 'float'),
    ('CS_HIGH_CUT_HZ', 'spin_cs_high', 'value', 'setValue', 'float'),
    ('CS_THRESHOLD_SIGMA', 'spin_cs_thresh', 'value', 'setValue', 'float'),
    ('CS_FILTER_ORDER', 'spin_cs_order', 'value', 'setValue', 'int'),
    ('SS_LOW_CUT_HZ', 'spin_ss_low', 'value', 'setValue', 'float'),
    ('SS_HIGH_CUT_HZ', 'spin_ss_high', 'value', 'setValue', 'float'),
    ('SS_THRESHOLD_SIGMA', 'spin_ss_thresh', 'value', 'setValue', 'float'),
    ('SS_MIN_DIST_MS', 'spin_ss_mind', 'value', 'setValue', 'float'),
    ('SS_BLANK_MS', 'spin_ss_blank', 'value', 'setValue', 'float'),
    ('SS_FILTER_ORDER', 'spin_ss_order', 'value', 'setValue', 'int'),
    ('FRAME_PROCESSING_MODE', 'combo_frame_processing', 'currentText', 'setCurrentText', 'str'),
    ('TEMPLATE_MATCH_METHOD', 'combo_template_method', 'currentText', 'setCurrentText', 'str'),
    ('TEMPLATE_PARALLEL', 'chk_template_parallel', 'isChecked', 'setChecked', 'bool'),
    ('TEMPLATE_CS_SIGMA', 'spin_template_cs_sigma', 'value', 'setValue', 'float'),
    ('TEMPLATE_SS_SIGMA', 'spin_template_ss_sigma', 'value', 'setValue', 'float'),
    ('LOCAL_BASELINE', 'chk_local_baseline', 'isChecked', 'setChecked', 'bool'),
    ('LOCAL_BASELINE_SS_MS', 'spin_local_ss_ms', 'value', 'setValue', 'float'),
    ('LOCAL_BASELINE_CS_MS', 'spin_local_cs_ms', 'value', 'setValue', 'float'),
    ('DETECTION_OVERRIDE', 'chk_detection_override', 'isChecked', 'setChecked', 'bool'),
    ('DENOISE_ENABLED', 'chk_denoise', 'isChecked', 'setChecked', 'bool'),
)


def _coerce_control_value(value, value_type):
    if value_type == 'bool':
        if isinstance(value, str):
            normalized = value.strip().lower()
            if normalized in {'true', '1', 'yes', 'on'}:
                return True
            if normalized in {'false', '0', 'no', 'off', ''}:
                return False
            raise ValueError(f'Invalid boolean setting: {value!r}')
        return bool(value)
    if value_type == 'int':
        return int(value)
    if value_type == 'float':
        return float(value)
    if value_type == 'str':
        return str(value)
    raise ValueError(f'Unsupported control value type: {value_type!r}')


def _sync_control_bindings_to_params(owner, params, bindings=_DETECTION_CONTROL_BINDINGS):
    """Copy the current GUI control values into the parameter dictionary."""
    for param_name, attr_name, getter_name, _, value_type in bindings:
        widget = getattr(owner, attr_name, None)
        if widget is None:
            continue
        getter = getattr(widget, getter_name)
        params[param_name] = _coerce_control_value(getter(), value_type)


def _apply_params_to_control_bindings(owner, params, bindings=_DETECTION_CONTROL_BINDINGS):
    """Apply parameters to GUI controls without signal-driven write-back races."""
    for param_name, attr_name, _, setter_name, value_type in bindings:
        if param_name not in params:
            continue
        widget = getattr(owner, attr_name, None)
        if widget is None:
            continue
        previous_block_state = None
        if hasattr(widget, 'blockSignals'):
            previous_block_state = widget.blockSignals(True)
        try:
            setter = getattr(widget, setter_name)
            setter(_coerce_control_value(params[param_name], value_type))
        finally:
            if previous_block_state is not None:
                widget.blockSignals(previous_block_state)


def _validated_time_axis_ms(time_ms, n_samples):
    """Return a finite 1-D time axis matching the signal sample count."""
    axis = np.asarray(time_ms, dtype=float)
    expected = int(n_samples)
    if axis.ndim != 1:
        raise ValueError(f'time_ms must be one-dimensional, got shape {axis.shape}.')
    if axis.size != expected:
        raise ValueError(f'time_ms has {axis.size} samples; raw_data has {expected}.')
    if not np.all(np.isfinite(axis)):
        raise ValueError('time_ms contains non-finite values.')
    return axis


def _validated_peak_indices(peaks, n_samples, spike_type):
    """Return integer, in-bounds peak indices or fail before exporting times."""
    values = np.asarray(peaks)
    if values.size == 0:
        return np.empty(0, dtype=np.intp)
    try:
        numeric = np.asarray(values, dtype=float).ravel()
    except (TypeError, ValueError) as exc:
        raise ValueError(f'{spike_type} peak indices are not numeric.') from exc
    if not np.all(np.isfinite(numeric)):
        raise ValueError(f'{spike_type} peak indices contain non-finite values.')
    rounded = np.rint(numeric)
    if not np.all(numeric == rounded):
        raise ValueError(f'{spike_type} peak indices must be integers.')
    indices = rounded.astype(np.intp)
    limit = int(n_samples)
    invalid = indices[(indices < 0) | (indices >= limit)]
    if invalid.size:
        preview = ', '.join(str(int(v)) for v in invalid[:5])
        raise IndexError(f'{spike_type} peak indices out of bounds for {limit} samples: {preview}')
    return indices


def _result_channel_attempted(result, spike_type):
    """Return whether a result represents a completed channel analysis.

    Older in-memory results did not include status fields, so they retain the
    historical assumption that both channels were run.  New template-matching
    results explicitly distinguish an unrun channel from a completed zero count.
    """
    if not isinstance(result, dict):
        return False
    prefix = str(spike_type).strip().lower()
    attempted_key = f'{prefix}_detection_attempted'
    status_key = f'{prefix}_detection_status'
    if attempted_key in result:
        return bool(result[attempted_key])
    if status_key in result:
        return str(result[status_key]).strip().lower().startswith('completed')
    return True


def _result_channel_not_run_message(result, spike_type):
    """Return a viewer label for an explicitly unrun event channel."""
    label = str(spike_type).strip().upper()
    if _result_channel_attempted(result, label):
        return None
    status = str(
        result.get(f'{label.lower()}_detection_status', 'not_run')
        if isinstance(result, dict)
        else 'not_run'
    ).strip().lower()
    if 'missing_template' in status:
        return f'{label} not run: template missing'
    return f'{label} not run: {status.replace("_", " ")}'


def _effective_detection_params(params, detection_method, two_step):
    """Freeze the parameters that actually drove a detection run."""
    effective = dict(params)
    effective['DETECTION_METHOD'] = str(detection_method)
    effective['TWO_STEP_ENABLED'] = bool(two_step)
    return effective


def _freeze_template_store(template_store):
    """Deep-copy the template banks used by a run before GUI events can mutate them."""
    source = template_store if isinstance(template_store, dict) else {}
    return copy.deepcopy({
        key: list(source.get(key, []))
        for key in (
            'cs_templates',
            'ss_templates',
            'fs_cs',
            'fs_ss',
            'cs_sources',
            'ss_sources',
        )
    })


def _template_store_provenance(template_store):
    """Describe and hash the exact template inputs frozen for a run."""
    store = template_store if isinstance(template_store, dict) else {}
    result = {}
    for label, bank_key, fs_key, sources_key in (
        ('CS', 'cs_templates', 'fs_cs', 'cs_sources'),
        ('SS', 'ss_templates', 'fs_ss', 'ss_sources'),
    ):
        bank = list(store.get(bank_key, []))
        fs_bank = list(store.get(fs_key, []))
        source_paths = [str(value) for value in store.get(sources_key, [])]
        sources = []
        for source_path in source_paths:
            source_record = {
                'basename': os.path.basename(source_path),
                'sha256': None,
            }
            if os.path.isfile(source_path):
                try:
                    digest = hashlib.sha256()
                    with open(source_path, 'rb') as stream:
                        for block in iter(lambda: stream.read(1024 * 1024), b''):
                            digest.update(block)
                    source_record['sha256'] = digest.hexdigest()
                except OSError:
                    source_record['sha256'] = None
            sources.append(source_record)

        templates = []
        for index, template in enumerate(bank):
            waveform = np.ascontiguousarray(
                np.asarray(template, dtype='<f8').ravel()
            )
            fs_value = fs_bank[index] if index < len(fs_bank) else np.nan
            try:
                fs_hz = float(fs_value)
            except (TypeError, ValueError):
                fs_hz = np.nan
            templates.append({
                'index': int(index),
                'n_samples': int(waveform.size),
                'fs_hz': fs_hz if np.isfinite(fs_hz) else None,
                'waveform_sha256': hashlib.sha256(waveform.tobytes()).hexdigest(),
            })
        result[label] = {
            'count': len(templates),
            'templates': templates,
            'sources': sources,
        }
    return result


def _template_bank_object_array(values):
    """Return a one-dimensional object array without stacking equal-length waves."""
    items = [] if values is None else list(values)
    result = np.empty(len(items), dtype=object)
    for index, value in enumerate(items):
        result[index] = np.asarray(value, dtype=float).copy()
    return result


def _session_has_complete_detection_results(data):
    """Return True only for an entirely completed, viewer-safe detection run."""
    if not isinstance(data, dict) or data.get('detection_run_ok') is not True:
        return False
    results = data.get('results', [])
    return isinstance(results, (list, tuple)) and any(
        isinstance(result, dict) for result in results
    )


def _invalidate_detection_session(data, error=None):
    """Remove partial/stale detection outputs after a failed session run."""
    if not isinstance(data, dict):
        return
    data['detection_run_ok'] = False
    data['detection_run_error'] = None if error is None else str(error)
    data['results'] = []
    data['spike_times_cs'] = []
    data['spike_times_ss'] = []
    data['cs_detection_attempted'] = []
    data['ss_detection_attempted'] = []
    data['cs_detection_status'] = []
    data['ss_detection_status'] = []
    for key in (
        'processed_raw_data',
        'baseline_traces',
        'analysis_settings',
        'detection_run_context',
    ):
        data.pop(key, None)


def _instantaneous_rates_hz(peaks, time_ms, spike_type):
    """Compute event-to-event rates from recorded timestamps, not index/fs."""
    axis_values = np.asarray(time_ms, dtype=float).ravel()
    axis = _validated_time_axis_ms(axis_values, axis_values.size)
    indices = _validated_peak_indices(peaks, axis.size, spike_type)
    if indices.size < 2:
        return np.empty(0, dtype=float)
    event_times_ms = np.sort(axis[indices])
    intervals_ms = np.diff(event_times_ms)
    intervals_ms = intervals_ms[np.isfinite(intervals_ms) & (intervals_ms > 0)]
    if intervals_ms.size == 0:
        return np.empty(0, dtype=float)
    rates = 1000.0 / intervals_ms
    return rates[np.isfinite(rates)]


def _show_preview_error_status(owner, message):
    """Show a preview error while remembering the status text it replaced."""
    if owner is None:
        return
    try:
        status_bar = owner.statusBar()
        if not getattr(owner, '_preview_error_status_message', None):
            owner._preview_error_previous_status = status_bar.currentMessage()
        owner._preview_error_status_message = str(message)
        status_bar.showMessage(str(message))
    except Exception:
        pass


def _clear_preview_error_status(owner):
    """Restore the prior status once a preview error no longer applies."""
    if owner is None:
        return
    message = getattr(owner, '_preview_error_status_message', None)
    if not message:
        return
    try:
        status_bar = owner.statusBar()
        if status_bar.currentMessage() == message:
            previous = getattr(owner, '_preview_error_previous_status', '')
            if previous:
                status_bar.showMessage(str(previous))
            else:
                status_bar.clearMessage()
    except Exception:
        pass
    owner._preview_error_status_message = None
    owner._preview_error_previous_status = None


def _new_staging_path(final_path):
    """Create an empty staging file beside its final output target."""
    target = os.path.abspath(os.fspath(final_path))
    directory = os.path.dirname(target)
    suffix = os.path.splitext(target)[1] or '.tmp'
    descriptor, staged_path = tempfile.mkstemp(
        dir=directory,
        prefix=f'.{os.path.basename(target)}.staging-',
        suffix=suffix,
    )
    os.close(descriptor)
    return staged_path


def _atomic_publish_files(staged_to_final):
    """Publish a group of staged files together, restoring old files on error."""
    pairs = [(os.fspath(staged), os.fspath(final)) for staged, final in staged_to_final]
    if not pairs:
        raise ValueError('At least one staged output is required.')
    final_paths = [os.path.abspath(final) for _, final in pairs]
    if len(set(final_paths)) != len(final_paths):
        raise ValueError('Final output paths must be unique.')
    for staged, _ in pairs:
        if not os.path.isfile(staged):
            raise FileNotFoundError(f'Staged output is missing: {staged}')

    backups = {}
    published = []
    try:
        for _, final in pairs:
            if not os.path.exists(final):
                continue
            descriptor, backup = tempfile.mkstemp(
                dir=os.path.dirname(os.path.abspath(final)),
                prefix=f'.{os.path.basename(final)}.rollback-',
            )
            os.close(descriptor)
            try:
                os.replace(final, backup)
            except Exception:
                try:
                    os.remove(backup)
                except OSError:
                    pass
                raise
            backups[final] = backup

        for staged, final in pairs:
            os.replace(staged, final)
            published.append(final)
    except Exception as publish_error:
        rollback_errors = []
        for final in reversed(published):
            try:
                if os.path.exists(final):
                    os.remove(final)
            except OSError as exc:
                rollback_errors.append(f'could not remove {final}: {exc}')
        for final, backup in reversed(list(backups.items())):
            try:
                if os.path.exists(final):
                    os.remove(final)
                if os.path.exists(backup):
                    os.replace(backup, final)
            except OSError as exc:
                rollback_errors.append(f'could not restore {final} from {backup}: {exc}')
        if rollback_errors:
            raise RuntimeError(
                'Output publication failed and rollback was incomplete: '
                + '; '.join(rollback_errors)
            ) from publish_error
        raise
    else:
        for backup in backups.values():
            try:
                os.remove(backup)
            except OSError:
                pass
    finally:
        for staged, _ in pairs:
            try:
                if os.path.exists(staged):
                    os.remove(staged)
            except OSError:
                pass


def _write_atomic_npz_and_json(npz_target, json_target, npz_payload, json_payload):
    """Write the paired result archive and settings sidecar before publishing either."""
    staged_npz = _new_staging_path(npz_target)
    staged_json = _new_staging_path(json_target)
    try:
        np.savez_compressed(staged_npz, **dict(npz_payload))
        with open(staged_json, 'w', encoding='utf-8') as stream:
            json.dump(json_payload, stream, indent=2)
        _atomic_publish_files(
            [(staged_npz, npz_target), (staged_json, json_target)]
        )
    finally:
        for staged in (staged_npz, staged_json):
            try:
                if os.path.exists(staged):
                    os.remove(staged)
            except OSError:
                pass



# Core signal-processing helpers are imported from utils.processing above.
# Keep only GUI-specific presentation/statistics helpers in this module.

def _event_fwhm_from_trace(trace, peak_idx, fs, window_ms):
    try:
        arr = np.asarray(trace, dtype=float).ravel()
        p = int(peak_idx)
        half_win = int((float(window_ms) / 2.0) * float(fs) / 1000.0)
        if half_win < 2 or p - half_win < 0 or p + half_win > arr.size:
            return np.nan
        wave = arr[p - half_win:p + half_win]
        if wave.size != 2 * half_win:
            return np.nan
        _, interp = get_interpolated_wave(wave, fs)
        t_d = np.linspace(-float(window_ms) / 2.0, float(window_ms) / 2.0, len(interp))
        _, fwhm = get_wave_stats(interp, t_d)
        if np.isfinite(fwhm) and fwhm > 0:
            return float(fwhm)
    except Exception:
        pass
    return np.nan



# -------------------- GUI Application --------------------
class PlotCanvas(FigureCanvas):
    def __init__(self, parent=None, width=6, height=4, dpi=100):
        # Create figure with reduced fonts for high-DPI safety
        fig = _make_figure(width, height, dpi=dpi)
        self.ax = fig.add_subplot(111)
        super().__init__(fig)
        self.setParent(parent)
        try:
            self.setSizePolicy(QtWidgets.QSizePolicy(SIZEPOLICY_EXPANDING, SIZEPOLICY_EXPANDING))
            self.updateGeometry()
        except Exception:
            pass
        fig.tight_layout()


class MainWindow(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(f'Spike detector V{APP_VERSION}')
        self.resize(*_scaled_size(1150, 700))

        # State
        self.master_folder = ''
        self.sessions = []  # list of session paths
        self.session_names = []
        self.loaded_sessions = {}  # session_name: data dict
        self.selected_session = None
        self.selected_cell = 0
        self._denoise_cache = {}
        self._detection_running = False
        self._last_session_load_failures = []

        # Baseline correction params
        self.baseline_params = {
            'method': 'Median',  # 'Disable', 'Percentile', 'Median'
            'window_ms': 30.0,
            'percentile': 20.0,
        }

        # Color scheme
        self.colors = {
            'raw': '#333333',
            'baseline': '#FFC20A',
        }

        # Detection params (defaults)
        self.params = {
            'NEGATIVE_GOING': True,
            'DETECTION_METHOD': 'Threshold',
            'DETECTION_OVERRIDE': False,
            'CS_LOW_CUT_HZ': 0.0,
            'CS_HIGH_CUT_HZ': 150.0,
            'CS_THRESHOLD_SIGMA': 6.0,
            'CS_MIN_DIST_MS': 25.0,
            'CS_MIN_FWHM_MS': 4.0,
            'SS_LOW_CUT_HZ': 0.0,
            'SS_HIGH_CUT_HZ': 0.0,
            'SS_THRESHOLD_SIGMA': 2.5,
            'SS_MIN_DIST_MS': 4.0,
            'SS_BLANK_MS': 18.0,
            'INITIAL_BLANK_MS': 150.0,
            'CS_FILTER_ORDER': 4,
            'SS_FILTER_ORDER': 4,
            'FRAME_PROCESSING_MODE': 'Rolling average',
            'TEMPLATE_CS_WINDOW_MS': 30.0,
            'TEMPLATE_SS_WINDOW_MS': 8.0,
            'TEMPLATE_MATCH_METHOD': 'LLR Probability Vector',
            'TEMPLATE_PARALLEL': False,
            'TEMPLATE_CS_SIGMA': 6.0,
            'TEMPLATE_SS_SIGMA': 4.0,
            'LOCAL_BASELINE': False,
            'LOCAL_BASELINE_SS_MS': 50.0,
            'LOCAL_BASELINE_CS_MS': 200.0,
            'DENOISE_ENABLED': False,
            'DENOISE_APPLY_TO_CS': False,
            'DENOISE_F_MIN_HZ': 3.0,
            'DENOISE_F_MAX_HZ': 1000.0,
            'DENOISE_N_FREQS': 72,
            'DENOISE_MAX_CLUSTERS': 20,
            'DENOISE_MIN_CLUSTERS': 2,
            'DENOISE_MAX_PCA_COMPONENTS': 20,
            'DENOISE_THRESHOLD_SIGMA': 1.5,
            'DENOISE_ATTENUATION_MIN': 0.25,
            'DENOISE_SOFT_THRESHOLD': False,
            'DENOISE_MOVING_CYCLES': 1.0,
            'DENOISE_MAX_TIMEPOINTS_FOR_CLUSTERING': 10000,
            'DENOISE_EVENT_REFINE_ENABLED': True,
            'DENOISE_EVENT_REFINE_WINDOW_MS': 20.0,
            'DENOISE_EVENT_REFINE_SIGMA': 2.0,
            'DENOISE_EVENT_REFINE_PC1_Z_CUTOFF': -0.5,
            'DENOISE_EVENT_REFINE_ATTENUATION': 0.6,
            'LINE_WIDTH_SCALE': 0.7,
            'RAW_SCALE_BAR_UNIT': 'Sigma',
            'STATS_CS_BG_ALPHA': 0.3,
            'STATS_SS_BG_ALPHA': 0.003,
            }
        _set_user_linewidth_scale(self.params.get('LINE_WIDTH_SCALE', 0.7))

        # Template banks (each can be loaded from one file or a folder)
        self.template_store = {
            'cs_templates': [],
            'ss_templates': [],
            'fs_cs': [],
            'fs_ss': [],
            'cs_sources': [],
            'ss_sources': [],
        }

        # Interactive selection state on main plot
        self.template_selection_active = False
        self.template_selection_type = 'CS'
        self.template_selection_window_ms = 30.0
        self.template_selected_segments = {'CS': [], 'SS': []}
        self.template_selected_intervals_ms = {'CS': [], 'SS': []}
        self.btn_select_templates = None
        self.btn_abort_templates = None

        # Currently loaded data (for single-session views)
        self.data = None

        self._build_ui()

    def _build_ui(self):
        central = QtWidgets.QWidget()
        self.setCentralWidget(central)

        # --- Upper block: Controls ---
        upper_layout = QtWidgets.QHBoxLayout()

        # Folder/session controls (compact folded list using QComboBox)
        vbox_left = QtWidgets.QVBoxLayout()
        vbox_left.setSpacing(2)
        btn_folder = QtWidgets.QPushButton('Select Folder')
        btn_folder.clicked.connect(self.select_folder)
        # place folder button on its own line
        h_folder = QtWidgets.QHBoxLayout()
        h_folder.addWidget(btn_folder)
        vbox_left.addLayout(h_folder)
        # session selector on its own line (between folder and cell selection)
        h_session = QtWidgets.QHBoxLayout()
        h_session.addWidget(QtWidgets.QLabel('Session:'))
        self.list_sessions = QtWidgets.QComboBox()
        # connect later; use currentIndexChanged without argument handling
        self.list_sessions.currentIndexChanged.connect(self.on_session_select)
        h_session.addWidget(self.list_sessions)
        vbox_left.addLayout(h_session)
        # cell selector inline
        h_cell = QtWidgets.QHBoxLayout()
        h_cell.addWidget(QtWidgets.QLabel('Cell:'))
        self.combo_cell = QtWidgets.QComboBox()
        self.combo_cell.currentIndexChanged.connect(self.on_cell_change)
        h_cell.addWidget(self.combo_cell)
        vbox_left.addLayout(h_cell)
        # keep compact, add to upper layout later
        # upper_layout.addLayout(vbox_left)

        # Baseline correction controls
        vbox_mid = QtWidgets.QVBoxLayout()
        vbox_mid.setSpacing(2)

        self.combo_baseline_method = QtWidgets.QComboBox()
        self.combo_baseline_method.addItems(['Disable', 'Percentile', 'Median'])
        self.combo_baseline_method.setCurrentText(self.baseline_params['method'])
        self.combo_baseline_method.currentTextChanged.connect(self.on_baseline_param_change)
        h_method = QtWidgets.QHBoxLayout()
        h_method.addWidget(QtWidgets.QLabel('Baseline correction method:'))
        h_method.addWidget(self.combo_baseline_method)
        vbox_mid.addLayout(h_method)
        self.spin_baseline_window = QtWidgets.QDoubleSpinBox(); self.spin_baseline_window.setRange(1.0, 1000.0); self.spin_baseline_window.setValue(self.baseline_params['window_ms'])
        self.spin_baseline_window.setSuffix(' ms')
        self.spin_baseline_window.valueChanged.connect(self.on_baseline_param_change)
        h_window = QtWidgets.QHBoxLayout()
        h_window.addWidget(QtWidgets.QLabel('Baseline correction window:'))
        h_window.addWidget(self.spin_baseline_window)
        vbox_mid.addLayout(h_window)
        self.spin_baseline_percentile = QtWidgets.QDoubleSpinBox(); self.spin_baseline_percentile.setRange(0.0, 100.0); self.spin_baseline_percentile.setValue(self.baseline_params['percentile'])
        self.spin_baseline_percentile.setSuffix(' %')
        self.spin_baseline_percentile.valueChanged.connect(self.on_baseline_param_change)
        h_percentile = QtWidgets.QHBoxLayout()
        h_percentile.addWidget(QtWidgets.QLabel('Percentile:'))
        h_percentile.addWidget(self.spin_baseline_percentile)
        vbox_mid.addLayout(h_percentile)
        # Option to show baseline-corrected result (moved to full-width control row)
        self.chk_show_baseline = QtWidgets.QCheckBox('Baseline correction')
        self.chk_show_baseline.setChecked(False)
        self.chk_show_baseline.stateChanged.connect(self.update_plot)
        # Note: baseline / filter visualization checkboxes are placed
        # in the full-width control row below the separator (see controls_h)
        self.combo_frame_processing = QtWidgets.QComboBox()
        self.combo_frame_processing.addItems(['Rolling average', 'Downsampling frames'])
        self.combo_frame_processing.setCurrentText(str(self.params.get('FRAME_PROCESSING_MODE', 'Rolling average')))
        self.combo_frame_processing.currentTextChanged.connect(self.on_frame_processing_mode_changed)
        h_frame_mode = QtWidgets.QHBoxLayout()
        h_frame_mode.addWidget(QtWidgets.QLabel('Frame processing:'))
        h_frame_mode.addWidget(self.combo_frame_processing)
        vbox_mid.addLayout(h_frame_mode)
        # Averaging (frames) applied to visualization and detection
        self.spin_avg_frames = QtWidgets.QSpinBox(); self.spin_avg_frames.setRange(0, 500); self.spin_avg_frames.setValue(0)
        self.spin_avg_frames.valueChanged.connect(self.update_plot)
        h_avg = QtWidgets.QHBoxLayout()
        h_avg.addWidget(QtWidgets.QLabel('Averaging frames (0 = off):'))
        h_avg.addWidget(self.spin_avg_frames)
        vbox_mid.addLayout(h_avg)
        h_denoise = QtWidgets.QHBoxLayout()
        self.chk_denoise = QtWidgets.QCheckBox('Denoise')
        self.chk_denoise.setChecked(bool(self.params.get('DENOISE_ENABLED', False)))
        self.chk_denoise.stateChanged.connect(self.on_denoise_toggle)
        self.btn_denoise_settings = QtWidgets.QPushButton('Denoise settings')
        self.btn_denoise_settings.clicked.connect(self.open_denoising_settings)
        h_denoise.addWidget(self.chk_denoise)
        h_denoise.addWidget(self.btn_denoise_settings)
        vbox_mid.addLayout(h_denoise)
        self.lbl_denoise_status = QtWidgets.QLabel('Denoise: OFF')
        vbox_mid.addWidget(self.lbl_denoise_status)
        # put baseline controls into middle column
        # upper_layout.addLayout(vbox_mid)
        # Raw trace visualization controls (grouped)
        vbox_right = QtWidgets.QVBoxLayout()
        vbox_right.setSpacing(2)
        # Title removed: separator provides sufficient visual grouping
        # Time slider + window controls replace start/end numeric boxes
        self.slider_time = QtWidgets.QSlider()
        self.slider_time.setOrientation(ORIENT_HORIZONTAL)
        self.slider_time.setMinimum(0)
        self.slider_time.setMaximum(1000)
        self.slider_time.setValue(0)
        self.slider_time.valueChanged.connect(self.on_slider_time_changed)
        self.spin_window = QtWidgets.QDoubleSpinBox(); self.spin_window.setRange(1.0, 1e6); self.spin_window.setValue(500.0)
        self.spin_window.setSuffix(' ms')
        self.spin_window.valueChanged.connect(self.on_window_changed)
        # Note: time/window/Y-range controls are placed in a dedicated full-width
        # control row below the upper settings (see main layout), not inside
        # the right-side column. Keep widgets created here but do not add them
        # to this column to avoid duplicates.
        self.spin_zoom = QtWidgets.QDoubleSpinBox(); self.spin_zoom.setRange(0.0, 1e6); self.spin_zoom.setValue(0.0)
        self.spin_zoom.valueChanged.connect(self.update_plot)
        # Visualization checkboxes (created here so they exist when placed in control row)
        self.chk_show_cs = QtWidgets.QCheckBox('CS filter')
        self.chk_show_cs.setChecked(False)
        self.chk_show_cs.toggled.connect(self._on_chk_cs_toggled)
        self.chk_show_ss = QtWidgets.QCheckBox('SS filter')
        self.chk_show_ss.setChecked(False)
        self.chk_show_ss.toggled.connect(self._on_chk_ss_toggled)
        # Detection controls (CS/SS) added into main window (third column)
        vbox_right.addWidget(QtWidgets.QLabel('CS / SS Detection Settings'))
        self.spin_cs_low = QtWidgets.QDoubleSpinBox(); self.spin_cs_low.setRange(0.0, 5000.0); self.spin_cs_low.setValue(self.params.get('CS_LOW_CUT_HZ',0.0))
        self.spin_cs_low.valueChanged.connect(lambda v: (self.params.update({'CS_LOW_CUT_HZ': float(v)}), self.update_plot()))
        vbox_right.addWidget(QtWidgets.QLabel('CS low cut (Hz, 0=off):'))
        vbox_right.addWidget(self.spin_cs_low)
        self.spin_cs_high = QtWidgets.QDoubleSpinBox(); self.spin_cs_high.setRange(0.0, 5000.0); self.spin_cs_high.setValue(self.params.get('CS_HIGH_CUT_HZ',150.0))
        self.spin_cs_high.valueChanged.connect(lambda v: (self.params.update({'CS_HIGH_CUT_HZ': float(v)}), self.update_plot()))
        vbox_right.addWidget(QtWidgets.QLabel('CS high cut (Hz, 0=off):'))
        vbox_right.addWidget(self.spin_cs_high)
        self.spin_cs_thresh = QtWidgets.QDoubleSpinBox(); self.spin_cs_thresh.setRange(0.01,50.0); self.spin_cs_thresh.setDecimals(3); self.spin_cs_thresh.setSingleStep(0.05); self.spin_cs_thresh.setValue(self.params.get('CS_THRESHOLD_SIGMA',6.0))
        self.spin_cs_thresh.valueChanged.connect(lambda v: (self.params.update({'CS_THRESHOLD_SIGMA': float(v)}), self.update_plot()))
        vbox_right.addWidget(QtWidgets.QLabel('CS threshold (σ):'))
        vbox_right.addWidget(self.spin_cs_thresh)
        # CS filter order (default 4)
        self.spin_cs_order = QtWidgets.QSpinBox(); self.spin_cs_order.setRange(1, 8); self.spin_cs_order.setValue(self.params.get('CS_FILTER_ORDER', 4))
        self.spin_cs_order.valueChanged.connect(lambda v: (self.params.update({'CS_FILTER_ORDER': int(v)}), self.update_plot()))
        h_cs_order_init = QtWidgets.QHBoxLayout()
        h_cs_order_init.addWidget(QtWidgets.QLabel('CS filter order:'))
        h_cs_order_init.addWidget(self.spin_cs_order)
        vbox_right.addLayout(h_cs_order_init)
        # CS min dist moved to Advanced Settings (SettingsDialog)

        self.spin_ss_low = QtWidgets.QDoubleSpinBox(); self.spin_ss_low.setRange(0.0,5000.0); self.spin_ss_low.setValue(self.params.get('SS_LOW_CUT_HZ',0.0))
        self.spin_ss_low.valueChanged.connect(lambda v: (self.params.update({'SS_LOW_CUT_HZ': float(v)}), self.update_plot()))
        vbox_right.addWidget(QtWidgets.QLabel('SS low cut (Hz, 0=off):'))
        vbox_right.addWidget(self.spin_ss_low)
        self.spin_ss_high = QtWidgets.QDoubleSpinBox(); self.spin_ss_high.setRange(0.0,5000.0); self.spin_ss_high.setValue(self.params.get('SS_HIGH_CUT_HZ',0.0))
        self.spin_ss_high.valueChanged.connect(lambda v: (self.params.update({'SS_HIGH_CUT_HZ': float(v)}), self.update_plot()))
        vbox_right.addWidget(QtWidgets.QLabel('SS high cut (Hz, 0=off):'))
        vbox_right.addWidget(self.spin_ss_high)
        self.spin_ss_thresh = QtWidgets.QDoubleSpinBox(); self.spin_ss_thresh.setRange(0.01,50.0); self.spin_ss_thresh.setDecimals(3); self.spin_ss_thresh.setSingleStep(0.05); self.spin_ss_thresh.setValue(self.params.get('SS_THRESHOLD_SIGMA',2.5))
        self.spin_ss_thresh.valueChanged.connect(lambda v: (self.params.update({'SS_THRESHOLD_SIGMA': float(v)}), self.update_plot()))
        vbox_right.addWidget(QtWidgets.QLabel('SS threshold (σ):'))
        vbox_right.addWidget(self.spin_ss_thresh)
        # SS filter order (applies to both HP and LP in SS bandpass)
        self.spin_ss_order = QtWidgets.QSpinBox(); self.spin_ss_order.setRange(1, 8); self.spin_ss_order.setValue(self.params.get('SS_FILTER_ORDER', 4))
        self.spin_ss_order.valueChanged.connect(lambda v: (self.params.update({'SS_FILTER_ORDER': int(v)}), self.update_plot()))
        h_ss_order_init = QtWidgets.QHBoxLayout()
        h_ss_order_init.addWidget(QtWidgets.QLabel('SS filter order:'))
        h_ss_order_init.addWidget(self.spin_ss_order)
        vbox_right.addLayout(h_ss_order_init)
        self.spin_ss_mind = QtWidgets.QDoubleSpinBox(); self.spin_ss_mind.setRange(0.0,1000.0); self.spin_ss_mind.setValue(self.params.get('SS_MIN_DIST_MS',4.0))
        self.spin_ss_mind.valueChanged.connect(lambda v: (self.params.update({'SS_MIN_DIST_MS': float(v)}), self.update_plot()))
        self.spin_ss_blank = QtWidgets.QDoubleSpinBox(); self.spin_ss_blank.setRange(0.0,1000.0); self.spin_ss_blank.setValue(self.params.get('SS_BLANK_MS',18.0))
        self.spin_ss_blank.valueChanged.connect(lambda v: (self.params.update({'SS_BLANK_MS': float(v)}), self.update_plot()))
        # Trace detection button
        btn_detect = QtWidgets.QPushButton('Spike Detection')
        btn_detect.clicked.connect(self.open_detection_settings_dialog)
        btn_two_step = QtWidgets.QPushButton('Two-step Detection')
        btn_two_step.clicked.connect(self.open_two_step_detection)
        # create Spike Stats button here so we can place them side-by-side later
        btn_stats = QtWidgets.QPushButton('Spike Statistics')
        btn_stats.clicked.connect(self.open_stats_viewer)
        try:
            equal_btn_w = max(int(btn_two_step.sizeHint().width()), int(btn_stats.sizeHint().width()))
            btn_two_step.setMinimumWidth(equal_btn_w)
            btn_stats.setMinimumWidth(equal_btn_w)
        except Exception:
            pass
        # add detect button to the right-side vbox for initial layout; it will be
        # reparented into the column layout when arranged below
        vbox_right.addWidget(btn_detect)
        vbox_right.addWidget(QtWidgets.QLabel('Info:'))
        self.text_stats = QtWidgets.QTextEdit()
        self.text_stats.setReadOnly(True)
        self.text_stats.setMaximumHeight(160)
        vbox_right.addWidget(self.text_stats)
        # upper_layout.addLayout(vbox_right)

        # --- Now compose upper panel with 3 equal columns ---
        upper_panel = QtWidgets.QWidget()
        upper_h = QtWidgets.QHBoxLayout()
        upper_h.setSpacing(4)
        upper_h.setContentsMargins(2, 2, 2, 2)
        col1 = QtWidgets.QVBoxLayout(); col2 = QtWidgets.QVBoxLayout(); col3 = QtWidgets.QVBoxLayout()
        col1.setSpacing(2); col2.setSpacing(2); col3.setSpacing(2)
        col1.setContentsMargins(2,1,2,1); col2.setContentsMargins(2,1,2,1); col3.setContentsMargins(2,1,2,1)
        col1.addLayout(vbox_left)
        col1.addSpacing(2)
        col1.addLayout(vbox_mid)
        col1.addSpacing(3)
        raw_group = QtWidgets.QVBoxLayout()
        # increase internal spacing by ~30% for clearer separation
        raw_group.setSpacing(4)
        # explicit time controls row (center slider + window)
        h_time_local = QtWidgets.QHBoxLayout()
        lbl_center = QtWidgets.QLabel('Center:')
        h_time_local.addWidget(lbl_center)
        h_time_local.addWidget(self.slider_time)
        lbl_window = QtWidgets.QLabel('Window:')
        h_time_local.addWidget(lbl_window)
        h_time_local.addWidget(self.spin_window)
        # slightly more space between time controls (~30% more)
        h_time_local.setSpacing(3)
        # Note: per-user request, the center/window/Y-range controls are moved
        # into a single full-width control row below the upper panel. Do not
        # add them again here to avoid duplicate controls.
        col1.addLayout(raw_group)

        # Column 2: spike detection controls
        lbl_spike = QtWidgets.QLabel('Spike Detection')
        lbl_spike.setStyleSheet('font-weight: bold;')
        col2.addWidget(lbl_spike, 0, ALIGN_TOP)
        self.tabs_detection = QtWidgets.QTabWidget()

        # Threshold tab
        tab_threshold = QtWidgets.QWidget()
        lay_threshold = QtWidgets.QVBoxLayout()
        h_cs_low = QtWidgets.QHBoxLayout()
        h_cs_low.addWidget(QtWidgets.QLabel('CS low cut (Hz, 0=off):'))
        h_cs_low.addWidget(self.spin_cs_low)
        lay_threshold.addLayout(h_cs_low)
        h_cs_high = QtWidgets.QHBoxLayout()
        h_cs_high.addWidget(QtWidgets.QLabel('CS high cut (Hz, 0=off):'))
        h_cs_high.addWidget(self.spin_cs_high)
        lay_threshold.addLayout(h_cs_high)
        h_cs_order = QtWidgets.QHBoxLayout()
        h_cs_order.addWidget(QtWidgets.QLabel('CS filter order:'))
        h_cs_order.addWidget(self.spin_cs_order)
        lay_threshold.addLayout(h_cs_order)
        h_cs_thresh = QtWidgets.QHBoxLayout()
        h_cs_thresh.addWidget(QtWidgets.QLabel('CS threshold (σ):'))
        h_cs_thresh.addWidget(self.spin_cs_thresh)
        lay_threshold.addLayout(h_cs_thresh)
        lay_threshold.addSpacing(6)
        h_ss_low = QtWidgets.QHBoxLayout()
        h_ss_low.addWidget(QtWidgets.QLabel('SS low cut (Hz, 0=off):'))
        h_ss_low.addWidget(self.spin_ss_low)
        lay_threshold.addLayout(h_ss_low)
        h_ss_high = QtWidgets.QHBoxLayout()
        h_ss_high.addWidget(QtWidgets.QLabel('SS high cut (Hz, 0=off):'))
        h_ss_high.addWidget(self.spin_ss_high)
        lay_threshold.addLayout(h_ss_high)
        h_ss_order = QtWidgets.QHBoxLayout()
        h_ss_order.addWidget(QtWidgets.QLabel('SS filter order:'))
        h_ss_order.addWidget(self.spin_ss_order)
        lay_threshold.addLayout(h_ss_order)
        h_ss_thresh = QtWidgets.QHBoxLayout()
        h_ss_thresh.addWidget(QtWidgets.QLabel('SS threshold (σ):'))
        h_ss_thresh.addWidget(self.spin_ss_thresh)
        lay_threshold.addLayout(h_ss_thresh)
        lay_threshold.addSpacing(4)
        h_local_bl = QtWidgets.QHBoxLayout()
        self.chk_local_baseline = QtWidgets.QCheckBox('Local baseline')
        self.chk_local_baseline.setChecked(bool(self.params.get('LOCAL_BASELINE', False)))
        self.chk_local_baseline.stateChanged.connect(lambda v: (self.params.update({'LOCAL_BASELINE': bool(v)}), self.update_plot()))
        h_local_bl.addWidget(self.chk_local_baseline)
        h_local_bl.addWidget(QtWidgets.QLabel('SS win (ms):'))
        self.spin_local_ss_ms = QtWidgets.QDoubleSpinBox()
        self.spin_local_ss_ms.setRange(5.0, 5000.0)
        self.spin_local_ss_ms.setDecimals(1)
        self.spin_local_ss_ms.setSingleStep(10.0)
        self.spin_local_ss_ms.setValue(self.params.get('LOCAL_BASELINE_SS_MS', 50.0))
        self.spin_local_ss_ms.valueChanged.connect(lambda v: (self.params.update({'LOCAL_BASELINE_SS_MS': float(v)}), self.update_plot()))
        h_local_bl.addWidget(self.spin_local_ss_ms)
        h_local_bl.addWidget(QtWidgets.QLabel('CS win (ms):'))
        self.spin_local_cs_ms = QtWidgets.QDoubleSpinBox()
        self.spin_local_cs_ms.setRange(5.0, 5000.0)
        self.spin_local_cs_ms.setDecimals(1)
        self.spin_local_cs_ms.setSingleStep(10.0)
        self.spin_local_cs_ms.setValue(self.params.get('LOCAL_BASELINE_CS_MS', 200.0))
        self.spin_local_cs_ms.valueChanged.connect(lambda v: (self.params.update({'LOCAL_BASELINE_CS_MS': float(v)}), self.update_plot()))
        h_local_bl.addWidget(self.spin_local_cs_ms)
        lay_threshold.addLayout(h_local_bl)
        lay_threshold.addStretch(1)
        tab_threshold.setLayout(lay_threshold)

        # Template matching tab
        tab_template = QtWidgets.QWidget()
        lay_template = QtWidgets.QVBoxLayout()
        btn_load_cs = QtWidgets.QPushButton('Load CS templates')
        btn_load_ss = QtWidgets.QPushButton('Load SS templates')
        btn_view_tpl = QtWidgets.QPushButton('View')
        btn_load_cs.clicked.connect(lambda: self.load_templates_for_type('CS'))
        btn_load_ss.clicked.connect(lambda: self.load_templates_for_type('SS'))
        btn_view_tpl.clicked.connect(self.open_template_viewer)
        h_tpl_load = QtWidgets.QHBoxLayout()
        h_tpl_load.addWidget(btn_load_cs)
        h_tpl_load.addWidget(btn_load_ss)
        lay_template.addLayout(h_tpl_load)
        h_tpl_view = QtWidgets.QHBoxLayout()
        h_tpl_view.addWidget(btn_view_tpl)
        self.chk_template_parallel = QtWidgets.QCheckBox('parallel')
        self.chk_template_parallel.setChecked(bool(self.params.get('TEMPLATE_PARALLEL', False)))
        self.chk_template_parallel.stateChanged.connect(self.on_template_controls_changed)
        h_tpl_view.addWidget(self.chk_template_parallel)
        h_tpl_view.addStretch(1)
        lay_template.addLayout(h_tpl_view)
        self.lbl_template_status = QtWidgets.QLabel('Templates: CS [0] from 0 source(s), SS [0] from 0 source(s)')
        self.lbl_template_status.setWordWrap(True)
        lay_template.addWidget(self.lbl_template_status)

        h_tmode = QtWidgets.QHBoxLayout()
        h_tmode.addWidget(QtWidgets.QLabel('Template method:'))
        self.combo_template_method = QtWidgets.QComboBox()
        self.combo_template_method.addItems(['LLR Probability Vector'])
        self.combo_template_method.setCurrentText(str(self.params.get('TEMPLATE_MATCH_METHOD', 'LLR Probability Vector')))
        self.combo_template_method.currentTextChanged.connect(self.on_template_controls_changed)
        h_tmode.addWidget(self.combo_template_method)
        lay_template.addLayout(h_tmode)

        h_cs_sigma = QtWidgets.QHBoxLayout()
        h_cs_sigma.addWidget(QtWidgets.QLabel('CS threshold (σ × MAD):'))
        self.spin_template_cs_sigma = QtWidgets.QDoubleSpinBox(); self.spin_template_cs_sigma.setRange(0.01, 20.0); self.spin_template_cs_sigma.setDecimals(3); self.spin_template_cs_sigma.setSingleStep(0.05); self.spin_template_cs_sigma.setValue(float(self.params.get('TEMPLATE_CS_SIGMA', 6.0)))
        self.spin_template_cs_sigma.valueChanged.connect(self.on_template_controls_changed)
        h_cs_sigma.addWidget(self.spin_template_cs_sigma)
        lay_template.addLayout(h_cs_sigma)

        h_ss_sigma = QtWidgets.QHBoxLayout()
        h_ss_sigma.addWidget(QtWidgets.QLabel('SS threshold (σ × MAD):'))
        self.spin_template_ss_sigma = QtWidgets.QDoubleSpinBox(); self.spin_template_ss_sigma.setRange(0.01, 20.0); self.spin_template_ss_sigma.setDecimals(3); self.spin_template_ss_sigma.setSingleStep(0.05); self.spin_template_ss_sigma.setValue(float(self.params.get('TEMPLATE_SS_SIGMA', 4.0)))
        self.spin_template_ss_sigma.valueChanged.connect(self.on_template_controls_changed)
        h_ss_sigma.addWidget(self.spin_template_ss_sigma)
        lay_template.addLayout(h_ss_sigma)

        lay_template.addStretch(1)
        tab_template.setLayout(lay_template)

        self.tabs_detection.addTab(tab_threshold, 'Threshold')
        self.tabs_detection.addTab(tab_template, 'Template Matching')
        self.tabs_detection.currentChanged.connect(self.on_detection_tab_changed)
        try:
            default_idx = 1 if self.params.get('DETECTION_METHOD', 'Threshold') == 'Template Matching' else 0
            self.tabs_detection.setCurrentIndex(default_idx)
            self.on_detection_tab_changed(default_idx)
        except Exception:
            pass
        col2.addWidget(self.tabs_detection)

        # place Spike Detection and Spike Stats side-by-side with equal stretch
        h_detect = QtWidgets.QVBoxLayout()
        try:
            btn_detect.setSizePolicy(QtWidgets.QSizePolicy(SIZEPOLICY_EXPANDING, SIZEPOLICY_FIXED))
        except Exception:
            try:
                btn_detect.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed)
            except Exception:
                pass
        try:
            btn_stats.setSizePolicy(QtWidgets.QSizePolicy(SIZEPOLICY_EXPANDING, SIZEPOLICY_FIXED))
        except Exception:
            try:
                btn_stats.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed)
            except Exception:
                pass
        try:
            btn_two_step.setSizePolicy(QtWidgets.QSizePolicy(SIZEPOLICY_EXPANDING, SIZEPOLICY_FIXED))
        except Exception:
            try:
                btn_two_step.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed)
            except Exception:
                pass
        h_detect_top = QtWidgets.QHBoxLayout()
        h_detect_top.addWidget(btn_detect)
        self.chk_detection_override = QtWidgets.QCheckBox('override')
        self.chk_detection_override.setChecked(bool(self.params.get('DETECTION_OVERRIDE', False)))
        self.chk_detection_override.stateChanged.connect(
            lambda _v: self.params.__setitem__('DETECTION_OVERRIDE', bool(self.chk_detection_override.isChecked()))
        )
        self.chk_detection_override.setToolTip(
            'Unchecked: keep existing analyzed result file and write temporary detection output if one already exists.\n'
            'Checked: overwrite existing analyzed result file.'
        )
        h_detect_top.addWidget(self.chk_detection_override)
        h_detect.addLayout(h_detect_top)
        h_detect.addSpacing(6)
        h_twostep_stats = QtWidgets.QHBoxLayout()
        h_twostep_stats.addWidget(btn_two_step, 1)
        h_twostep_stats.addWidget(btn_stats, 1)
        h_detect.addLayout(h_twostep_stats)

        # Column 3: advanced settings and info panel
        col3.addLayout(h_detect)
        col3.addSpacing(8)
        h_cfg = QtWidgets.QHBoxLayout()
        btn_load_cfg = QtWidgets.QPushButton('Load Settings')
        btn_save_cfg = QtWidgets.QPushButton('Save Settings')
        btn_load_cfg.clicked.connect(self.load_all_settings)
        btn_save_cfg.clicked.connect(self.save_all_settings)
        h_cfg.addWidget(btn_load_cfg)
        h_cfg.addWidget(btn_save_cfg)
        col3.addLayout(h_cfg)
        # Color scheme is accessible from Advanced Settings (no separate main button)
        # settings + reset on one line
        btn_settings = QtWidgets.QPushButton('Advanced Settings')
        btn_settings.clicked.connect(self.open_settings)
        btn_reset = QtWidgets.QPushButton('Reset App')
        btn_reset.clicked.connect(self.reset_app)
        h_adv = QtWidgets.QHBoxLayout()
        h_adv.addWidget(btn_settings)
        h_adv.addWidget(btn_reset)
        col3.addLayout(h_adv)
        col3.addWidget(QtWidgets.QLabel('Info:'))
        col3.addWidget(self.text_stats)

        # place columns into a layout wrapper to ensure equal stretch
        upper_h.addLayout(col1, 1); upper_h.addLayout(col2, 1); upper_h.addLayout(col3, 1)
        upper_panel.setLayout(upper_h)
        # (do not cap upper panel height) place wrapper
        upper_layout_wrapper = upper_panel
        upper_layout.addWidget(upper_layout_wrapper)
        # --- Lower block: Visualization ---
        # make initial plot slightly shorter vertically (~20% shorter)
        self.canvas = PlotCanvas(self, width=10, height=3.2, dpi=100)

        # Main vertical layout with three stacked rows:
        # 1) upper settings (columns)
        # 2) narrow full-width control row (time slider, window, Y-range, save)
        # 3) large canvas for plotting
        main_layout = QtWidgets.QVBoxLayout()
        main_layout.setSpacing(6)
        main_layout.setContentsMargins(4,4,4,4)
        # Add upper settings panel (keeps previous 3-column layout)
        main_layout.addLayout(upper_layout, 0)

        # Create narrow full-width control row
        # add a thin separator line between the top three-column panel and this control row
        sep = QtWidgets.QFrame()
        _set_frame_hline(sep)
        try:
            sep.setFrameShadow(QtWidgets.QFrame.Sunken)
        except Exception:
            try:
                sep.setFrameShadow(QtWidgets.QFrame.FrameShadow.Sunken)
            except Exception:
                pass
        sep.setFixedHeight(2)
        main_layout.addWidget(sep)

        controls_widget = QtWidgets.QWidget()
        controls_h = QtWidgets.QHBoxLayout()
        controls_h.setContentsMargins(2,2,2,2)
        controls_h.addWidget(QtWidgets.QLabel('Center:'))
        controls_h.addWidget(self.slider_time)
        controls_h.addWidget(QtWidgets.QLabel('Window:'))
        controls_h.addWidget(self.spin_window)
        # (Baseline checkbox is placed in the middle panel; do not add here)
        controls_h.addWidget(QtWidgets.QLabel('Y-Range:'))
        controls_h.addWidget(self.spin_zoom)
        # Visualization toggles (Baseline, CS filter, SS filter)
        # Baseline checkbox (moved here from middle panel)
        controls_h.addSpacing(6)
        controls_h.addWidget(self.chk_show_baseline)
        # CS/SS filter checkboxes (mutually exclusive)
        controls_h.addWidget(self.chk_show_cs)
        controls_h.addWidget(self.chk_show_ss)
        self.btn_select_templates = QtWidgets.QPushButton('Select templates')
        self.btn_select_templates.clicked.connect(self.toggle_template_selection_or_save)
        controls_h.addWidget(self.btn_select_templates)
        self.btn_abort_templates = QtWidgets.QPushButton('Abort')
        self.btn_abort_templates.clicked.connect(self.abort_template_selection)
        self.btn_abort_templates.setEnabled(False)
        controls_h.addWidget(self.btn_abort_templates)
        # Save Figure button (SVG/PNG/JPG)
        btn_save_fig = QtWidgets.QPushButton('Save Figure')
        btn_save_fig.clicked.connect(self.export_figure)
        controls_h.addStretch(1)
        controls_h.addWidget(btn_save_fig)
        controls_widget.setLayout(controls_h)
        # keep the controls row narrow
        controls_widget.setFixedHeight(52)
        main_layout.addWidget(controls_widget, 0)

        # Add canvas as the large plotting area
        main_layout.addWidget(self.canvas, 1)
        central.setLayout(main_layout)

        try:
            self.canvas.mpl_connect('button_press_event', self.on_main_plot_click)
        except Exception:
            pass

        # Hide irrelevant controls for baseline method
        self.on_baseline_param_change()
        self.on_template_controls_changed()
        self.update_template_status_label()
        self.on_denoise_toggle()

    def on_detection_tab_changed(self, idx):
        try:
            txt = self.tabs_detection.tabText(int(idx))
        except Exception:
            txt = 'Threshold'
        self.params['DETECTION_METHOD'] = 'Template Matching' if 'Template' in str(txt) else 'Threshold'

    def on_template_controls_changed(self):
        try:
            self.params['TEMPLATE_MATCH_METHOD'] = str(self.combo_template_method.currentText())
            self.params['TEMPLATE_PARALLEL'] = bool(self.chk_template_parallel.isChecked()) if hasattr(self, 'chk_template_parallel') else False
            self.params['TEMPLATE_CS_SIGMA'] = float(self.spin_template_cs_sigma.value())
            self.params['TEMPLATE_SS_SIGMA'] = float(self.spin_template_ss_sigma.value())
        except Exception:
            pass

    def open_two_step_detection(self):
        try:
            print('Running two-step detection (Template Matching + Threshold verification)...')
            self.on_template_controls_changed()
            sessions_done, total_cells = self.run_detection_all(two_step=True, force_detection_method='Template Matching')
            try:
                sessions_with_results = 0
                completed_names = set(getattr(self, '_last_detection_completed_sessions', []))
                for sname in completed_names:
                    data = self.loaded_sessions.get(sname)
                    if _session_has_complete_detection_results(data):
                        sessions_with_results += 1
                if sessions_with_results > 0:
                    self.text_stats.append(f'Two-step detection finished: {sessions_with_results} sessions, results available for viewing')
                    self._scroll_info_to_bottom()
                    if self.selected_session in completed_names:
                        d = self.loaded_sessions.get(self.selected_session)
                        if _session_has_complete_detection_results(d):
                            self.open_detection_viewer()
                else:
                    self.text_stats.append(f'Two-step detection finished: {sessions_done} sessions, {total_cells} cells processed (no valid results)')
                    self._scroll_info_to_bottom()
            except Exception:
                pass
        except Exception as e:
            QMessageBox.critical(self, 'Two-step Detection Error', str(e))
            try:
                self.text_stats.append(f'Two-step detection error: {e}')
                self._scroll_info_to_bottom()
            except Exception:
                pass

    def update_template_status_label(self):
        if getattr(self, 'lbl_template_status', None) is None:
            return
        cs_n = len(self.template_store.get('cs_templates', []))
        ss_n = len(self.template_store.get('ss_templates', []))
        cs_src = len(self.template_store.get('cs_sources', []))
        ss_src = len(self.template_store.get('ss_sources', []))
        info = f"CS [{cs_n}] from {cs_src} source(s), SS [{ss_n}] from {ss_src} source(s)"
        self.lbl_template_status.setText(info)

    def _read_template_npz(self, npz_path):
        out = {'cs_list': [], 'ss_list': [], 'fs_cs_list': [], 'fs_ss_list': []}
        try:
            d = np.load(npz_path, allow_pickle=True)
        except Exception:
            return out

        try:
            fs_default = float(d['fs']) if 'fs' in d else None
        except Exception:
            fs_default = None

        def _append_template(key_arr, key_fs, out_arr, out_fs):
            try:
                raw_arr = d[key_arr]
            except Exception:
                return
            local_fs = None
            try:
                local_fs = float(d[key_fs]) if key_fs in d else fs_default
            except Exception:
                local_fs = fs_default
            try:
                arr = np.asarray(raw_arr)
                if arr.dtype == object:
                    rows = [np.asarray(r, dtype=float).ravel() for r in list(arr)]
                elif arr.ndim == 1:
                    rows = [np.asarray(arr, dtype=float).ravel()]
                else:
                    rows = [np.asarray(r, dtype=float).ravel() for r in arr]
            except Exception:
                rows = []
            for rr in rows:
                if rr.size > 3 and np.all(np.isfinite(rr)):
                    out_arr.append(rr)
                    out_fs.append(local_fs)

        if 'template_cs' in d:
            _append_template('template_cs', 'fs_cs', out['cs_list'], out['fs_cs_list'])
        if 'cs_waveforms' in d:
            _append_template('cs_waveforms', 'fs_cs', out['cs_list'], out['fs_cs_list'])
        if 'template_ss' in d:
            _append_template('template_ss', 'fs_ss', out['ss_list'], out['fs_ss_list'])
        if 'ss_waveforms' in d:
            _append_template('ss_waveforms', 'fs_ss', out['ss_list'], out['fs_ss_list'])
        return out

    def _merge_templates_for_type(self, spike_type, info, source_path):
        if spike_type == 'CS':
            self.template_store['cs_templates'].extend(info.get('cs_list', []))
            self.template_store['fs_cs'].extend(info.get('fs_cs_list', []))
            if source_path not in self.template_store['cs_sources']:
                self.template_store['cs_sources'].append(source_path)
        else:
            self.template_store['ss_templates'].extend(info.get('ss_list', []))
            self.template_store['fs_ss'].extend(info.get('fs_ss_list', []))
            if source_path not in self.template_store['ss_sources']:
                self.template_store['ss_sources'].append(source_path)

    def _pick_file_or_folder(self, caption):
        fpaths, _ = QFileDialog.getOpenFileNames(self, caption + ' (single/multiple files)', os.path.expanduser('~'), 'NPZ Files (*.npz)')
        if fpaths and len(fpaths) > 0:
            return list(fpaths)
        return []

    def load_templates_for_type(self, spike_type='CS'):
        p = self._pick_file_or_folder(f'Load {spike_type} templates')
        if not p:
            return
        if spike_type == 'CS':
            self.template_store['cs_templates'] = []
            self.template_store['fs_cs'] = []
            self.template_store['cs_sources'] = []
        else:
            self.template_store['ss_templates'] = []
            self.template_store['fs_ss'] = []
            self.template_store['ss_sources'] = []

        if isinstance(p, (list, tuple)):
            files = [fp for fp in p if isinstance(fp, str) and fp.lower().endswith('.npz') and os.path.isfile(fp)]
        elif isinstance(p, str) and os.path.isfile(p):
            files = [p]
        elif isinstance(p, str) and os.path.isdir(p):
            files = sorted(glob.glob(os.path.join(p, '*.npz')))
        else:
            files = []
        if len(files) == 0:
            QMessageBox.warning(self, 'No templates', 'No NPZ template files selected/found.')
            return
        for fp in files:
            info = self._read_template_npz(fp)
            self._merge_templates_for_type(spike_type, info, fp)
        self.update_template_status_label()

    def _get_current_window_mask(self, t):
        t_min, t_max = t[0], t[-1]
        center_pct = float(self.slider_time.value()) / 1000.0 if hasattr(self, 'slider_time') else 0.0
        total_ms = t_max - t_min
        center_time = t_min + center_pct * total_ms
        window_ms = float(self.spin_window.value()) if hasattr(self, 'spin_window') else 500.0
        start_time = center_time - window_ms / 2.0
        end_time = center_time + window_ms / 2.0
        if start_time < t_min:
            start_time = t_min
            end_time = min(t_min + window_ms, t_max)
        if end_time > t_max:
            end_time = t_max
            start_time = max(t_min, t_max - window_ms)
        return (t >= start_time) & (t <= end_time)

    def _get_current_display_signal_full(self):
        if not self.selected_session or self.selected_session not in self.loaded_sessions:
            return None, None, None
        data = self.loaded_sessions[self.selected_session]
        idx = max(0, self.selected_cell)
        raw = data['raw_data'][:, idx]
        t = data['time_ms']
        fs = float(data['fs'])
        frames = int(self.spin_avg_frames.value()) if hasattr(self, 'spin_avg_frames') else 0
        raw_proc = apply_frame_processing(raw, frames=frames, mode=self._get_frame_processing_mode())
        baseline = self.compute_baseline(raw_proc, fs)
        method = self.baseline_params.get('method', '')
        use_baseline_vis = (method != 'Disable' and getattr(self, 'chk_show_baseline', None) and self.chk_show_baseline.isChecked())
        vis_source = (raw_proc - baseline) if use_baseline_vis else raw_proc
        if getattr(self, 'chk_show_cs', None) and self.chk_show_cs.isChecked():
            vis_signal = apply_filter(vis_source, fs, low=float(self.spin_cs_low.value()), high=float(self.spin_cs_high.value()), order=int(self.spin_cs_order.value()))
        elif getattr(self, 'chk_show_ss', None) and self.chk_show_ss.isChecked():
            vis_signal = apply_filter(vis_source, fs, low=float(self.spin_ss_low.value()), high=float(self.spin_ss_high.value()), order=int(self.spin_ss_order.value()))
        else:
            vis_signal = vis_source
        return np.asarray(vis_signal, dtype=float), np.asarray(t), float(fs)

    def _get_current_template_signal_full(self):
        if not self.selected_session or self.selected_session not in self.loaded_sessions:
            return None, None, None
        data = self.loaded_sessions[self.selected_session]
        idx = max(0, self.selected_cell)
        raw = np.asarray(data['raw_data'][:, idx], dtype=float)
        t = np.asarray(data['time_ms'], dtype=float)
        fs = float(data['fs'])
        frames = int(self.spin_avg_frames.value()) if hasattr(self, 'spin_avg_frames') else 0
        raw_proc = apply_frame_processing(raw, frames=frames, mode=self._get_frame_processing_mode())
        try:
            baseline = self.compute_baseline(raw_proc, fs)
        except Exception:
            baseline = np.zeros_like(raw_proc)
        sig = raw_proc - baseline
        if bool(self.params.get('NEGATIVE_GOING', True)):
            sig = -sig
        return np.asarray(sig, dtype=float), t, fs

    def _get_current_corrected_signal_full(self):
        if not self.selected_session or self.selected_session not in self.loaded_sessions:
            return None, None, None
        data = self.loaded_sessions[self.selected_session]
        idx = max(0, self.selected_cell)
        raw = np.asarray(data['raw_data'][:, idx], dtype=float)
        t = np.asarray(data['time_ms'], dtype=float)
        fs = float(data['fs'])
        frames = int(self.spin_avg_frames.value()) if hasattr(self, 'spin_avg_frames') else 0
        raw_proc = apply_frame_processing(raw, frames=frames, mode=self._get_frame_processing_mode())
        try:
            baseline = self.compute_baseline(raw_proc, fs)
        except Exception:
            baseline = np.zeros_like(raw_proc)
        corrected = raw_proc - baseline
        return np.asarray(corrected, dtype=float), t, fs

    def _get_waveform_source_trace_for_stats(
        self,
        sdata,
        cell_idx,
        params_override=None,
        baseline_params_override=None,
        avg_frames_override=None,
        frame_mode_override=None,
    ):
        """Return a unified waveform source trace for SNR/FWHM stats.

        Uses the corrected original trace, not the denoised detection trace, so
        waveform amplitudes, SNR, and FWHM remain measured on the raw signal.
        """
        try:
            if sdata is None or 'raw_data' not in sdata:
                return None
            raw_mat = np.asarray(sdata['raw_data'])
            i = int(cell_idx)
            if raw_mat.ndim != 2 or i < 0 or i >= int(raw_mat.shape[1]):
                return None
            fs = float(sdata.get('fs', 1000.0))
            raw_cell = np.asarray(raw_mat[:, i], dtype=float)
            run_context = sdata.get('detection_run_context', {})
            if not isinstance(run_context, dict):
                run_context = {}
            if params_override is None and isinstance(run_context.get('params'), dict):
                params_override = run_context['params']
            if baseline_params_override is None and isinstance(run_context.get('baseline_params'), dict):
                baseline_params_override = run_context['baseline_params']
            if avg_frames_override is None and 'avg_frames' in run_context:
                avg_frames_override = run_context['avg_frames']
            if frame_mode_override is None and 'frame_processing_mode' in run_context:
                frame_mode_override = run_context['frame_processing_mode']
            run_params = self.params if params_override is None else params_override

            stored_processed = np.asarray(sdata.get('processed_raw_data', np.array([])))
            stored_baseline = np.asarray(sdata.get('baseline_traces', np.array([])))
            if stored_processed.shape == raw_mat.shape and stored_baseline.shape == raw_mat.shape:
                raw_proc = np.asarray(stored_processed[:, i], dtype=float)
                baseline = np.asarray(stored_baseline[:, i], dtype=float)
            else:
                frames = (
                    int(self.spin_avg_frames.value())
                    if avg_frames_override is None and hasattr(self, 'spin_avg_frames')
                    else int(avg_frames_override or 0)
                )
                mode = (
                    self._get_frame_processing_mode()
                    if frame_mode_override is None and hasattr(self, '_get_frame_processing_mode')
                    else str(frame_mode_override or 'Rolling average')
                )
                raw_proc = apply_frame_processing(raw_cell, frames=frames, mode=mode)
                baseline = self.compute_baseline(
                    raw_proc,
                    fs,
                    baseline_params=baseline_params_override,
                ) if hasattr(self, 'compute_baseline') else np.zeros_like(raw_proc)
            trace = np.asarray(raw_proc - baseline, dtype=float)
            if bool(run_params.get('NEGATIVE_GOING', True)):
                trace = -np.asarray(trace, dtype=float)
            return np.asarray(trace, dtype=float)
        except Exception:
            return None

    def _reset_template_selection_button_text(self):
        if self.btn_select_templates is None:
            return
        self.btn_select_templates.setText('Save templates' if self.template_selection_active else 'Select templates')
        if self.btn_abort_templates is not None:
            self.btn_abort_templates.setEnabled(bool(self.template_selection_active))

    def abort_template_selection(self):
        self.template_selection_active = False
        self.template_selected_segments['CS'] = []
        self.template_selected_segments['SS'] = []
        self.template_selected_intervals_ms['CS'] = []
        self.template_selected_intervals_ms['SS'] = []
        self._reset_template_selection_button_text()
        self.update_plot()

    def toggle_template_selection_or_save(self):
        if self.template_selection_active:
            self.save_selected_templates()
            return
        dlg = QtWidgets.QDialog(self)
        dlg.setWindowTitle('Select templates')
        form = QtWidgets.QFormLayout(dlg)
        combo_type = QtWidgets.QComboBox(dlg)
        combo_type.addItems(['CS', 'SS'])
        spin_cs_w = QtWidgets.QDoubleSpinBox(dlg); spin_cs_w.setRange(1.0, 200.0); spin_cs_w.setDecimals(1); spin_cs_w.setSuffix(' ms')
        spin_ss_w = QtWidgets.QDoubleSpinBox(dlg); spin_ss_w.setRange(1.0, 100.0); spin_ss_w.setDecimals(1); spin_ss_w.setSuffix(' ms')
        spin_cs_w.setValue(float(self.params.get('TEMPLATE_CS_WINDOW_MS', 30.0)))
        spin_ss_w.setValue(float(self.params.get('TEMPLATE_SS_WINDOW_MS', 8.0)))
        form.addRow('Template type:', combo_type)
        form.addRow('CS window:', spin_cs_w)
        form.addRow('SS window:', spin_ss_w)
        try:
            bb_buttons = QtWidgets.QDialogButtonBox.StandardButton.Ok | QtWidgets.QDialogButtonBox.StandardButton.Cancel
        except Exception:
            bb_buttons = QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel
        btn_box = QtWidgets.QDialogButtonBox(bb_buttons, parent=dlg)
        btn_box.accepted.connect(dlg.accept)
        btn_box.rejected.connect(dlg.reject)
        form.addRow(btn_box)
        try:
            accepted_code = QtWidgets.QDialog.DialogCode.Accepted
        except Exception:
            accepted_code = QtWidgets.QDialog.Accepted
        if dlg.exec() != accepted_code:
            return

        self.params['TEMPLATE_CS_WINDOW_MS'] = float(spin_cs_w.value())
        self.params['TEMPLATE_SS_WINDOW_MS'] = float(spin_ss_w.value())
        self.template_selection_type = str(combo_type.currentText()).upper()
        self.template_selection_window_ms = float(self.params['TEMPLATE_CS_WINDOW_MS'] if self.template_selection_type == 'CS' else self.params['TEMPLATE_SS_WINDOW_MS'])
        self.template_selection_active = True
        self.template_selected_segments[self.template_selection_type] = []
        self.template_selected_intervals_ms[self.template_selection_type] = []
        self._reset_template_selection_button_text()
        self.update_plot()

    def on_main_plot_click(self, event):
        if not self.template_selection_active:
            return
        if event is None or event.inaxes is None or event.xdata is None:
            return
        sig, t, fs = self._get_current_template_signal_full()
        if sig is None or t is None or fs is None or sig.size <= 3:
            return
        center_ms = float(event.xdata)
        half_ms = self.template_selection_window_ms / 2.0
        start_ms = center_ms - half_ms
        end_ms = center_ms + half_ms
        mask = (t >= start_ms) & (t <= end_ms)
        seg = np.asarray(sig[mask], dtype=float)
        if seg.size <= 3:
            return
        self.template_selected_segments[self.template_selection_type].append(seg)
        self.template_selected_intervals_ms[self.template_selection_type].append((start_ms, end_ms))
        self.update_plot()

    def save_selected_templates(self):
        st = self.template_selection_type
        segs = self.template_selected_segments.get(st, [])
        if len(segs) == 0:
            QMessageBox.warning(self, 'No templates', 'No selected periods yet. Click on the trace to select template windows.')
            return
        _, _, fs = self._get_current_template_signal_full()
        if fs is None:
            QMessageBox.warning(self, 'No data', 'No valid trace available for saving templates.')
            return
        filename, _ = QFileDialog.getSaveFileName(self, 'Save templates NPZ', os.path.expanduser('~/templates_selected.npz'), 'NPZ Files (*.npz)')
        if not filename:
            return
        if not filename.lower().endswith('.npz'):
            filename += '.npz'

        old = {}
        if os.path.exists(filename):
            try:
                old_npz = np.load(filename, allow_pickle=True)
                old = {k: old_npz[k] for k in old_npz.files}
            except Exception:
                old = {}

        payload = dict(old)
        target_fs = float(TEMPLATE_TARGET_FS)
        upsampled = [_resample_template_to_fs(np.asarray(s, dtype=float).ravel(), fs, target_fs) for s in segs]
        payload['fs'] = float(target_fs)
        seg_arr = np.array(upsampled, dtype=object)
        if st == 'CS':
            payload['cs_waveforms'] = seg_arr
            try:
                lens = [len(np.asarray(s).ravel()) for s in upsampled]
                min_len = int(np.min(lens))
                stack = np.vstack([np.asarray(s).ravel()[:min_len] for s in upsampled])
                payload['template_cs'] = np.mean(stack, axis=0)
                payload['fs_cs'] = float(target_fs)
            except Exception:
                pass
        else:
            payload['ss_waveforms'] = seg_arr
            try:
                lens = [len(np.asarray(s).ravel()) for s in upsampled]
                min_len = int(np.min(lens))
                stack = np.vstack([np.asarray(s).ravel()[:min_len] for s in upsampled])
                payload['template_ss'] = np.mean(stack, axis=0)
                payload['fs_ss'] = float(target_fs)
            except Exception:
                pass

        np.savez_compressed(filename, **payload)
        QMessageBox.information(self, 'Saved', f'{len(segs)} {st} template segment(s) saved to {filename}')

        # reload just-saved file into matching bank for this type
        info = self._read_template_npz(filename)
        if st == 'CS':
            self.template_store['cs_templates'] = []
            self.template_store['fs_cs'] = []
            self.template_store['cs_sources'] = []
        else:
            self.template_store['ss_templates'] = []
            self.template_store['fs_ss'] = []
            self.template_store['ss_sources'] = []
        self._merge_templates_for_type(st, info, filename)
        self.update_template_status_label()

        self.template_selection_active = False
        self.template_selected_segments[st] = []
        self.template_selected_intervals_ms[st] = []
        self._reset_template_selection_button_text()
        self.update_plot()

    def open_color_scheme_dialog(self):
        dlg = ColorSchemeDialog(self)
        if dlg.exec():
            scheme = dlg.get_scheme()
            self.colors.update(scheme)
            self.update_plot()

    def open_detection_settings_dialog(self):
        # Use main-window controls for detection (no popup). Run detection directly.
        try:
            print('Running detection on all sessions (main-window settings)...')
            try:
                if hasattr(self, 'tabs_detection') and self.tabs_detection is not None:
                    self.on_detection_tab_changed(self.tabs_detection.currentIndex())
            except Exception:
                pass
            # sync UI controls into params to ensure latest values are used
            try:
                self._sync_detection_controls_to_params()
                self.on_template_controls_changed()
            except Exception:
                pass
            sessions_done, total_cells = self.run_detection_all()
            # open detection viewer for current session when done only if we have results
            try:
                # Determine which sessions actually produced results
                sessions_with_results = 0
                cells_processed = 0
                completed_names = set(getattr(self, '_last_detection_completed_sessions', []))
                for sname in completed_names:
                    data = self.loaded_sessions.get(sname)
                    if _session_has_complete_detection_results(data):
                        sessions_with_results += 1
                        cells_processed += len(data.get('results', []))
                if sessions_with_results > 0:
                    self.text_stats.append(f'Detection finished: {sessions_with_results} sessions, results available for viewing')
                    self._scroll_info_to_bottom()
                    # open viewer for selected session if it has results
                    if self.selected_session in completed_names:
                        d = self.loaded_sessions.get(self.selected_session)
                        if _session_has_complete_detection_results(d):
                            self.open_detection_viewer()
                        else:
                            self.text_stats.append('Selected session has no valid results to view.')
                            self._scroll_info_to_bottom()
                else:
                    self.text_stats.append(f'Detection finished: {sessions_done} sessions, {total_cells} cells processed (no valid results)')
                    self._scroll_info_to_bottom()
            except Exception as e:
                print('Failed to open Detection Viewer:', e)
                try:
                    self.text_stats.append(f'Failed to open Detection Viewer: {e}')
                    self._scroll_info_to_bottom()
                except Exception:
                    pass
        except Exception as e:
            QMessageBox.critical(self, 'Detection Error', str(e))
            try:
                self.text_stats.append(f'Detection error: {e}')
                self._scroll_info_to_bottom()
            except Exception:
                pass
        
    
    def on_baseline_param_change(self):
        method = self.combo_baseline_method.currentText()
        self.baseline_params['method'] = method
        self.baseline_params['window_ms'] = float(self.spin_baseline_window.value())
        self.baseline_params['percentile'] = float(self.spin_baseline_percentile.value())
        # Show/hide controls
        self.spin_baseline_percentile.setEnabled(method == 'Percentile')
        # If baseline is disabled, disable the 'Show baseline-corrected' option
        try:
            if getattr(self, 'chk_show_baseline', None) is not None:
                if method == 'Disable':
                    try:
                        self.chk_show_baseline.setChecked(False)
                    except Exception:
                        pass
                    try:
                        self.chk_show_baseline.setEnabled(False)
                    except Exception:
                        pass
                else:
                    try:
                        self.chk_show_baseline.setEnabled(True)
                    except Exception:
                        pass
        except Exception:
            pass
        self.update_plot()

    def on_frame_processing_mode_changed(self):
        try:
            self.params['FRAME_PROCESSING_MODE'] = str(self.combo_frame_processing.currentText())
        except Exception:
            pass
        self.update_plot()

    def _get_frame_processing_mode(self):
        try:
            return str(self.combo_frame_processing.currentText())
        except Exception:
            return str(self.params.get('FRAME_PROCESSING_MODE', 'Rolling average'))

    def on_denoise_toggle(self, *_args):
        try:
            self.params['DENOISE_ENABLED'] = bool(self.chk_denoise.isChecked())
            try:
                self._denoise_cache.clear()
            except Exception:
                pass
            if hasattr(self, 'lbl_denoise_status') and self.lbl_denoise_status is not None:
                self.lbl_denoise_status.setText('Denoise: ON' if self.params['DENOISE_ENABLED'] else 'Denoise: OFF')
        except Exception:
            pass
        self.update_plot()

    def _get_denoise_config(self, params_override=None):
        run_params = self.params if params_override is None else params_override
        cfg = default_denoise_config()
        cfg.update({
            'enabled': bool(run_params.get('DENOISE_ENABLED', False)),
            'apply_to_cs': bool(run_params.get('DENOISE_APPLY_TO_CS', False)),
            'f_min_hz': float(run_params.get('DENOISE_F_MIN_HZ', cfg['f_min_hz'])),
            'f_max_hz': float(run_params.get('DENOISE_F_MAX_HZ', cfg['f_max_hz'])),
            'n_freqs': int(run_params.get('DENOISE_N_FREQS', cfg['n_freqs'])),
            'max_clusters': int(run_params.get('DENOISE_MAX_CLUSTERS', cfg['max_clusters'])),
            'min_clusters': int(run_params.get('DENOISE_MIN_CLUSTERS', cfg['min_clusters'])),
            'max_pca_components': int(run_params.get('DENOISE_MAX_PCA_COMPONENTS', cfg['max_pca_components'])),
            'threshold_sigma': float(run_params.get('DENOISE_THRESHOLD_SIGMA', cfg['threshold_sigma'])),
            'attenuation_min': float(run_params.get('DENOISE_ATTENUATION_MIN', cfg['attenuation_min'])),
            'soft_threshold': bool(run_params.get('DENOISE_SOFT_THRESHOLD', cfg['soft_threshold'])),
            'moving_cycles': float(run_params.get('DENOISE_MOVING_CYCLES', cfg['moving_cycles'])),
            'max_timepoints_for_clustering': int(run_params.get('DENOISE_MAX_TIMEPOINTS_FOR_CLUSTERING', cfg['max_timepoints_for_clustering'])),
            'event_refine_enabled': bool(run_params.get('DENOISE_EVENT_REFINE_ENABLED', cfg['event_refine_enabled'])),
            'event_refine_window_ms': float(run_params.get('DENOISE_EVENT_REFINE_WINDOW_MS', cfg['event_refine_window_ms'])),
            'event_refine_sigma': float(run_params.get('DENOISE_EVENT_REFINE_SIGMA', cfg['event_refine_sigma'])),
            'event_refine_pc1_z_cutoff': float(run_params.get('DENOISE_EVENT_REFINE_PC1_Z_CUTOFF', cfg['event_refine_pc1_z_cutoff'])),
            'event_refine_attenuation': float(run_params.get('DENOISE_EVENT_REFINE_ATTENUATION', cfg['event_refine_attenuation'])),
        })
        return cfg

    def _denoise_cache_token(self):
        keys = [
            'DENOISE_F_MIN_HZ', 'DENOISE_F_MAX_HZ', 'DENOISE_N_FREQS',
            'DENOISE_MAX_CLUSTERS', 'DENOISE_MIN_CLUSTERS', 'DENOISE_MAX_PCA_COMPONENTS',
            'DENOISE_THRESHOLD_SIGMA', 'DENOISE_ATTENUATION_MIN', 'DENOISE_SOFT_THRESHOLD',
            'DENOISE_MOVING_CYCLES', 'DENOISE_MAX_TIMEPOINTS_FOR_CLUSTERING',
            'DENOISE_EVENT_REFINE_ENABLED', 'DENOISE_EVENT_REFINE_WINDOW_MS',
            'DENOISE_EVENT_REFINE_SIGMA', 'DENOISE_EVENT_REFINE_PC1_Z_CUTOFF',
            'DENOISE_EVENT_REFINE_ATTENUATION', 'FRAME_PROCESSING_MODE',
        ]
        vals = tuple((k, self.params.get(k, None)) for k in keys)
        try:
            vals += (('BASELINE_METHOD', self.baseline_params.get('method')),)
            vals += (('BASELINE_WINDOW_MS', float(self.baseline_params.get('window_ms', 0.0))),)
            vals += (('BASELINE_PERCENTILE', float(self.baseline_params.get('percentile', 0.0))),)
        except Exception:
            pass
        try:
            vals += (('AVG_FRAMES', int(self.spin_avg_frames.value())),)
        except Exception:
            pass
        return vals

    def _apply_denoise_trace(self, corrected_trace, fs, cache_key=None):
        x = np.asarray(corrected_trace, dtype=float).ravel()
        if not bool(self.params.get('DENOISE_ENABLED', False)):
            return x, {'ok': False, 'error': 'disabled'}
        key = None
        if cache_key is not None:
            try:
                if x.size > 0:
                    mid = int(x.size // 2)
                    trace_fingerprint = (
                        float(np.nanmean(x)),
                        float(x[0]),
                        float(x[mid]),
                        float(x[-1]),
                    )
                else:
                    trace_fingerprint = (0.0, 0.0, 0.0, 0.0)
                key = (cache_key, int(x.size), float(fs), trace_fingerprint, self._denoise_cache_token())
                cached = self._denoise_cache.get(key)
                if cached is not None:
                    return np.asarray(cached[0], dtype=float), dict(cached[1])
            except Exception:
                key = None
        cfg = self._get_denoise_config()
        y, meta = adaptive_wavelet_denoise(x, fs, cfg=cfg)
        if key is not None:
            try:
                if len(self._denoise_cache) > 24:
                    self._denoise_cache.clear()
                self._denoise_cache[key] = (np.asarray(y, dtype=float), dict(meta))
            except Exception:
                pass
        try:
            if hasattr(self, 'lbl_denoise_status') and self.lbl_denoise_status is not None:
                if meta.get('ok', False):
                    self.lbl_denoise_status.setText(
                        f"Denoise: ON | k={int(meta.get('n_clusters', 1))} | atten={100.0 * float(np.mean(np.asarray(meta.get('attenuation_mask', np.ones_like(x))) < 0.99)):.1f}%"
                    )
                else:
                    self.lbl_denoise_status.setText('Denoise: ON (fallback)')
        except Exception:
            pass
        return np.asarray(y, dtype=float), meta

    def open_denoising_settings(self):
        dlg = DenoisingSettingsDialog(parent=self)
        if dlg.exec():
            self.update_plot()

    def _on_chk_cs_toggled(self, checked):
        try:
            if checked and getattr(self, 'chk_show_ss', None) is not None:
                # enforce mutual exclusion
                self.chk_show_ss.setChecked(False)
        except Exception:
            pass
        try:
            self.update_plot()
        except Exception:
            pass

    def _on_chk_ss_toggled(self, checked):
        try:
            if checked and getattr(self, 'chk_show_cs', None) is not None:
                # enforce mutual exclusion
                self.chk_show_cs.setChecked(False)
        except Exception:
            pass
        try:
            self.update_plot()
        except Exception:
            pass


    def open_settings(self):
        dlg = SettingsDialog(self)
        if dlg.exec():
            # dialog updates parent.params and parent.colors directly
            self.update_plot()

    def _current_settings_snapshot(self):
        self._sync_detection_controls_to_params()
        return {
            'version': 1,
            'app_version': APP_VERSION,
            'params': dict(self.params),
            'baseline_params': dict(self.baseline_params),
            'colors': dict(self.colors),
            'ui': {
                'window_ms': float(self.spin_window.value()) if hasattr(self, 'spin_window') else 500.0,
                'y_range': float(self.spin_zoom.value()) if hasattr(self, 'spin_zoom') else 0.0,
                'avg_frames': int(self.spin_avg_frames.value()) if hasattr(self, 'spin_avg_frames') else 0,
                'baseline_method': str(self.combo_baseline_method.currentText()) if hasattr(self, 'combo_baseline_method') else self.baseline_params.get('method', 'Median'),
                'baseline_window_ms': float(self.spin_baseline_window.value()) if hasattr(self, 'spin_baseline_window') else self.baseline_params.get('window_ms', 30.0),
                'baseline_percentile': float(self.spin_baseline_percentile.value()) if hasattr(self, 'spin_baseline_percentile') else self.baseline_params.get('percentile', 20.0),
                'show_baseline': bool(self.chk_show_baseline.isChecked()) if hasattr(self, 'chk_show_baseline') else False,
                'show_cs': bool(self.chk_show_cs.isChecked()) if hasattr(self, 'chk_show_cs') else False,
                'show_ss': bool(self.chk_show_ss.isChecked()) if hasattr(self, 'chk_show_ss') else False,
                'detection_tab_index': int(self.tabs_detection.currentIndex()) if hasattr(self, 'tabs_detection') else 0,
            },
        }

    def save_all_settings(self):
        try:
            cfg = self._current_settings_snapshot()
            filename, _ = QFileDialog.getSaveFileName(self, 'Save settings', os.path.expanduser('~/spike_detector_settings.json'), 'JSON Files (*.json)')
            if not filename:
                return
            if not filename.lower().endswith('.json'):
                filename += '.json'
            with open(filename, 'w', encoding='utf-8') as f:
                json.dump(cfg, f, indent=2)
            QMessageBox.information(self, 'Saved', f'Settings saved to {filename}')
        except Exception as e:
            QMessageBox.critical(self, 'Save Settings Error', str(e))

    def _sync_detection_controls_to_params(self):
        _sync_control_bindings_to_params(self, self.params)

    def _apply_detection_params_to_controls(self):
        _apply_params_to_control_bindings(self, self.params)

    def load_all_settings(self):
        try:
            filename, _ = QFileDialog.getOpenFileName(self, 'Load settings', os.path.expanduser('~'), 'JSON Files (*.json)')
            if not filename:
                return
            with open(filename, 'r', encoding='utf-8') as f:
                cfg = json.load(f)
            if not isinstance(cfg, dict):
                raise ValueError('Invalid settings file format.')

            loaded_params = cfg.get('params', {})
            loaded_baseline = cfg.get('baseline_params', {})
            loaded_colors = cfg.get('colors', {})
            loaded_ui = cfg.get('ui', {})

            if isinstance(loaded_params, dict):
                self.params.update(loaded_params)
            if isinstance(loaded_baseline, dict):
                self.baseline_params.update(loaded_baseline)
            if isinstance(loaded_colors, dict):
                self.colors.update(loaded_colors)

            _set_user_linewidth_scale(self.params.get('LINE_WIDTH_SCALE', 0.7))

            try:
                self.combo_baseline_method.setCurrentText(str(loaded_ui.get('baseline_method', self.baseline_params.get('method', 'Median'))))
            except Exception:
                try:
                    self.combo_baseline_method.setCurrentText(str(self.baseline_params.get('method', 'Median')))
                except Exception:
                    pass
            try:
                self.spin_baseline_window.setValue(float(loaded_ui.get('baseline_window_ms', self.baseline_params.get('window_ms', 30.0))))
            except Exception:
                pass
            try:
                self.spin_baseline_percentile.setValue(float(loaded_ui.get('baseline_percentile', self.baseline_params.get('percentile', 20.0))))
            except Exception:
                pass
            try:
                self.spin_window.setValue(float(loaded_ui.get('window_ms', self.spin_window.value())))
            except Exception:
                pass
            try:
                self.spin_zoom.setValue(float(loaded_ui.get('y_range', self.spin_zoom.value())))
            except Exception:
                pass
            try:
                self.spin_avg_frames.setValue(int(loaded_ui.get('avg_frames', self.spin_avg_frames.value())))
            except Exception:
                pass
            try:
                self.chk_show_baseline.setChecked(bool(loaded_ui.get('show_baseline', self.chk_show_baseline.isChecked())))
            except Exception:
                pass
            try:
                self.chk_show_cs.setChecked(bool(loaded_ui.get('show_cs', self.chk_show_cs.isChecked())))
            except Exception:
                pass
            try:
                self.chk_show_ss.setChecked(bool(loaded_ui.get('show_ss', self.chk_show_ss.isChecked())))
            except Exception:
                pass

            self._apply_detection_params_to_controls()
            self._sync_detection_controls_to_params()

            try:
                if hasattr(self, 'tabs_detection') and self.tabs_detection is not None:
                    idx = int(loaded_ui.get('detection_tab_index', self.tabs_detection.currentIndex()))
                    idx = max(0, min(idx, self.tabs_detection.count() - 1))
                    self.tabs_detection.setCurrentIndex(idx)
                    self.on_detection_tab_changed(idx)
            except Exception:
                pass

            self.on_baseline_param_change()
            self.on_template_controls_changed()
            self.on_denoise_toggle()
            try:
                self._denoise_cache.clear()
            except Exception:
                pass
            self.update_plot()
            QMessageBox.information(self, 'Loaded', f'Settings loaded from {filename}')
        except Exception as e:
            QMessageBox.critical(self, 'Load Settings Error', str(e))

    def select_folder(self):
        if getattr(self, '_detection_running', False):
            QMessageBox.warning(
                self,
                'Detection in progress',
                'Wait for the current detection run to finish before changing folders.',
            )
            return
        folder = QFileDialog.getExistingDirectory(self, 'Select Master Folder', os.path.expanduser('~'))
        if folder:
            self.master_folder = folder
            self.statusBar().showMessage(f'Master folder: {folder}')
            self.refresh_sessions()

    def _list_table_files_in_dir(self, folder_path):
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

    def _session_dir_has_supported_data(self, folder_path):
        try:
            if glob.glob(os.path.join(folder_path, '*_analyzed.npz')):
                return True
            if self._list_table_files_in_dir(folder_path):
                return True

            # Also check centralized parent spike_detection exports.
            parent = os.path.dirname(folder_path)
            sd_dir = os.path.join(parent, 'spike_detection')
            folder_name = os.path.basename(folder_path)
            if os.path.isfile(os.path.join(sd_dir, folder_name + '_analyzed.npz')):
                return True
            if glob.glob(os.path.join(sd_dir, folder_name + '*_analyzed.npz')):
                return True
        except Exception:
            return False
        return False

    def _count_sessions_and_cells(self, candidates):
        """Return (n_sessions, total_cells, cells_per_session list)
        candidates: list of file or directory paths"""
        total_cells = 0
        cells_per = []
        for s in candidates:
            try:
                if os.path.isfile(s):
                    if s.lower().endswith('.npz'):
                        npz = np.load(s, allow_pickle=True)
                        n = len(npz['cell_names']) if 'cell_names' in npz else 0
                    elif s.lower().endswith('.xlsx') or s.lower().endswith('.csv'):
                        # read header only
                        if s.lower().endswith('.xlsx'):
                            df = pd.read_excel(s, nrows=0, engine='openpyxl')
                        else:
                            df = pd.read_csv(s, nrows=0)
                        n = max(0, df.shape[1] - 1)
                    else:
                        n = 0
                else:
                    # directory: look for analyzed npz or xlsx inside
                    npz_list = glob.glob(os.path.join(s, '*_analyzed.npz'))
                    table_list = self._list_table_files_in_dir(s)
                    if npz_list:
                        npz = np.load(npz_list[0], allow_pickle=True)
                        n = len(npz['cell_names']) if 'cell_names' in npz else 0
                    elif table_list:
                        first_tbl = table_list[0]
                        if first_tbl.lower().endswith('.xlsx'):
                            df = pd.read_excel(first_tbl, nrows=0, engine='openpyxl')
                        else:
                            df = pd.read_csv(first_tbl, nrows=0)
                        n = max(0, df.shape[1] - 1)
                    else:
                        n = 0
            except Exception:
                n = 0
            cells_per.append(n)
            total_cells += n
        return len(candidates), total_cells, cells_per
    def open_slider_viewer(self):
        if self.data is None:
            QMessageBox.warning(self, 'No data', 'Load a session first')
            return
        dlg = SliderViewerDialog(self.data, parent=self)
        dlg.exec()

    def run_detection_all(self, two_step=False, force_detection_method=None):
        """Run one non-reentrant detection job with a frozen run configuration."""
        if getattr(self, '_detection_running', False):
            QMessageBox.warning(
                self,
                'Detection already running',
                'Wait for the current detection run to finish before starting another.',
            )
            return 0, 0
        self._detection_running = True
        try:
            return self._run_detection_all_impl(
                two_step=two_step,
                force_detection_method=force_detection_method,
            )
        finally:
            self._detection_running = False

    def _run_detection_all_impl(self, two_step=False, force_detection_method=None):
        self._last_detection_completed_sessions = []
        run_sessions = list(self.sessions)
        run_session_names = list(self.session_names)
        run_master_folder = str(getattr(self, 'master_folder', '') or os.getcwd())
        if not run_sessions:
            QMessageBox.warning(self, 'No data', 'No sessions loaded. Select a folder first.')
            return 0, 0

        detection_method = force_detection_method if force_detection_method is not None else self.params.get('DETECTION_METHOD', 'Threshold')
        effective_params = _effective_detection_params(
            self.params,
            detection_method,
            two_step,
        )
        run_baseline_params = copy.deepcopy(dict(self.baseline_params))
        run_avg_frames = int(self.spin_avg_frames.value()) if hasattr(self, 'spin_avg_frames') else 0
        run_frame_mode = self._get_frame_processing_mode()
        effective_params['FRAME_PROCESSING_MODE'] = run_frame_mode
        run_template_store = _freeze_template_store(self.template_store)
        run_template_provenance = _template_store_provenance(run_template_store)
        run_denoise_config = self._get_denoise_config(effective_params)
        if detection_method == 'Template Matching':
            cs_n = len(run_template_store.get('cs_templates', []))
            ss_n = len(run_template_store.get('ss_templates', []))
            if cs_n == 0 and ss_n == 0:
                QMessageBox.warning(self, 'Templates missing', 'Template Matching is selected, but no CS/SS template is loaded.')
                return 0, 0

        if len(run_session_names) < len(run_sessions):
            run_session_names = [
                run_session_names[i]
                if i < len(run_session_names) and run_session_names[i]
                else os.path.basename(path)
                for i, path in enumerate(run_sessions)
            ]

        # Ensure all sessions from the session list are loaded into memory
        for idx, session_path in enumerate(run_sessions):
            try:
                session_name = run_session_names[idx]
            except Exception:
                session_name = os.path.basename(session_path)
            if session_name not in self.loaded_sessions:
                d = self.load_session(session_path)
                if d is not None:
                    self.loaded_sessions[session_name] = d

        run_loaded_sessions = {
            name: self.loaded_sessions.get(name)
            for name in run_session_names
        }

        total_cells = 0
        sessions_done = 0
        n_saved_main = 0
        n_saved_temp = 0
        session_failures = []

        # Aggregation containers for global statistics across all sessions/cells
        global_cs_rates = []
        global_ss_rates = []
        global_cs_snrs = []
        global_ss_snrs = []
        global_cs_fwhm = []
        global_ss_fwhm = []
        global_channel_attempted = {'CS': 0, 'SS': 0}

        session_items = []
        for idx, session_path in enumerate(run_sessions):
            try:
                sname = run_session_names[idx]
            except Exception:
                sname = os.path.basename(session_path)
            session_items.append((idx, sname))

        n_sessions = len(session_items)
        for sess_idx, sname in session_items:
            data = run_loaded_sessions.get(sname, None)
            if data is None:
                session_failures.append((sname, 'session could not be loaded'))
                continue
            _invalidate_detection_session(data)
            try:
                # announce session start
                try:
                    if hasattr(self, 'text_stats') and self.text_stats is not None:
                        # single-line status: overwrite with current session
                        self.text_stats.setPlainText(f"Processing session {sess_idx+1}/{n_sessions}: {sname}")
                        QtWidgets.QApplication.processEvents()
                except Exception:
                    pass
                fs = float(data['fs'])
                raw_matrix = np.asarray(data['raw_data'])
                if raw_matrix.ndim != 2:
                    raise ValueError(f'raw_data must be two-dimensional, got shape {raw_matrix.shape}.')
                n_samples, n_cells = raw_matrix.shape
                time_axis_ms = _validated_time_axis_ms(data['time_ms'], n_samples)
                data['results'] = [None] * n_cells
                data['spike_times_cs'] = [np.array([], dtype=float) for _ in range(n_cells)]
                data['spike_times_ss'] = [np.array([], dtype=float) for _ in range(n_cells)]
                data['cs_detection_attempted'] = [False] * n_cells
                data['ss_detection_attempted'] = [False] * n_cells
                data['cs_detection_status'] = ['not_run'] * n_cells
                data['ss_detection_status'] = ['not_run'] * n_cells
                for i in range(n_cells):
                    raw = data['raw_data'][:, i]
                    # apply averaging if requested in UI (applies to detection)
                    raw_proc = apply_frame_processing(
                        raw,
                        frames=run_avg_frames,
                        mode=run_frame_mode,
                    )
                    # compute GUI baseline on processed (averaged) signal and provide detrended to detection
                    try:
                        baseline_gui = self.compute_baseline(
                            raw_proc,
                            fs,
                            baseline_params=run_baseline_params,
                        )
                        detrended_gui = raw_proc - baseline_gui
                    except Exception:
                        baseline_gui = np.zeros_like(raw_proc)
                        detrended_gui = raw_proc
                    denoise_meta = {'ok': False, 'error': 'disabled'}
                    detrended_for_ss = detrended_gui
                    detrended_for_cs = detrended_gui
                    if bool(effective_params.get('DENOISE_ENABLED', False)):
                        try:
                            denoised_gui, denoise_meta = adaptive_wavelet_denoise(
                                detrended_gui,
                                fs,
                                cfg=run_denoise_config,
                            )
                            if not bool(denoise_meta.get('ok', False)):
                                reason = denoise_meta.get('error', 'unknown denoising error')
                                raise RuntimeError(str(reason))
                            detrended_for_ss = denoised_gui
                            if bool(effective_params.get('DENOISE_APPLY_TO_CS', False)):
                                detrended_for_cs = denoised_gui
                        except Exception as e:
                            raise RuntimeError(
                                f'Denoising was enabled but failed for cell {i}: {e}'
                            ) from e
                    # ensure detrended provided to detection matches negative-going setting
                    sign = -1.0 if effective_params.get('NEGATIVE_GOING', True) else 1.0
                    pre_detr = detrended_gui * sign
                    pre_detr_cs = detrended_for_cs * sign
                    pre_detr_ss = detrended_for_ss * sign
                    if detection_method == 'Template Matching':
                        res_tm = process_cell_template_matching(
                            raw_proc, fs,
                            template_cs_bank=run_template_store.get('cs_templates', []),
                            template_ss_bank=run_template_store.get('ss_templates', []),
                            template_cs_fs_bank=run_template_store.get('fs_cs', []),
                            template_ss_fs_bank=run_template_store.get('fs_ss', []),
                            negative_going=effective_params.get('NEGATIVE_GOING', True),
                            cs_low_cut=effective_params.get('CS_LOW_CUT_HZ', 0.0),
                            cs_high_cut=effective_params.get('CS_HIGH_CUT_HZ', 150.0),
                            cs_thresh_sigma=effective_params.get('TEMPLATE_CS_SIGMA', 6.0),
                            cs_min_dist_ms=effective_params.get('CS_MIN_DIST_MS', 25.0),
                            cs_min_fwhm_ms=effective_params.get('CS_MIN_FWHM_MS', 4.0),
                            ss_low_cut=effective_params.get('SS_LOW_CUT_HZ', 0.0),
                            ss_high_cut=effective_params.get('SS_HIGH_CUT_HZ', 0.0),
                            ss_thresh_sigma=effective_params.get('TEMPLATE_SS_SIGMA', 4.0),
                            ss_min_dist_ms=effective_params.get('SS_MIN_DIST_MS', 4.0),
                            ss_blank_ms=effective_params.get('SS_BLANK_MS', 18.0),
                            template_match_method=effective_params.get('TEMPLATE_MATCH_METHOD', 'LLR Probability Vector'),
                            parallel_match=bool(effective_params.get('TEMPLATE_PARALLEL', False)),
                            initial_blank_ms=effective_params.get('INITIAL_BLANK_MS', 150.0),
                            use_preprocessed=True, pre_detrended=pre_detr, pre_baseline=baseline_gui,
                            pre_detrended_cs=pre_detr_cs, pre_detrended_ss=pre_detr_ss,
                            cs_order=int(effective_params.get('CS_FILTER_ORDER', 4)),
                            ss_order=int(effective_params.get('SS_FILTER_ORDER', 4))
                        )
                        if bool(two_step):
                            cs_template_attempted = _result_channel_attempted(res_tm, 'CS')
                            ss_template_attempted = _result_channel_attempted(res_tm, 'SS')
                            res_simple = process_cell_simple(raw_proc, fs,
                                                             negative_going=effective_params.get('NEGATIVE_GOING', True),
                                                             cs_low_cut=effective_params.get('CS_LOW_CUT_HZ', 0.0) if cs_template_attempted else 0.0,
                                                             cs_high_cut=effective_params.get('CS_HIGH_CUT_HZ', 150.0) if cs_template_attempted else 0.0,
                                                             cs_thresh_sigma=effective_params.get('CS_THRESHOLD_SIGMA', 6.0),
                                                             cs_min_dist_ms=effective_params.get('CS_MIN_DIST_MS', 25.0),
                                                             cs_min_fwhm_ms=effective_params.get('CS_MIN_FWHM_MS', 4.0),
                                                             ss_low_cut=effective_params.get('SS_LOW_CUT_HZ', 0.0) if ss_template_attempted else 0.0,
                                                             ss_high_cut=effective_params.get('SS_HIGH_CUT_HZ', 0.0) if ss_template_attempted else 0.0,
                                                             ss_thresh_sigma=effective_params.get('SS_THRESHOLD_SIGMA', 2.5),
                                                             ss_min_dist_ms=effective_params.get('SS_MIN_DIST_MS', 4.0),
                                                             ss_blank_ms=effective_params.get('SS_BLANK_MS', 18.0),
                                                             initial_blank_ms=effective_params.get('INITIAL_BLANK_MS', 150.0),
                                                             use_preprocessed=True, pre_detrended=pre_detr, pre_baseline=baseline_gui,
                                                             pre_detrended_cs=pre_detr_cs, pre_detrended_ss=pre_detr_ss,
                                                             cs_order=int(effective_params.get('CS_FILTER_ORDER', 4)),
                                                             ss_order=int(effective_params.get('SS_FILTER_ORDER', 4)),
                                                             local_baseline=bool(effective_params.get('LOCAL_BASELINE', False)),
                                                             local_baseline_cs_ms=float(effective_params.get('LOCAL_BASELINE_CS_MS', 200.0)),
                                                             local_baseline_ss_ms=float(effective_params.get('LOCAL_BASELINE_SS_MS', 50.0)),
                                                             detect_cs=cs_template_attempted,
                                                             detect_ss=ss_template_attempted)
                            tol_cs = max(1, int(round((2.0 / 1000.0) * fs)))
                            tol_ss = max(1, int(round((1.0 / 1000.0) * fs)))
                            cs_keep = _filter_peaks_by_reference(res_tm.get('cs_peaks', []), res_simple.get('cs_peaks', []), tol_cs)
                            ss_keep = _filter_peaks_by_reference(res_tm.get('ss_peaks', []), res_simple.get('ss_peaks', []), tol_ss)
                            res = dict(res_tm)
                            res['cs_peaks'] = cs_keep
                            res['ss_peaks'] = ss_keep
                            res['cs_simple_trace'] = np.asarray(res_simple.get('cs_trace', np.zeros_like(raw_proc)), dtype=float)
                            res['ss_simple_trace'] = np.asarray(res_simple.get('ss_trace', np.zeros_like(raw_proc)), dtype=float)
                            res['cs_simple_sigma'] = float(res_simple.get('sigma_cs', np.nan))
                            res['ss_simple_sigma'] = float(res_simple.get('sigma_ss', np.nan))
                            if res_simple.get('local_baseline', False):
                                res['cs_simple_threshold_used'] = np.nan
                                res['ss_simple_threshold_used'] = np.nan
                                res['cs_simple_threshold_trace'] = np.asarray(res_simple.get('cs_threshold_trace', np.array([])), dtype=float)
                                res['ss_simple_threshold_trace'] = np.asarray(res_simple.get('ss_threshold_trace', np.array([])), dtype=float)
                                res['simple_local_baseline'] = True
                            else:
                                res['cs_simple_threshold_used'] = float(effective_params.get('CS_THRESHOLD_SIGMA', 6.0) * res.get('cs_simple_sigma', np.nan)) if np.isfinite(res.get('cs_simple_sigma', np.nan)) else np.nan
                                res['ss_simple_threshold_used'] = float(effective_params.get('SS_THRESHOLD_SIGMA', 2.5) * res.get('ss_simple_sigma', np.nan)) if np.isfinite(res.get('ss_simple_sigma', np.nan)) else np.nan
                                res['simple_local_baseline'] = False
                            res['two_step_enabled'] = True
                            res['det_method'] = f"{res_tm.get('det_method', 'Template Matching')} + Two-step"
                        else:
                            res = res_tm
                            res['two_step_enabled'] = False
                    else:
                        res = process_cell_simple(raw_proc, fs,
                                                  negative_going=effective_params.get('NEGATIVE_GOING', True),
                                                  cs_low_cut=effective_params.get('CS_LOW_CUT_HZ', 0.0),
                                                  cs_high_cut=effective_params.get('CS_HIGH_CUT_HZ', 150.0),
                                                  cs_thresh_sigma=effective_params.get('CS_THRESHOLD_SIGMA', 6.0),
                                                  cs_min_dist_ms=effective_params.get('CS_MIN_DIST_MS', 25.0),
                                                  cs_min_fwhm_ms=effective_params.get('CS_MIN_FWHM_MS', 4.0),
                                                  ss_low_cut=effective_params.get('SS_LOW_CUT_HZ', 0.0),
                                                  ss_high_cut=effective_params.get('SS_HIGH_CUT_HZ', 0.0),
                                                  ss_thresh_sigma=effective_params.get('SS_THRESHOLD_SIGMA', 2.5),
                                                  ss_min_dist_ms=effective_params.get('SS_MIN_DIST_MS', 4.0),
                                                  ss_blank_ms=effective_params.get('SS_BLANK_MS', 18.0),
                                                  initial_blank_ms=effective_params.get('INITIAL_BLANK_MS', 150.0),
                                                  use_preprocessed=True, pre_detrended=pre_detr, pre_baseline=baseline_gui,
                                                  pre_detrended_cs=pre_detr_cs, pre_detrended_ss=pre_detr_ss,
                                                  cs_order=int(effective_params.get('CS_FILTER_ORDER', 4)),
                                                  ss_order=int(effective_params.get('SS_FILTER_ORDER', 4)),
                                                  local_baseline=bool(effective_params.get('LOCAL_BASELINE', False)),
                                                  local_baseline_cs_ms=float(effective_params.get('LOCAL_BASELINE_CS_MS', 200.0)),
                                                  local_baseline_ss_ms=float(effective_params.get('LOCAL_BASELINE_SS_MS', 50.0)))
                    try:
                        res['denoise_enabled'] = bool(effective_params.get('DENOISE_ENABLED', False))
                        res['denoise_apply_to_cs'] = bool(effective_params.get('DENOISE_APPLY_TO_CS', False))
                        res['denoise_meta'] = denoise_meta
                    except Exception:
                        pass
                    data['results'][i] = res
                    cs_peak_indices = _validated_peak_indices(res.get('cs_peaks', []), n_samples, 'CS')
                    ss_peak_indices = _validated_peak_indices(res.get('ss_peaks', []), n_samples, 'SS')
                    data['spike_times_cs'][i] = time_axis_ms[cs_peak_indices].copy()
                    data['spike_times_ss'][i] = time_axis_ms[ss_peak_indices].copy()
                    data['cs_detection_attempted'][i] = bool(res.get('cs_detection_attempted', True))
                    data['ss_detection_attempted'][i] = bool(res.get('ss_detection_attempted', True))
                    data['cs_detection_status'][i] = str(res.get('cs_detection_status', 'completed'))
                    data['ss_detection_status'][i] = str(res.get('ss_detection_status', 'completed'))
                # After finishing a session, save results to an npz file adjacent to source
                try:
                    session_src = data.get('session_path', None)
                    base = sname
                    if session_src and os.path.isfile(session_src):
                        base = os.path.splitext(os.path.basename(session_src))[0]
                    # Save all analyzed NPZ files into a single spike_detection/ folder
                    save_dir = os.path.join(run_master_folder, 'spike_detection')
                    try:
                        os.makedirs(save_dir, exist_ok=True)
                    except Exception:
                        pass
                    npz_name = os.path.join(save_dir, base + '_analyzed.npz')
                    npy_name = os.path.join(save_dir, base + '_analyzed.npy')
                    override_enabled = bool(effective_params.get('DETECTION_OVERRIDE', False))
                    target_exists = bool(os.path.isfile(npz_name) or os.path.isfile(npy_name))
                    use_temp_file = (not override_enabled) and target_exists
                    if use_temp_file:
                        ts = datetime.now().strftime('%Y%m%d_%H%M%S')
                        temp_dir = os.path.join(save_dir, '_temporary_detection')
                        try:
                            os.makedirs(temp_dir, exist_ok=True)
                        except Exception:
                            pass
                        save_target = os.path.join(temp_dir, f'{base}_analyzed_temp_{ts}.npz')
                    else:
                        save_target = npz_name
                    # Prepare arrays for saving to match notebook structure and downstream analyses.
                    try:
                        time_ms = np.array(data.get('time_ms', []))
                        raw_data = np.array(data.get('raw_data', []))
                        fs_save = float(data.get('fs', 1000.0))
                        source_time_unit = str(data.get('time_unit', 'milliseconds'))
                        source_time_unit_source = str(data.get('time_unit_source', 'unknown'))
                        time_provenance = data.get('time_provenance', {})
                        if not isinstance(time_provenance, dict):
                            time_provenance = {}
                        trace_imputation = data.get('trace_imputation', {})
                        if not isinstance(trace_imputation, dict):
                            trace_imputation = {}
                        avg_frames_save = run_avg_frames
                        frame_mode_save = run_frame_mode
                        # Build cs_traces and ss_traces column-stacked if results exist
                        cs_traces = np.array([])
                        ss_traces = np.array([])
                        raw_sigmas = np.array([])
                        processed_raw_data = np.array([])
                        baseline_traces = np.array([])
                        event_snr_cs = []
                        event_snr_ss = []
                        event_fwhm_cs = []
                        event_fwhm_ss = []
                        event_minus_dff_percent_cs = []
                        event_minus_dff_percent_ss = []
                        event_waveforms_minus_dff_percent_cs = []
                        event_waveforms_minus_dff_percent_ss = []
                        try:
                            res_list = data.get('results', [])
                            if res_list and len(time_ms) > 0:
                                n_samples = len(time_ms)
                                cs_traces = np.column_stack([r.get('cs_trace', np.zeros(n_samples)) if r is not None else np.zeros(n_samples) for r in res_list])
                                ss_traces = np.column_stack([r.get('ss_trace', np.zeros(n_samples)) if r is not None else np.zeros(n_samples) for r in res_list])
                                raw_sigmas = np.array([r.get('raw_sigma', np.nan) if r is not None else np.nan for r in res_list])
                                proc_cols = []
                                base_cols = []
                                for cell_i in range(raw_data.shape[1] if raw_data.ndim == 2 else 0):
                                    raw_cell_i = np.asarray(raw_data[:, cell_i], dtype=float)
                                    raw_proc_i = apply_frame_processing(raw_cell_i, frames=avg_frames_save, mode=frame_mode_save)
                                    try:
                                        base_i = self.compute_baseline(
                                            raw_proc_i,
                                            fs_save,
                                            baseline_params=run_baseline_params,
                                        )
                                    except Exception:
                                        base_i = np.zeros_like(raw_proc_i)
                                    proc_cols.append(np.asarray(raw_proc_i, dtype=float))
                                    base_cols.append(np.asarray(base_i, dtype=float))
                                if len(proc_cols) > 0:
                                    processed_raw_data = np.column_stack(proc_cols)
                                    baseline_traces = np.column_stack(base_cols)

                                def _minus_dff_at_event(raw_proc_arr, baseline_arr, peak_idx, spike_type):
                                    p0 = int(peak_idx)
                                    n = int(raw_proc_arr.size)
                                    win_ms = _stats_window_ms(spike_type)
                                    half = max(2, int(round((win_ms * 0.25 / 1000.0) * fs_save)))
                                    s0 = max(0, p0 - half)
                                    e0 = min(n, p0 + half + 1)
                                    if e0 <= s0:
                                        return np.nan
                                    local = raw_proc_arr[s0:e0]
                                    if bool(effective_params.get('NEGATIVE_GOING', True)):
                                        pk = int(s0 + np.nanargmin(local))
                                    else:
                                        pk = int(s0 + np.nanargmax(local))
                                    f0 = float(baseline_arr[pk]) if 0 <= pk < baseline_arr.size else np.nan
                                    if (not np.isfinite(f0)) or abs(f0) <= 1e-12:
                                        return np.nan
                                    dff = 100.0 * (float(raw_proc_arr[pk]) - f0) / abs(f0)
                                    return float(-dff if bool(effective_params.get('NEGATIVE_GOING', True)) else dff)

                                def _event_waveforms_minus_dff(raw_proc_arr, baseline_arr, peaks, spike_type):
                                    out = []
                                    half = int(round((_stats_window_ms(spike_type) / 2.0 / 1000.0) * fs_save))
                                    if half < 2:
                                        return np.array([], dtype=object)
                                    for pp in np.asarray(peaks, dtype=int).ravel():
                                        s0 = int(pp) - half
                                        e0 = int(pp) + half
                                        if s0 < 0 or e0 > raw_proc_arr.size:
                                            continue
                                        denom = np.where(np.abs(baseline_arr[s0:e0]) > 1e-12, np.abs(baseline_arr[s0:e0]), np.nan)
                                        w = 100.0 * (raw_proc_arr[s0:e0] - baseline_arr[s0:e0]) / denom
                                        if bool(effective_params.get('NEGATIVE_GOING', True)):
                                            w = -w
                                        out.append(np.asarray(w, dtype=float))
                                    return np.array(out, dtype=object)

                                for cell_i, r in enumerate(res_list):
                                    if r is None:
                                        event_snr_cs.append(np.array([], dtype=float))
                                        event_snr_ss.append(np.array([], dtype=float))
                                        event_fwhm_cs.append(np.array([], dtype=float))
                                        event_fwhm_ss.append(np.array([], dtype=float))
                                        event_minus_dff_percent_cs.append(np.array([], dtype=float))
                                        event_minus_dff_percent_ss.append(np.array([], dtype=float))
                                        event_waveforms_minus_dff_percent_cs.append(np.array([], dtype=object))
                                        event_waveforms_minus_dff_percent_ss.append(np.array([], dtype=object))
                                        continue
                                    trace_stats = self._get_waveform_source_trace_for_stats(
                                        data,
                                        cell_i,
                                        params_override=effective_params,
                                        baseline_params_override=run_baseline_params,
                                        avg_frames_override=run_avg_frames,
                                        frame_mode_override=run_frame_mode,
                                    )
                                    if trace_stats is None:
                                        trace_stats = np.asarray(r.get('detrended', np.zeros(n_samples)), dtype=float)
                                    trace_stats = np.asarray(trace_stats, dtype=float).ravel()
                                    if trace_stats.size != n_samples:
                                        raise ValueError(
                                            f'Statistics trace for cell {cell_i} has {trace_stats.size} samples; '
                                            f'expected {n_samples}.'
                                        )
                                    cs_peaks_i = np.asarray(r.get('cs_peaks', []), dtype=int)
                                    ss_peaks_i = np.asarray(r.get('ss_peaks', []), dtype=int)
                                    cs_snr_i = np.asarray(compute_event_snrs(r, 'CS', fs_save, window_ms=_stats_window_ms('CS'), max_per_cell=None, trace_override=trace_stats), dtype=float)
                                    ss_snr_i = np.asarray(compute_event_snrs(r, 'SS', fs_save, window_ms=_stats_window_ms('SS'), max_per_cell=None, trace_override=trace_stats), dtype=float)
                                    cs_fwhm_i = np.asarray([
                                        _event_fwhm_from_trace(np.asarray(r.get('cs_trace', trace_stats), dtype=float), pp, fs_save, _stats_window_ms('CS'))
                                        for pp in cs_peaks_i
                                    ], dtype=float)
                                    ss_fwhm_i = np.asarray([
                                        _event_fwhm_from_trace(trace_stats, pp, fs_save, _stats_window_ms('SS'))
                                        for pp in ss_peaks_i
                                    ], dtype=float)
                                    raw_proc_i = processed_raw_data[:, cell_i] if processed_raw_data.ndim == 2 and cell_i < processed_raw_data.shape[1] else np.asarray(raw_data[:, cell_i], dtype=float)
                                    base_i = baseline_traces[:, cell_i] if baseline_traces.ndim == 2 and cell_i < baseline_traces.shape[1] else np.zeros_like(raw_proc_i)
                                    event_snr_cs.append(cs_snr_i)
                                    event_snr_ss.append(ss_snr_i)
                                    event_fwhm_cs.append(cs_fwhm_i[np.isfinite(cs_fwhm_i)])
                                    event_fwhm_ss.append(ss_fwhm_i[np.isfinite(ss_fwhm_i)])
                                    event_minus_dff_percent_cs.append(np.asarray([_minus_dff_at_event(raw_proc_i, base_i, pp, 'CS') for pp in cs_peaks_i], dtype=float))
                                    event_minus_dff_percent_ss.append(np.asarray([_minus_dff_at_event(raw_proc_i, base_i, pp, 'SS') for pp in ss_peaks_i], dtype=float))
                                    event_waveforms_minus_dff_percent_cs.append(_event_waveforms_minus_dff(raw_proc_i, base_i, cs_peaks_i, 'CS'))
                                    event_waveforms_minus_dff_percent_ss.append(_event_waveforms_minus_dff(raw_proc_i, base_i, ss_peaks_i, 'SS'))
                            else:
                                cs_traces = np.array([])
                                ss_traces = np.array([])
                                raw_sigmas = np.array([])
                        except Exception as exc:
                            raise RuntimeError(f'Failed to build detection export for {sname}: {exc}') from exc

                        analysis_settings = {
                            'app_version': APP_VERSION,
                            'detection_method': detection_method,
                            'two_step': bool(two_step),
                            'baseline_params': dict(run_baseline_params),
                            'frame_processing_mode': frame_mode_save,
                            'avg_frames': int(avg_frames_save),
                            'negative_going': bool(effective_params.get('NEGATIVE_GOING', True)),
                            'source_time_unit': source_time_unit,
                            'source_time_unit_source': source_time_unit_source,
                            'time_provenance': dict(time_provenance),
                            'trace_imputation': dict(trace_imputation),
                            'params': dict(effective_params),
                            'template_provenance': copy.deepcopy(run_template_provenance),
                            'stats_windows_ms': {'CS': _stats_window_ms('CS'), 'SS': _stats_window_ms('SS')},
                            'event_metric_units': {
                                'event_minus_dff_percent': '-dF/F (%) for negative-going traces',
                                'event_snr': 'amplitude / local MAD sigma, matching Spike Statistics',
                                'event_fwhm_ms': 'FWHM in ms, matching Spike Statistics source traces',
                            },
                        }

                        npz_payload = dict(
                                            time_ms=time_ms,
                                            raw_data=raw_data,
                                            processed_raw_data=processed_raw_data,
                                            baseline_traces=baseline_traces,
                                            cs_traces=cs_traces,
                                            ss_traces=ss_traces,
                                            spike_times_cs=np.array(data.get('spike_times_cs', []), dtype=object),
                                            spike_times_ss=np.array(data.get('spike_times_ss', []), dtype=object),
                                            cs_detection_attempted=np.asarray(data.get('cs_detection_attempted', []), dtype=bool),
                                            ss_detection_attempted=np.asarray(data.get('ss_detection_attempted', []), dtype=bool),
                                            cs_detection_status=np.asarray(data.get('cs_detection_status', []), dtype=str),
                                            ss_detection_status=np.asarray(data.get('ss_detection_status', []), dtype=str),
                                            cell_names=np.array(data.get('cell_names', [])),
                                            fs=fs_save,
                                            source_time_unit=np.asarray(source_time_unit),
                                            source_time_unit_source=np.asarray(source_time_unit_source),
                                            time_provenance_json=json.dumps(time_provenance),
                                            trace_imputation_json=json.dumps(trace_imputation),
                                            template_cs_bank=_template_bank_object_array(run_template_store.get('cs_templates', [])),
                                            template_ss_bank=_template_bank_object_array(run_template_store.get('ss_templates', [])),
                                            template_cs_fs=np.asarray(run_template_store.get('fs_cs', []), dtype=float),
                                            template_ss_fs=np.asarray(run_template_store.get('fs_ss', []), dtype=float),
                                            template_cs_sources=np.asarray([os.path.basename(str(value)) for value in run_template_store.get('cs_sources', [])], dtype=str),
                                            template_ss_sources=np.asarray([os.path.basename(str(value)) for value in run_template_store.get('ss_sources', [])], dtype=str),
                                            template_provenance_json=json.dumps(run_template_provenance),
                                            raw_sigmas=raw_sigmas,
                                            event_snr_cs=np.array(event_snr_cs, dtype=object),
                                            event_snr_ss=np.array(event_snr_ss, dtype=object),
                                            event_fwhm_cs=np.array(event_fwhm_cs, dtype=object),
                                            event_fwhm_ss=np.array(event_fwhm_ss, dtype=object),
                                            event_minus_dff_percent_cs=np.array(event_minus_dff_percent_cs, dtype=object),
                                            event_minus_dff_percent_ss=np.array(event_minus_dff_percent_ss, dtype=object),
                                            event_waveforms_minus_dff_percent_cs=np.array(event_waveforms_minus_dff_percent_cs, dtype=object),
                                            event_waveforms_minus_dff_percent_ss=np.array(event_waveforms_minus_dff_percent_ss, dtype=object),
                                            analysis_settings_json=json.dumps(analysis_settings),
                                            baseline_params_json=json.dumps(dict(run_baseline_params)),
                                            detection_params_json=json.dumps(effective_params))
                        settings_target = os.path.splitext(save_target)[0] + '_settings.json'
                        settings_snapshot = self._current_settings_snapshot()
                        settings_snapshot['params'] = dict(effective_params)
                        settings_snapshot['baseline_params'] = dict(run_baseline_params)
                        settings_snapshot['run_mode'] = {
                            'detection_method': detection_method,
                            'two_step': bool(two_step),
                        }
                        if isinstance(settings_snapshot.get('ui'), dict):
                            settings_snapshot['ui']['avg_frames'] = int(run_avg_frames)
                            settings_snapshot['ui']['baseline_method'] = str(
                                run_baseline_params.get('method', 'Median')
                            )
                            settings_snapshot['ui']['baseline_window_ms'] = float(
                                run_baseline_params.get('window_ms', 30.0)
                            )
                            settings_snapshot['ui']['baseline_percentile'] = float(
                                run_baseline_params.get('percentile', 20.0)
                            )
                            settings_snapshot['ui']['detection_tab_index'] = (
                                1 if detection_method == 'Template Matching' else 0
                            )
                        settings_snapshot.update({
                            'settings_kind': 'spike_detection_sidecar',
                            'results_file': os.path.basename(save_target),
                            'analysis_settings': analysis_settings,
                            'template_provenance': copy.deepcopy(run_template_provenance),
                        })
                        _write_atomic_npz_and_json(
                            save_target,
                            settings_target,
                            npz_payload,
                            settings_snapshot,
                        )
                        data['results_file'] = save_target
                        data['settings_file'] = settings_target
                        data['processed_raw_data'] = np.asarray(processed_raw_data, dtype=float).copy()
                        data['baseline_traces'] = np.asarray(baseline_traces, dtype=float).copy()
                        data['analysis_settings'] = copy.deepcopy(analysis_settings)
                        data['detection_run_context'] = {
                            'params': copy.deepcopy(dict(effective_params)),
                            'baseline_params': copy.deepcopy(dict(run_baseline_params)),
                            'avg_frames': int(run_avg_frames),
                            'frame_processing_mode': str(run_frame_mode),
                            'detection_method': str(detection_method),
                            'two_step': bool(two_step),
                            'template_provenance': copy.deepcopy(run_template_provenance),
                        }
                        data['detection_run_ok'] = True
                        data['detection_run_error'] = None
                        self._last_detection_completed_sessions.append(sname)
                        total_cells += n_cells
                        sessions_done += 1
                        if use_temp_file:
                            n_saved_temp += 1
                        else:
                            n_saved_main += 1
                        # update single-line status to indicate session finished
                        try:
                            if hasattr(self, 'text_stats') and self.text_stats is not None:
                                self.text_stats.setPlainText(f"Finished session {sess_idx+1}/{n_sessions}: {sname}")
                                QtWidgets.QApplication.processEvents()
                        except Exception:
                            pass
                    except Exception as e:
                        raise RuntimeError(
                            f'Failed to save detection results for {sname}: {e}'
                        ) from e
                except Exception as e:
                    raise RuntimeError(
                        f'Failed to prepare detection results for {sname}: {e}'
                    ) from e
            except Exception as e:
                _invalidate_detection_session(data, e)
                session_failures.append((sname, str(e)))
                continue
        # After all sessions processed: compute overall averaged statistics across sessions/cells
        try:
            for sname in self._last_detection_completed_sessions:
                try:
                    data = run_loaded_sessions.get(sname, {})
                    if data.get('detection_run_ok', False) is not True:
                        continue
                    res_list = data.get('results', [])
                    if not res_list:
                        continue
                    fs = float(data.get('fs', 1000.0))
                    tvec = np.array(data.get('time_ms', []))
                    duration_s = (tvec[-1] - tvec[0]) / 1000.0 if tvec.size>1 else np.nan
                    for cell_idx, res in enumerate(res_list):
                        if res is None:
                            continue
                        for spike_type in ('CS', 'SS'):
                            if _result_channel_attempted(res, spike_type):
                                global_channel_attempted[spike_type] += 1
                        trace_for_stats = self._get_waveform_source_trace_for_stats(
                            data,
                            cell_idx,
                            params_override=effective_params,
                            baseline_params_override=run_baseline_params,
                            avg_frames_override=run_avg_frames,
                            frame_mode_override=run_frame_mode,
                        )
                        try:
                            if duration_s and duration_s > 0:
                                if _result_channel_attempted(res, 'CS'):
                                    global_cs_rates.append(len(res.get('cs_peaks', [])) / duration_s)
                                if _result_channel_attempted(res, 'SS'):
                                    global_ss_rates.append(len(res.get('ss_peaks', [])) / duration_s)
                        except Exception:
                            pass
                        # CS events
                        try:
                            cs_window_ms = _stats_window_ms('CS')
                            cs_half_win = int((cs_window_ms / 2.0) * fs / 1000.0)
                            cs_peaks = np.array(res.get('cs_peaks', []), dtype=int)
                            cs_source = np.asarray(trace_for_stats, dtype=float) if trace_for_stats is not None else res.get('cs_trace', None)
                            if cs_source is not None and cs_peaks.size > 0:
                                cs_event_snrs = compute_event_snrs(
                                    res,
                                    'CS',
                                    fs,
                                    window_ms=cs_window_ms,
                                    max_per_cell=None,
                                    trace_override=cs_source,
                                )
                                global_cs_snrs.extend(cs_event_snrs)
                                cs_fwhm_source = np.asarray(res.get('cs_trace', cs_source), dtype=float)
                                chosen = _select_event_bank(cs_peaks, max_per_cell=None)
                                for p in chosen:
                                    fwhm = _event_fwhm_from_trace(cs_fwhm_source, p, fs, cs_window_ms)
                                    if np.isfinite(fwhm):
                                        global_cs_fwhm.append(fwhm)
                        except Exception:
                            pass
                        # SS events
                        try:
                            ss_window_ms = _stats_window_ms('SS')
                            ss_half_win = int((ss_window_ms / 2.0) * fs / 1000.0)
                            ss_peaks = np.array(res.get('ss_peaks', []), dtype=int)
                            ss_source = np.asarray(trace_for_stats, dtype=float) if trace_for_stats is not None else (res.get('ss_trace', None) if res.get('ss_trace', None) is not None else res.get('detrended', None))
                            if ss_source is not None and ss_peaks.size > 0:
                                ss_event_snrs = compute_event_snrs(
                                    res,
                                    'SS',
                                    fs,
                                    window_ms=ss_window_ms,
                                    max_per_cell=None,
                                    trace_override=ss_source,
                                )
                                global_ss_snrs.extend(ss_event_snrs)
                                chosen = _select_event_bank(ss_peaks, max_per_cell=None)
                                for p in chosen:
                                    s = int(p - ss_half_win); e = int(p + ss_half_win)
                                    if s < 0 or e > len(ss_source):
                                        continue
                                    wave = ss_source[s:e]
                                    if len(wave) != (2 * ss_half_win):
                                        continue
                                    if len(wave) > 5:
                                        wave = wave - np.mean(wave[:5])
                                    fwhm = _event_fwhm_from_trace(ss_source, p, fs, ss_window_ms)
                                    if np.isfinite(fwhm):
                                        global_ss_fwhm.append(fwhm)
                        except Exception:
                            pass
                except Exception:
                    continue
            cs_r_mean, cs_r_std, cs_r_n = mean_std_count(global_cs_rates)
            ss_r_mean, ss_r_std, ss_r_n = mean_std_count(global_ss_rates)
            cs_snr_mean, cs_snr_std, cs_snr_n = mean_std_count(global_cs_snrs)
            ss_snr_mean, ss_snr_std, ss_snr_n = mean_std_count(global_ss_snrs)
            cs_fwhm_mean, cs_fwhm_std, cs_fwhm_n = mean_std_count(global_cs_fwhm)
            ss_fwhm_mean, ss_fwhm_std, ss_fwhm_n = mean_std_count(global_ss_fwhm)

            # Replace info panel content with concise overall summary
            try:
                if hasattr(self, 'text_stats') and self.text_stats is not None:
                    summary = []
                    completion_label = 'Detection finished' if not session_failures else 'Detection finished with failures'
                    summary.append(f'{completion_label}: {sessions_done} sessions, {total_cells} cells')
                    if bool(effective_params.get('DETECTION_OVERRIDE', False)):
                        summary.append('Save mode: override ON (existing analyzed files may be overwritten)')
                    else:
                        summary.append('Save mode: override OFF (existing analyzed files are preserved)')
                    summary.append(f'Saved files: {n_saved_main} main, {n_saved_temp} temporary')
                    if session_failures:
                        summary.append(f'Failed sessions: {len(session_failures)}')
                        for failed_name, failed_reason in session_failures[:10]:
                            summary.append(f'  {failed_name}: {failed_reason}')
                        if len(session_failures) > 10:
                            summary.append(f'  ... and {len(session_failures) - 10} more')
                    summary.append(f"Method: {detection_method}")
                    if detection_method == 'Template Matching':
                        summary.append(
                            f"Template mode: {effective_params.get('TEMPLATE_MATCH_METHOD', 'LLR Probability Vector')} | "
                            f"CS templates: {len(run_template_store.get('cs_templates', []))}, "
                            f"SS templates: {len(run_template_store.get('ss_templates', []))}"
                        )
                        summary.append(f"Parallel matching: {'ON' if bool(effective_params.get('TEMPLATE_PARALLEL', False)) else 'OFF'}")
                        summary.append(f"Two-step detection: {'ON' if bool(two_step) else 'OFF'}")
                        summary.append(
                            f"Template thresholds (Sigma x MAD): CS sigma={effective_params.get('TEMPLATE_CS_SIGMA', 6.0):.2f}, "
                            f"SS sigma={effective_params.get('TEMPLATE_SS_SIGMA', 4.0):.2f}"
                        )
                    else:
                        summary.append(
                            f"Simple threshold criteria: SS height >= {effective_params.get('SS_THRESHOLD_SIGMA', 2.5):.2f}xMAD, "
                            f"CS FWHM > {effective_params.get('CS_MIN_FWHM_MS', 4.0):.2f} ms, "
                            f"SS min distance = {effective_params.get('SS_MIN_DIST_MS', 4.0):.2f} ms, "
                            f"SS blank centered on CS = {effective_params.get('SS_BLANK_MS', 18.0):.2f} ms, "
                            f"initial blank = {effective_params.get('INITIAL_BLANK_MS', 150.0):.2f} ms"
                        )
                    if global_channel_attempted['CS'] == 0:
                        if detection_method == 'Template Matching' and not run_template_store.get('cs_templates', []):
                            summary.append('Overall CS: Not run (template missing)')
                        else:
                            summary.append('Overall CS: No completed cell results')
                    else:
                        summary.append('Overall CS:')
                        summary.append(f'  Rate: {cs_r_mean:.2f}±{cs_r_std:.2f} Hz (cells: {cs_r_n}) | SNR: {cs_snr_mean:.2f}±{cs_snr_std:.2f} (events: {cs_snr_n}) | FWHM: {cs_fwhm_mean:.2f}±{cs_fwhm_std:.2f} ms (events: {cs_fwhm_n})')
                    if global_channel_attempted['SS'] == 0:
                        if detection_method == 'Template Matching' and not run_template_store.get('ss_templates', []):
                            summary.append('Overall SS: Not run (template missing)')
                        else:
                            summary.append('Overall SS: No completed cell results')
                    else:
                        summary.append('Overall SS:')
                        summary.append(f'  Rate: {ss_r_mean:.2f}±{ss_r_std:.2f} Hz (cells: {ss_r_n}) | SNR: {ss_snr_mean:.2f}±{ss_snr_std:.2f} (events: {ss_snr_n}) | FWHM: {ss_fwhm_mean:.2f}±{ss_fwhm_std:.2f} ms (events: {ss_fwhm_n})')
                    self.text_stats.setPlainText('\n'.join(summary))
                    self._scroll_info_to_bottom()
            except Exception:
                pass
        except Exception:
            pass

        if session_failures:
            details = '\n'.join(
                f'{name}: {reason}' for name, reason in session_failures[:10]
            )
            if len(session_failures) > 10:
                details += f'\n... and {len(session_failures) - 10} more'
            QMessageBox.warning(
                self,
                'Detection completed with failures',
                'Some sessions were not saved successfully:\n\n' + details,
            )

        return sessions_done, total_cells

    def open_detection_viewer(self):
        # prefer using currently selected session data from loaded_sessions
        data = None
        if self.selected_session and self.selected_session in self.loaded_sessions:
            data = self.loaded_sessions[self.selected_session]
        elif self.data is not None:
            data = self.data
        if not _session_has_complete_detection_results(data):
            reason = data.get('detection_run_error') if isinstance(data, dict) else None
            message = 'Run detection first (Spike Detection). No complete results are available.'
            if reason:
                message += f'\n\nLast run failed: {reason}'
            QMessageBox.warning(self, 'No detection', message)
            return
        dlg = DetectionViewerDialog(data, parent=self)
        dlg.exec()

    def open_stats_viewer(self):
        complete_sessions = [
            data
            for data in self.loaded_sessions.values()
            if _session_has_complete_detection_results(data)
        ]
        if not complete_sessions:
            QMessageBox.warning(
                self,
                'No detection',
                'Run detection first. No complete session results are available for statistics.',
            )
            return
        viewer_data = self.data if _session_has_complete_detection_results(self.data) else complete_sessions[0]
        dlg = StatsViewerDialog(viewer_data, parent=self)
        dlg.exec()

    def open_template_viewer(self):
        dlg = TemplateViewerDialog(self.template_store, parent=self)
        dlg.exec()

    def reset_app(self):
        if getattr(self, '_detection_running', False):
            QMessageBox.warning(
                self,
                'Detection in progress',
                'Wait for the current detection run to finish before resetting the app.',
            )
            return
        try:
            buttons = QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No
            reply = QMessageBox.question(self, 'Reset App', 'Reset application state and clear loaded sessions?', buttons)
            yes_btn = QMessageBox.StandardButton.Yes
        except Exception:
            # Fallback for bindings where StandardButton namespace differs
            buttons = QMessageBox.Yes | QMessageBox.No if hasattr(QMessageBox, 'Yes') else 1 | 0
            reply = QMessageBox.question(self, 'Reset App', 'Reset application state and clear loaded sessions?', buttons)
            yes_btn = QMessageBox.Yes if hasattr(QMessageBox, 'Yes') else 1
        if reply != yes_btn:
            return
        # Clear loaded data and UI
        try:
            self.loaded_sessions = {}
            self._denoise_cache = {}
            self.sessions = []
            self.session_names = []
            self.list_sessions.clear()
            self.combo_cell.clear()
            self.data = None
            self.selected_session = None
            self.selected_cell = 0
            self._last_session_load_failures = []
            # reset params to defaults
            self.params = {
                'NEGATIVE_GOING': True,
                'DETECTION_METHOD': 'Threshold',
                'DETECTION_OVERRIDE': False,
                'CS_LOW_CUT_HZ': 0.0,
                'CS_HIGH_CUT_HZ': 150.0,
                'CS_THRESHOLD_SIGMA': 6.0,
                'CS_MIN_DIST_MS': 25.0,
                'CS_MIN_FWHM_MS': 4.0,
                'SS_LOW_CUT_HZ': 0.0,
                'SS_HIGH_CUT_HZ': 0.0,
                'SS_THRESHOLD_SIGMA': 2.5,
                'SS_MIN_DIST_MS': 4.0,
                'SS_BLANK_MS': 18.0,
                'INITIAL_BLANK_MS': 150.0,
                'CS_FILTER_ORDER': 4,
                'SS_FILTER_ORDER': 4,
                'FRAME_PROCESSING_MODE': 'Rolling average',
                'TEMPLATE_CS_WINDOW_MS': 30.0,
                'TEMPLATE_SS_WINDOW_MS': 8.0,
                'TEMPLATE_MATCH_METHOD': 'LLR Probability Vector',
                'TEMPLATE_PARALLEL': False,
                'TEMPLATE_CS_SIGMA': 6.0,
                'TEMPLATE_SS_SIGMA': 4.0,
                'LOCAL_BASELINE': False,
                'LOCAL_BASELINE_SS_MS': 50.0,
                'LOCAL_BASELINE_CS_MS': 200.0,
                'DENOISE_ENABLED': False,
                'DENOISE_APPLY_TO_CS': False,
                'DENOISE_F_MIN_HZ': 3.0,
                'DENOISE_F_MAX_HZ': 1000.0,
                'DENOISE_N_FREQS': 72,
                'DENOISE_MAX_CLUSTERS': 20,
                'DENOISE_MIN_CLUSTERS': 2,
                'DENOISE_MAX_PCA_COMPONENTS': 20,
                'DENOISE_THRESHOLD_SIGMA': 1.5,
                'DENOISE_ATTENUATION_MIN': 0.25,
                'DENOISE_SOFT_THRESHOLD': False,
                'DENOISE_MOVING_CYCLES': 1.0,
                'DENOISE_MAX_TIMEPOINTS_FOR_CLUSTERING': 10000,
                'DENOISE_EVENT_REFINE_ENABLED': True,
                'DENOISE_EVENT_REFINE_WINDOW_MS': 20.0,
                'DENOISE_EVENT_REFINE_SIGMA': 2.0,
                'DENOISE_EVENT_REFINE_PC1_Z_CUTOFF': -0.5,
                'DENOISE_EVENT_REFINE_ATTENUATION': 0.6,
                'LINE_WIDTH_SCALE': 0.7,
                'RAW_SCALE_BAR_UNIT': 'Sigma',
                'STATS_CS_BG_ALPHA': 0.3,
                'STATS_SS_BG_ALPHA': 0.003,
            }
            _set_user_linewidth_scale(self.params.get('LINE_WIDTH_SCALE', 0.7))
            self.template_store = {
                'cs_templates': [],
                'ss_templates': [],
                'fs_cs': [],
                'fs_ss': [],
                'cs_sources': [],
                'ss_sources': [],
            }
            # reset baseline params and UI controls
            self.baseline_params = {
                'method': 'Median',
                'window_ms': 30.0,
                'percentile': 20.0,
            }
            self.combo_baseline_method.setCurrentText(self.baseline_params['method'])
            self.spin_baseline_window.setValue(self.baseline_params['window_ms'])
            self.spin_baseline_percentile.setValue(self.baseline_params['percentile'])
            # reset detection UI controls
            try:
                self._apply_detection_params_to_controls()
                self._sync_detection_controls_to_params()
                self.on_denoise_toggle()
            except Exception:
                pass
            try:
                if hasattr(self, 'tabs_detection') and self.tabs_detection is not None:
                    self.tabs_detection.setCurrentIndex(0)
                if hasattr(self, 'chk_detection_override') and self.chk_detection_override is not None:
                    self.chk_detection_override.setChecked(False)
                self.update_template_status_label()
            except Exception:
                pass
            # clear canvas and stats
            try:
                self.canvas.figure.clf()
                self.canvas.ax = self.canvas.figure.add_subplot(111)
                self.canvas.draw()
            except Exception:
                pass
            try:
                self.text_stats.clear()
            except Exception:
                pass
        except Exception as e:
            QMessageBox.critical(self, 'Reset Error', f'Failed to reset application: {e}')

    def refresh_sessions(self):
        if not self.master_folder:
            QMessageBox.warning(self, 'No folder', 'Please select a master folder first.')
            return
        candidates = []
        names = []
        preloaded = {}
        skipped_invalid = 0
        invalid_sessions = []
        # Top-level files only: do not traverse subfolders for session discovery.
        try:
            default_fs = float(self.params.get('FS', 1000.0))
            for name in sorted(os.listdir(self.master_folder)):
                fp = os.path.join(self.master_folder, name)
                if not os.path.isfile(fp):
                    continue
                ext = os.path.splitext(name)[1].lower()
                if ext in {'.xlsx', '.csv', '.npz'}:
                    try:
                        data = load_session_path(fp, default_fs=default_fs)
                        raw = np.asarray(data.get('raw_data', []), dtype=float)
                        t = np.asarray(data.get('time_ms', []), dtype=float)
                        cell_names = list(data.get('cell_names', []))
                        if raw.ndim != 2 or raw.shape[0] < 2 or raw.shape[1] < 1 or t.size < 2 or len(cell_names) < 1:
                            raise ValueError(
                                'session must contain at least two samples and one named cell trace'
                            )
                        candidates.append(fp)
                        names.append(name)
                        preloaded[name] = data
                    except Exception as exc:
                        skipped_invalid += 1
                        invalid_sessions.append((name, str(exc)))
        except Exception as exc:
            QMessageBox.warning(
                self,
                'Folder scan error',
                f'Failed while scanning {self.master_folder}: {exc}',
            )
        self.sessions = candidates
        self.session_names = names
        # populate compact combo box
        self.list_sessions.clear()
        for n in self.session_names:
            self.list_sessions.addItem(n)
        self.loaded_sessions = preloaded
        self._last_session_load_failures = list(invalid_sessions)
        try:
            self.statusBar().showMessage(
                f'Master folder: {self.master_folder} | sessions: {len(candidates)}, skipped invalid: {skipped_invalid}'
            )
        except Exception:
            pass
        if invalid_sessions:
            details = '\n'.join(
                f'{name}: {reason}' for name, reason in invalid_sessions[:10]
            )
            if len(invalid_sessions) > 10:
                details += f'\n... and {len(invalid_sessions) - 10} more'
            QMessageBox.warning(
                self,
                'Skipped invalid session files',
                f'{len(invalid_sessions)} file(s) were not loaded:\n\n{details}',
            )
        if self.sessions:
            # set current index and explicitly call handler to load session
            self.list_sessions.setCurrentIndex(0)
            try:
                self.on_session_select(0)
            except Exception:
                pass

    def on_session_select(self, idx=None):
        # idx may be passed from QComboBox signal or we read currentIndex
        try:
            if idx is None:
                idx = int(self.list_sessions.currentIndex())
        except Exception:
            return
        if idx < 0 or idx >= len(self.sessions):
            return
        session_path = self.sessions[idx]
        session_name = self.session_names[idx]
        self.selected_session = session_name
        if session_name not in self.loaded_sessions:
            data = self.load_session(session_path)
            if data is not None:
                self.loaded_sessions[session_name] = data
        # set current data reference for single-session visualizations
        if self.selected_session in self.loaded_sessions:
            self.data = self.loaded_sessions[self.selected_session]
        self.update_cell_selector()
        self.update_plot()

    def load_session(self, session_path):
        try:
            return load_session_path(session_path, default_fs=float(self.params.get('FS', 1000.0)))
        except FileNotFoundError as e:
            QMessageBox.warning(self, 'No data', str(e))
            return None
        except ValueError as e:
            QMessageBox.warning(self, 'Unsupported file', str(e))
            return None
        except Exception as e:
            QMessageBox.warning(self, 'Load error', f'Failed to load session: {e}')
            return None

    def update_cell_selector(self):
        self.combo_cell.clear()
        if self.selected_session and self.selected_session in self.loaded_sessions:
            data = self.loaded_sessions[self.selected_session]
            for name in data['cell_names']:
                self.combo_cell.addItem(name)
            self.combo_cell.setCurrentIndex(0)
            self.selected_cell = 0

    def on_cell_change(self):
        self.selected_cell = self.combo_cell.currentIndex()
        self.update_plot()

    def update_info_text(self):
        if not self.selected_session or self.selected_session not in self.loaded_sessions:
            return
        data = self.loaded_sessions[self.selected_session]
        idx = max(0, self.selected_cell)
        t = data['time_ms']
        duration_s = (t[-1] - t[0]) / 1000.0
        n_samples = len(t)
        fs = float(data['fs'])
        txt = f"Session: {self.selected_session}\n"
        session_path = data.get('session_path', None) or data.get('path', None) or data.get('source_path', None)
        if session_path:
            txt += f"Path: {session_path}\n"
        txt += f"Cell: {data['cell_names'][idx]}\n"
        txt += f"Duration: {duration_s:.2f} s\n"
        txt += f"Samples: {n_samples}\n"
        txt += f"Fs: {fs:.1f} Hz"
        self.text_stats.setPlainText(txt)
        self._scroll_info_to_top()

    def _scroll_info_to_bottom(self):
        try:
            cursor = self.text_stats.textCursor()
            cursor.movePosition(QtGui.QTextCursor.MoveOperation.End)
            self.text_stats.setTextCursor(cursor)
        except Exception:
            try:
                self.text_stats.moveCursor(QtGui.QTextCursor.End)
            except Exception:
                pass
        try:
            bar = self.text_stats.verticalScrollBar()
            bar.setValue(bar.maximum())
        except Exception:
            pass

    def _scroll_info_to_top(self):
        try:
            bar = self.text_stats.verticalScrollBar()
            bar.setValue(bar.minimum())
        except Exception:
            pass

    def on_slider_time_changed(self):
        self.slider_position = self.slider_time.value() / 1000.0
        self.update_plot()

    def on_window_changed(self):
        # Update window size from control and refresh plot
        try:
            self.window_ms = float(self.spin_window.value())
        except Exception:
            self.window_ms = float(self.window_ms)
        self.update_plot()

    def update_plot(self):
        _clear_preview_error_status(self)
        self.canvas.figure.clf()
        ax = self.canvas.figure.add_subplot(111)
        # ensure top and right spines are hidden even when no data is plotted
        try:
            ax.spines['top'].set_visible(False)
        except Exception:
            pass
        try:
            ax.spines['right'].set_visible(False)
        except Exception:
            pass
        if not self.selected_session or self.selected_session not in self.loaded_sessions:
            ax.text(0.5, 0.5, 'No data loaded', ha='center')
            self.canvas.draw()
            return
        data = self.loaded_sessions[self.selected_session]
        idx = max(0, self.selected_cell)
        raw = data['raw_data'][:, idx]
        t = data['time_ms']
        fs = float(data['fs'])
        # Apply averaging (smoothing) if requested, then compute baseline on processed signal
        frames = int(self.spin_avg_frames.value()) if hasattr(self, 'spin_avg_frames') else 0
        raw_proc = apply_frame_processing(raw, frames=frames, mode=self._get_frame_processing_mode())
        baseline = self.compute_baseline(raw_proc, fs)
        # Sliding window using center slider + window size
        t_min, t_max = t[0], t[-1]
        center_pct = float(self.slider_time.value()) / 1000.0 if hasattr(self, 'slider_time') else 0.0
        total_ms = t_max - t_min
        center_time = t_min + center_pct * total_ms
        window_ms = float(self.spin_window.value()) if hasattr(self, 'spin_window') else (500.0)
        start_time = center_time - window_ms / 2.0
        end_time = center_time + window_ms / 2.0
        # Clamp to valid range
        if start_time < t_min:
            start_time = t_min
            end_time = min(t_min + window_ms, t_max)
        if end_time > t_max:
            end_time = t_max
            start_time = max(t_min, t_max - window_ms)
        mask = (t >= start_time) & (t <= end_time)
        # Plot: either raw + baseline OR baseline-corrected (replace raw)
        # If baseline method is 'Disable', do not apply or show baseline correction
        # Plot selection: raw / baseline-corrected / CS-filter / SS-filter (CS/SS mutually exclusive)
        method = self.baseline_params.get('method', '')
        use_baseline_vis = (method != 'Disable' and getattr(self, 'chk_show_baseline', None) and self.chk_show_baseline.isChecked())
        try:
            vis_source = (raw_proc - baseline) if use_baseline_vis else raw_proc
        except Exception:
            vis_source = raw_proc

        denoise_meta = None
        if bool(self.params.get('DENOISE_ENABLED', False)):
            try:
                corrected_src = np.asarray(raw_proc - baseline, dtype=float)
                cache_key = (self.selected_session, int(idx), 'main_plot')
                vis_source, denoise_meta = self._apply_denoise_trace(corrected_src, fs, cache_key=cache_key)
                if not isinstance(denoise_meta, dict) or not bool(denoise_meta.get('ok', False)):
                    reason = denoise_meta.get('error', 'unknown denoising error') if isinstance(denoise_meta, dict) else 'missing denoising status'
                    raise RuntimeError(str(reason))
            except Exception as exc:
                message = f'Denoising preview unavailable: {exc}'
                ax.text(0.5, 0.5, message, ha='center', va='center', color='#B00020', wrap=True)
                ax.set_title(f"{data['cell_names'][idx]} Raw Trace", fontweight='bold')
                ax.set_xlabel('Time (ms)')
                ax.set_ylabel('Signal')
                _show_preview_error_status(self, message)
                self.canvas.draw()
                return

        # If any of the visualization checkboxes are active, force black plotting
        # and suppress figure legend for clarity per user request.
        try:
            any_vis_override = False
            if (getattr(self, 'chk_show_baseline', None) and self.chk_show_baseline.isChecked()) or \
               (getattr(self, 'chk_show_cs', None) and self.chk_show_cs.isChecked()) or \
               (getattr(self, 'chk_show_ss', None) and self.chk_show_ss.isChecked()):
                any_vis_override = True
            # Determine the main display color when override is active (follow raw color scheme)
            if any_vis_override:
                try:
                    color_main = self.colors.get('raw', '#333333')
                except Exception:
                    color_main = '#333333'
            else:
                color_main = None
        except Exception:
            any_vis_override = False
            color_main = None

        # If CS filter visualization is requested
        if getattr(self, 'chk_show_cs', None) and self.chk_show_cs.isChecked():
            try:
                cs_vis = apply_filter(vis_source, fs, low=float(self.spin_cs_low.value()), high=float(self.spin_cs_high.value()), order=int(self.spin_cs_order.value()))
                vis_for_ylim = cs_vis
                plot_color = color_main if color_main is not None else self.colors.get('baseline', '#FFC20A')
                ax.plot(t[mask], cs_vis[mask], color=plot_color, lw=_get_linewidth(1.2), label='CS filter')
            except Exception as exc:
                vis_for_ylim = vis_source
                message = f'CS filter unavailable: {exc}'
                ax.text(0.02, 0.95, message, transform=ax.transAxes, va='top', color='#B00020')
                _show_preview_error_status(self, message)

        # If SS filter visualization is requested
        elif getattr(self, 'chk_show_ss', None) and self.chk_show_ss.isChecked():
            try:
                ss_vis = apply_filter(vis_source, fs, low=float(self.spin_ss_low.value()), high=float(self.spin_ss_high.value()), order=int(self.spin_ss_order.value()))
                vis_for_ylim = ss_vis
                plot_color = color_main if color_main is not None else '#2ca02c'
                ax.plot(t[mask], ss_vis[mask], color=plot_color, lw=_get_linewidth(1.2), label='SS filter')
            except Exception as exc:
                vis_for_ylim = vis_source
                message = f'SS filter unavailable: {exc}'
                ax.text(0.02, 0.95, message, transform=ax.transAxes, va='top', color='#B00020')
                _show_preview_error_status(self, message)

        else:
            # Default: plot raw or baseline-corrected depending on checkbox
            vis_for_ylim = vis_source
            if bool(self.params.get('DENOISE_ENABLED', False)):
                lbl = 'Denoised'
            else:
                lbl = 'Baseline-corrected' if use_baseline_vis else 'Raw'
            plot_color = color_main if color_main is not None else self.colors.get('raw', '#333333')
            ax.plot(t[mask], vis_source[mask], color=plot_color, alpha=0.9, lw=_get_linewidth(1), label=lbl)
            # Optionally overlay baseline (when baseline method active and available)
            try:
                # Hide baseline overlay when simplified/black view is active
                if not any_vis_override and method != 'Disable' and baseline is not None:
                    ax.plot(t[mask], baseline[mask], color=self.colors.get('baseline', '#FFC20A'), ls='--', lw=_get_linewidth(2), label='Baseline')
            except Exception:
                pass

        try:
            if bool(self.params.get('DENOISE_ENABLED', False)) and isinstance(denoise_meta, dict):
                info = 'k=na'
                if denoise_meta.get('ok', False):
                    k = int(denoise_meta.get('n_clusters', 1))
                    atten = 100.0 * float(np.mean(np.asarray(denoise_meta.get('attenuation_mask', np.ones_like(vis_source))) < 0.99))
                    info = f'k={k}, atten={atten:.1f}%'
                ax.text(0.98, 0.96, f'Denoising ON ({info})', ha='right', va='top', fontsize=10, transform=ax.transAxes)
        except Exception:
            pass

        # Draw shaded selected template intervals (current type)
        try:
            for tp, col in [('CS', '#009E73'), ('SS', '#D55E00')]:
                intervals = self.template_selected_intervals_ms.get(tp, []) if hasattr(self, 'template_selected_intervals_ms') else []
                for s_ms, e_ms in intervals:
                    if e_ms < start_time or s_ms > end_time:
                        continue
                    ax.axvspan(max(s_ms, start_time), min(e_ms, end_time), color=col, alpha=0.18, lw=0)
        except Exception:
            pass
        ax.set_title(f"{data['cell_names'][idx]} Raw Trace", fontweight='bold')
        ax.set_xlabel('Time (ms)')
        ax.set_ylabel('Signal')
        # tidy legend (no frame) unless user requested simplified black view
        try:
            if not any_vis_override:
                ax.legend(frameon=False)
        except Exception:
            pass
        try:
            ax.spines['top'].set_visible(False)
        except Exception:
            pass
        try:
            ax.spines['right'].set_visible(False)
        except Exception:
            pass
        # Y-Range semantics: if spin_zoom (Y-Range) > 0, center plot on trace and show that full range.
        # If 0 => auto-scale with padding.
        y_range = float(self.spin_zoom.value()) if hasattr(self, 'spin_zoom') else 0.0
        if np.any(mask):
            v = vis_for_ylim[mask]
            vmin = np.min(v); vmax = np.max(v)
            span = vmax - vmin
            local_std = np.std(v) if len(v) > 0 else 1.0
            if y_range <= 0.0:
                pad = max(span * 0.05, local_std * 0.5, 1e-9)
                ax.set_ylim(vmin - pad, vmax + pad)
            else:
                center = 0.5 * (vmax + vmin)
                half_range = float(y_range) / 2.0
                ax.set_ylim(center - half_range, center + half_range)
            ax.set_xlim(start_time, end_time)
        self.canvas.figure.tight_layout()
        try:
            self.canvas.draw_idle()
        except Exception:
            self.canvas.draw()
        self.update_info_text()
    def compute_baseline(self, trace, fs, baseline_params=None):
        settings = self.baseline_params if baseline_params is None else baseline_params
        method = settings['method']
        window_ms = settings['window_ms']
        window_samples = int(window_ms * fs / 1000.0)
        # safety caps to avoid extreme window sizes that kill performance
        max_samples_cap = max(5, min(len(trace)//2, 5000))
        if window_samples < 5:
            window_samples = 5
        if window_samples > max_samples_cap:
            window_samples = max_samples_cap
        if method == 'Percentile':
            percentile = settings['percentile']
            baseline = percentile_filter(trace, percentile, size=window_samples)
        elif method == 'Median':
            from scipy.ndimage import median_filter
            baseline = median_filter(trace, size=window_samples)
        else:
            baseline = trace * 0
        return baseline

    def export_figure(self):
        if self.data is None:
            QMessageBox.warning(self, 'No data', 'Load a session and plot something first.')
            return
        try:
            filename = save_figure_with_dialog(
                lambda title, default, flt: QFileDialog.getSaveFileName(self, title, default, flt),
                self.canvas.figure,
                default_name='figure.svg',
            )
            if filename:
                QMessageBox.information(self, 'Saved', f'Figure saved as {filename}')
        except Exception as e:
            QMessageBox.critical(self, 'Error', f'Failed to save figure: {e}')
class DetectionSettingsDialog(QtWidgets.QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle('Detection Settings')
        self.resize(*_scaled_size(400, 400))
        self.parent_win = parent
        layout = QtWidgets.QVBoxLayout()
        form = QtWidgets.QFormLayout()
        p = parent.params if parent is not None else {}
        # Filtering settings
        self.spin_cs_low = QtWidgets.QDoubleSpinBox(); self.spin_cs_low.setRange(0.0, 5000.0); self.spin_cs_low.setValue(p.get('CS_LOW_CUT_HZ',0.0))
        self.spin_cs_high = QtWidgets.QDoubleSpinBox(); self.spin_cs_high.setRange(0.0, 5000.0); self.spin_cs_high.setValue(p.get('CS_HIGH_CUT_HZ',150.0))
        self.spin_cs_thresh = QtWidgets.QDoubleSpinBox(); self.spin_cs_thresh.setRange(0.1, 50.0); self.spin_cs_thresh.setValue(p.get('CS_THRESHOLD_SIGMA',6.0))
        self.spin_ss_low = QtWidgets.QDoubleSpinBox(); self.spin_ss_low.setRange(0.0,5000.0); self.spin_ss_low.setValue(p.get('SS_LOW_CUT_HZ',0.0))
        self.spin_ss_high = QtWidgets.QDoubleSpinBox(); self.spin_ss_high.setRange(0.0,5000.0); self.spin_ss_high.setValue(p.get('SS_HIGH_CUT_HZ',0.0))
        self.spin_ss_thresh = QtWidgets.QDoubleSpinBox(); self.spin_ss_thresh.setRange(0.1,50.0); self.spin_ss_thresh.setValue(p.get('SS_THRESHOLD_SIGMA',2.5))
        form.addRow('CS low cut (Hz, 0=off):', self.spin_cs_low)
        form.addRow('CS high cut (Hz, 0=off):', self.spin_cs_high)
        form.addRow('CS threshold (sigma):', self.spin_cs_thresh)
        # CS min dist is managed in Advanced Settings (SettingsDialog)
        form.addRow('SS low cut (Hz, 0=off):', self.spin_ss_low)
        form.addRow('SS high cut (Hz, 0=off):', self.spin_ss_high)
        form.addRow('SS threshold (sigma):', self.spin_ss_thresh)
        # SS min dist / SS blank moved to Advanced Settings (use parent.params)
        layout.addLayout(form)
        btns = QtWidgets.QHBoxLayout()
        ok = QtWidgets.QPushButton('OK'); cancel = QtWidgets.QPushButton('Cancel')
        ok.clicked.connect(self.accept); cancel.clicked.connect(self.reject)
        btns.addStretch(1); btns.addWidget(ok); btns.addWidget(cancel)
        layout.addLayout(btns)
        self.setLayout(layout)
    def get_params(self):
        return {
            'CS_LOW_CUT_HZ': float(self.spin_cs_low.value()),
            'CS_HIGH_CUT_HZ': float(self.spin_cs_high.value()),
            'CS_THRESHOLD_SIGMA': float(self.spin_cs_thresh.value()),
            'CS_MIN_DIST_MS': float(self.parent_win.params.get('CS_MIN_DIST_MS', 25.0)) if hasattr(self, 'parent_win') and self.parent_win is not None else 25.0,
            'CS_MIN_FWHM_MS': float(self.parent_win.params.get('CS_MIN_FWHM_MS', 4.0)) if hasattr(self, 'parent_win') and self.parent_win is not None else 4.0,
            'SS_LOW_CUT_HZ': float(self.spin_ss_low.value()),
            'SS_HIGH_CUT_HZ': float(self.spin_ss_high.value()),
            'SS_THRESHOLD_SIGMA': float(self.spin_ss_thresh.value()),
            'SS_MIN_DIST_MS': float(self.parent_win.params.get('SS_MIN_DIST_MS', 4.0)) if hasattr(self, 'parent_win') and self.parent_win is not None else 4.0,
            'SS_BLANK_MS': float(self.parent_win.params.get('SS_BLANK_MS', 18.0)) if hasattr(self, 'parent_win') and self.parent_win is not None else 18.0,
        }
    # (Moved compute_baseline and export_figure into MainWindow)


class SliderViewerDialog(QtWidgets.QDialog):
    def __init__(self, data, parent=None):
        super().__init__(parent)
        self.setWindowTitle('Slider Viewer')
        # Base scaled size, then shrink further on low-resolution screens (e.g., 1080p)
        w, h = _scaled_size(1020, 700)
        try:
            app = QtWidgets.QApplication.instance()
            screen = app.primaryScreen() if app is not None else None
            scr_h = None
            if screen is not None:
                try:
                    scr_h = int(screen.size().height())
                except Exception:
                    try:
                        scr_h = int(screen.geometry().height())
                    except Exception:
                        scr_h = None
        except Exception:
            scr_h = None
        # If low-resolution screen, enforce a 30% smaller logical size
        s = _get_screen_scale()
        if scr_h is not None and scr_h <= 1080:
            # compute target size based on logical pixels (reduce influence of DPI)
            w = int(1000 * 0.7 / max(1.0, s))
            h = int(700 * 0.7 / max(1.0, s))
        else:
            self.resize(w, h)
            # when not low-res, already resized above; return early
            # (keep existing resize behavior)
            pass
        # apply final resize for low-res branch
        try:
            if scr_h is not None and scr_h <= 1080:
                self.resize(w, h)
        except Exception:
            self.resize(w, h)
        self.data = data
        self.fig = _make_figure(8, 6)
        self.canvas = FigureCanvas(self.fig)
        self.ax_raw = self.fig.add_subplot(311)
        self.ax_cs = self.fig.add_subplot(312, sharex=self.ax_raw)
        self.ax_ss = self.fig.add_subplot(313, sharex=self.ax_raw)

        # Controls
        self.slider_time = QtWidgets.QSlider()
        self.slider_time.setOrientation(ORIENT_HORIZONTAL)
        self.slider_time.setMinimum(0)
        self.slider_time.setMaximum(1000)
        self.slider_time.setValue(200)
        self.slider_time.valueChanged.connect(self.update_plot)

        self.spin_zoom = QtWidgets.QDoubleSpinBox(); self.spin_zoom.setRange(0.0, 1e6); self.spin_zoom.setValue(0.0)
        self.spin_zoom.valueChanged.connect(self.update_plot)

        # Controls row (move on top of plot)
        layout = QtWidgets.QVBoxLayout()
        hl = QtWidgets.QHBoxLayout(); hl.addWidget(QtWidgets.QLabel('Time:')); hl.addWidget(self.slider_time)
        # start time label
        self.lbl_start_time = QtWidgets.QLabel('Start: 0 ms')
        hl.addWidget(self.lbl_start_time)
        hl.addWidget(QtWidgets.QLabel('Y-Range (0=auto):')); hl.addWidget(self.spin_zoom)
        # Export button
        btn_export = QtWidgets.QPushButton('Save Figure')
        btn_export.clicked.connect(self.save_figure)
        hl.addWidget(btn_export)
        layout.addLayout(hl)
        layout.addWidget(self.canvas)
        self.setLayout(layout)

        # default cell
        self.cell_idx = 0
        self.update_plot()

    def update_plot(self):
        raw = self.data['raw_data'][:, self.cell_idx]
        t = _validated_time_axis_ms(self.data['time_ms'], len(raw))
        fs = float(self.data['fs'])
        center_pct = self.slider_time.value() / 1000.0
        n = len(t)
        win_ms = 500.0
        total_ms = t[-1] - t[0]
        center_time = t[0] + center_pct * total_ms
        start_time = center_time - win_ms/2.0
        mask = (t >= start_time) & (t <= center_time + win_ms/2.0)
        # update start time label
        try:
            self.lbl_start_time.setText(f'Start: {int(start_time)} ms')
        except Exception:
            pass
        zoom = float(self.spin_zoom.value())

        self.fig.suptitle(f"Cell: {self.data['cell_names'][self.cell_idx]}")
        parent = self.parent()
        _clear_preview_error_status(parent)
        colors = parent.colors if parent is not None else {'raw':'#333333','drift':'#FFC20A','cs':'#009E73','ss':'#D55E00','cs_th':'#56B4E9','ss_th':'#CC79A7'}
        params = parent.params if parent is not None else {}
        self.ax_raw.clear(); self.ax_cs.clear(); self.ax_ss.clear()
        # apply frame-based averaging for visualization if enabled
        frames = int(parent.spin_avg_frames.value()) if (parent is not None and hasattr(parent, 'spin_avg_frames')) else 0
        mode = parent._get_frame_processing_mode() if (parent is not None and hasattr(parent, '_get_frame_processing_mode')) else 'Rolling average'
        raw_viz = apply_frame_processing(raw, frames=frames, mode=mode)

        # compute baseline using GUI baseline settings (after averaging)
        baseline_gui = parent.compute_baseline(raw_viz, fs) if (parent is not None and hasattr(parent, 'compute_baseline')) else np.zeros_like(raw_viz)
        detrended_gui = raw_viz - baseline_gui
        detrended_for_ss = detrended_gui
        detrended_for_cs = detrended_gui
        if parent is not None and hasattr(parent, '_apply_denoise_trace') and bool(params.get('DENOISE_ENABLED', False)):
            try:
                cache_key = ('detection_preview', id(self.data), int(self.cell_idx))
                denoised_gui, denoise_meta = parent._apply_denoise_trace(detrended_gui, fs, cache_key=cache_key)
                if not isinstance(denoise_meta, dict) or not bool(denoise_meta.get('ok', False)):
                    reason = denoise_meta.get('error', 'unknown denoising error') if isinstance(denoise_meta, dict) else 'missing denoising status'
                    raise RuntimeError(str(reason))
                detrended_for_ss = denoised_gui
                if bool(params.get('DENOISE_APPLY_TO_CS', False)):
                    detrended_for_cs = denoised_gui
            except Exception as exc:
                message = f'Denoising preview unavailable: {exc}'
                self.ax_raw.text(0.5, 0.5, message, ha='center', va='center', color='#B00020', wrap=True)
                _show_preview_error_status(parent, message)
                self.canvas.draw()
                return
        pre_detr_viz = detrended_gui * (-1.0 if params.get('NEGATIVE_GOING', True) else 1.0)
        pre_detr_cs = detrended_for_cs * (-1.0 if params.get('NEGATIVE_GOING', True) else 1.0)
        pre_detr_ss = detrended_for_ss * (-1.0 if params.get('NEGATIVE_GOING', True) else 1.0)
        try:
            det = process_cell_simple(
                raw_viz,
                fs,
                negative_going=params.get('NEGATIVE_GOING', True),
                cs_low_cut=params.get('CS_LOW_CUT_HZ', 0.0),
                cs_high_cut=params.get('CS_HIGH_CUT_HZ', 150.0),
                cs_thresh_sigma=params.get('CS_THRESHOLD_SIGMA', 6.0),
                cs_min_dist_ms=params.get('CS_MIN_DIST_MS', 25.0),
                cs_min_fwhm_ms=params.get('CS_MIN_FWHM_MS', 4.0),
                ss_low_cut=params.get('SS_LOW_CUT_HZ', 0.0),
                ss_high_cut=params.get('SS_HIGH_CUT_HZ', 0.0),
                ss_thresh_sigma=params.get('SS_THRESHOLD_SIGMA', 2.5),
                ss_min_dist_ms=params.get('SS_MIN_DIST_MS', 4.0),
                ss_blank_ms=params.get('SS_BLANK_MS', 18.0),
                initial_blank_ms=params.get('INITIAL_BLANK_MS', 150.0),
                cs_order=int(params.get('CS_FILTER_ORDER', 4)),
                ss_order=int(params.get('SS_FILTER_ORDER', 4)),
                use_preprocessed=True,
                pre_detrended=pre_detr_viz,
                pre_detrended_cs=pre_detr_cs,
                pre_detrended_ss=pre_detr_ss,
                pre_baseline=baseline_gui,
                local_baseline=bool(params.get('LOCAL_BASELINE', False)),
                local_baseline_cs_ms=float(params.get('LOCAL_BASELINE_CS_MS', 200.0)),
                local_baseline_ss_ms=float(params.get('LOCAL_BASELINE_SS_MS', 50.0)),
            )
        except Exception as exc:
            message = f'Detection preview unavailable: {exc}'
            self.ax_raw.text(
                0.5,
                0.5,
                message,
                ha='center',
                va='center',
                color='#B00020',
                wrap=True,
            )
            _show_preview_error_status(parent, message)
            self.canvas.draw()
            return

        # baseline_display should be the baseline estimated for the raw (after averaging).
        # Use the GUI baseline (computed above) or the one returned by detection if present.
        baseline_display = det.get('baseline', baseline_gui) if det.get('baseline', None) is not None else baseline_gui
        # show corrected-only or raw+baseline depending on checkbox
        if getattr(parent, 'chk_show_baseline', None) and parent.chk_show_baseline.isChecked():
            corrected = raw_viz - det['baseline']
            vis_signal = corrected
            self.ax_raw.plot(t[mask], vis_signal[mask], color=colors.get('raw', '#333333'), lw=_get_linewidth(1))
        else:
            vis_signal = raw_viz
            self.ax_raw.plot(t[mask], raw_viz[mask], color=colors.get('raw', '#333333'), lw=_get_linewidth(1))
            self.ax_raw.plot(t[mask], baseline_display[mask], color=colors.get('baseline', '#FFC20A'), ls='--', lw=_get_linewidth(1.6))

        self.ax_cs.plot(t[mask], det['cs_trace'][mask], color=colors.get('cs_trace', '#009E73'))
        if det.get('local_baseline', False) and 'cs_threshold_trace' in det:
            self.ax_cs.plot(t[mask], det['cs_threshold_trace'][mask], color=colors.get('cs_thresh', '#56B4E9'), ls='--')
        else:
            self.ax_cs.axhline(params.get('CS_THRESHOLD_SIGMA', 6.0) * det['sigma_cs'], color=colors.get('cs_thresh', '#56B4E9'), ls='--')
        self.ax_ss.plot(t[mask], det['ss_trace'][mask], color=colors.get('ss_trace', '#D55E00'))
        if det.get('local_baseline', False) and 'ss_threshold_trace' in det:
            self.ax_ss.plot(t[mask], det['ss_threshold_trace'][mask], color=colors.get('ss_thresh', '#CC79A7'), ls='--')
        else:
            self.ax_ss.axhline(params.get('SS_THRESHOLD_SIGMA', 2.5) * det['sigma_ss'], color=colors.get('ss_thresh', '#CC79A7'), ls='--')

        # overlay spikes
        cs_indices = _validated_peak_indices(det.get('cs_peaks', []), len(t), 'CS')
        ss_indices = _validated_peak_indices(det.get('ss_peaks', []), len(t), 'SS')
        cs_times = t[cs_indices]
        ss_times = t[ss_indices]
        self.ax_raw.plot(cs_times, [np.max(vis_signal)] * len(cs_times), 'x', color=colors.get('cs_trace', '#009E73'))
        self.ax_raw.plot(ss_times, [np.min(vis_signal)] * len(ss_times), '|', color=colors.get('ss_trace', '#D55E00'))

        self.ax_raw.set_xlim(center_time - win_ms/2.0, center_time + win_ms/2.0)
        if np.any(mask):
            v_lim = vis_signal[mask]
            self.ax_raw.set_ylim(np.min(v_lim) - 0.1*np.ptp(v_lim), np.max(v_lim) + 0.1*np.ptp(v_lim))

        # Apply Y-Range uniformly to raw/CS/SS axes (same semantics as main & detection viewers)
        y_range = float(self.spin_zoom.value()) if hasattr(self, 'spin_zoom') else 0.0
        if np.any(mask):
            vmin = np.min(vis_signal[mask]); vmax = np.max(vis_signal[mask])
            span = vmax - vmin
            local_std = np.std(vis_signal[mask]) if len(vis_signal[mask])>0 else 1.0
            if y_range <= 0.0:
                pad = max(span * 0.05, local_std * 0.5, 1e-9)
                ylim = (vmin - pad, vmax + pad)
            else:
                center = 0.5 * (vmax + vmin)
                half_range = float(y_range) / 2.0
                ylim = (center - half_range, center + half_range)
        else:
            ylim = (-1.0, 1.0)
        for a in [self.ax_raw, self.ax_cs, self.ax_ss]:
            a.set_ylim(ylim)

        self.canvas.draw()

    def save_figure(self):
        try:
            filename = save_figure_with_dialog(
                lambda title, default, flt: QFileDialog.getSaveFileName(self, title, default, flt),
                self.canvas.figure,
                default_name='figure.svg',
            )
            if filename:
                QMessageBox.information(self, 'Saved', f'Figure saved as {filename}')
        except Exception as e:
            QMessageBox.critical(self, 'Error', f'Failed to save figure: {e}')


class DetectionViewerDialog(QtWidgets.QDialog):
    def __init__(self, data, parent=None):
        super().__init__(parent)
        self.setWindowTitle('Detection Viewer')
        self.resize(*_scaled_size(1000, 700))
        self.data = data
        self.fig = _make_figure(8, 6)
        self.canvas = FigureCanvas(self.fig)
        self._viewer_mode = None
        self._build_axes(two_step_mode=False)

        # Controls: time slider, window, zoom
        # Session and cell selectors (allow switching between loaded sessions/cells)
        self.combo_session = QtWidgets.QComboBox()
        parent = self.parent()
        session_names = []
        try:
            if parent is not None and hasattr(parent, 'session_names') and parent.session_names:
                session_names = [
                    name
                    for name in parent.session_names
                    if _session_has_complete_detection_results(
                        parent.loaded_sessions.get(name)
                    )
                ]
            elif parent is not None and hasattr(parent, 'loaded_sessions'):
                session_names = [
                    name
                    for name, session_data in parent.loaded_sessions.items()
                    if _session_has_complete_detection_results(session_data)
                ]
        except Exception:
            session_names = []
        self.combo_session.addItems(session_names)
        # try to set current session name matching provided data
        try:
            cur_name = None
            if parent is not None and parent.selected_session:
                cur_name = parent.selected_session
            elif isinstance(self.data, dict) and 'session_name' in self.data:
                cur_name = self.data.get('session_name')
            if cur_name is not None and cur_name in session_names:
                self.combo_session.setCurrentText(cur_name)
        except Exception:
            pass
        self.combo_session.currentTextChanged.connect(self._on_session_changed)

        self.combo_cell = QtWidgets.QComboBox()
        # populate cells based on initial data
        try:
            n_cells = int(self.data['raw_data'].shape[1]) if (self.data is not None and 'raw_data' in self.data) else 0
            cell_names = self.data.get('cell_names', [f'Cell {i}' for i in range(n_cells)]) if isinstance(self.data, dict) else []
            self.combo_cell.addItems(cell_names)
        except Exception:
            pass
        self.combo_cell.currentIndexChanged.connect(self._on_cell_changed)

        self.slider_time = QtWidgets.QSlider()
        self.slider_time.setOrientation(ORIENT_HORIZONTAL)
        self.slider_time.setMinimum(0)
        self.slider_time.setMaximum(1000)
        self.slider_time.setValue(200)
        self.slider_time.valueChanged.connect(self.plot_detection)

        self.spin_window = QtWidgets.QDoubleSpinBox(); self.spin_window.setRange(10.0, 10000.0); self.spin_window.setValue(500.0)
        self.spin_window.valueChanged.connect(self.plot_detection)
        self.spin_zoom = QtWidgets.QDoubleSpinBox(); self.spin_zoom.setRange(0.0, 1e6); self.spin_zoom.setValue(0.0)
        self.spin_zoom.valueChanged.connect(self.plot_detection)

        # Two-row control panel to avoid overly wide layout
        ctrl_top = QtWidgets.QHBoxLayout()
        ctrl_top.addWidget(QtWidgets.QLabel('Session:'))
        ctrl_top.addWidget(self.combo_session)
        ctrl_top.addWidget(QtWidgets.QLabel('Cell:'))
        ctrl_top.addWidget(self.combo_cell)
        ctrl_top.addWidget(QtWidgets.QLabel('Time'))
        ctrl_top.addWidget(self.slider_time)

        ctrl_bottom = QtWidgets.QHBoxLayout()
        # keep start time label on the bottom row to show current window start
        self.lbl_start_time = QtWidgets.QLabel('Start: 0 ms')
        ctrl_bottom.addWidget(self.lbl_start_time)
        ctrl_bottom.addWidget(QtWidgets.QLabel('Window (ms):'))
        ctrl_bottom.addWidget(self.spin_window)
        ctrl_bottom.addSpacing(8)
        ctrl_bottom.addWidget(QtWidgets.QLabel('Scale (Y-Range):'))
        ctrl_bottom.addWidget(self.spin_zoom)
        btn_extract_tpl = QtWidgets.QPushButton('Export as templates')
        btn_extract_tpl.clicked.connect(self.export_detected_templates)
        ctrl_bottom.addWidget(btn_extract_tpl)
        btn_export = QtWidgets.QPushButton('Save Figure')
        btn_export.clicked.connect(self.save_figure)
        ctrl_bottom.addStretch(1)
        ctrl_bottom.addWidget(btn_export)

        layout = QtWidgets.QVBoxLayout()
        layout.addLayout(ctrl_top)
        layout.addLayout(ctrl_bottom)
        layout.addWidget(self.canvas)
        # Make info (ctrl_bottom) taller by increasing its stretch relative to canvas.
        # Stretch indices: 0=ctrl_top,1=ctrl_bottom,2=canvas
        layout.setStretch(0, 0)
        # restore detection viewer info panel stretch to previous value
        layout.setStretch(1, 3)
        layout.setStretch(2, 4)
        self.setLayout(layout)

        # default to first cell
        self.cell_idx = 0
        self.plot_detection()

    def _build_axes(self, two_step_mode=False):
        self.fig.clf()
        if two_step_mode:
            self.resize(*_scaled_size(1000, 840))
            # Keep top/bottom raw panels at comparable visual height to avoid perceived Y exaggeration.
            gs = self.fig.add_gridspec(6, 1, height_ratios=[1.05, 1.0, 1.0, 1.0, 1.0, 1.05], hspace=0.06)
            self.ax_raw_corr = self.fig.add_subplot(gs[0, 0])
            self.ax_cs_score = self.fig.add_subplot(gs[1, 0], sharex=self.ax_raw_corr)
            self.ax_ss_score = self.fig.add_subplot(gs[2, 0], sharex=self.ax_raw_corr)
            self.ax_cs_simple = self.fig.add_subplot(gs[3, 0], sharex=self.ax_raw_corr)
            self.ax_ss_simple = self.fig.add_subplot(gs[4, 0], sharex=self.ax_raw_corr)
            self.ax_raw_spikes = self.fig.add_subplot(gs[5, 0], sharex=self.ax_raw_corr, sharey=self.ax_raw_corr)
            self._viewer_mode = 'two_step'
        else:
            self.resize(*_scaled_size(1000, 700))
            # Keep top/bottom raw panels at equal visual height to match perceived Y scaling.
            gs = self.fig.add_gridspec(4, 1, height_ratios=[1, 1, 1, 1], hspace=0.05)
            self.ax_raw_top = self.fig.add_subplot(gs[0, 0])
            self.ax_cs = self.fig.add_subplot(gs[1, 0], sharex=self.ax_raw_top)
            self.ax_ss = self.fig.add_subplot(gs[2, 0], sharex=self.ax_raw_top)
            self.ax_raw_bot = self.fig.add_subplot(gs[3, 0], sharex=self.ax_raw_top, sharey=self.ax_raw_top)
            self._viewer_mode = 'standard'

    def _on_session_changed(self, text):
        # Switch to a different session from the parent loaded sessions
        parent = self.parent()
        if parent is None:
            return
        try:
            data = parent.loaded_sessions.get(text, None)
            if not _session_has_complete_detection_results(data):
                return
            self.data = data
            # repopulate cell list
            try:
                n_cells = int(self.data['raw_data'].shape[1])
                cell_names = self.data.get('cell_names', [f'Cell {i}' for i in range(n_cells)])
                self.combo_cell.clear()
                self.combo_cell.addItems(cell_names)
                self.cell_idx = 0
            except Exception:
                pass
            self.plot_detection()
        except Exception:
            return

    def _on_cell_changed(self, idx):
        try:
            self.cell_idx = int(idx)
        except Exception:
            self.cell_idx = 0
        self.plot_detection()

    def _draw_classic_scale_bar(self, axis, visible_ms, ylim, sigma, anchor_top_y_data=None, shift_frac=0.10,
                                baseline_value=None):
        def _nice_round_time(ms_val):
            if ms_val <= 0:
                return 1.0
            exp = int(np.floor(np.log10(ms_val)))
            candidates = [1, 2, 2.5, 5, 10]
            best = None
            best_diff = None
            for m in candidates:
                cand = float(m) * (10 ** exp)
                diff = abs(cand - ms_val)
                if best is None or diff < best_diff:
                    best = cand
                    best_diff = diff
            next_cand = 10 ** (exp + 1)
            if abs(next_cand - ms_val) < best_diff:
                best = float(next_cand)
            return float(best)

        try:
            visible_ms = float(visible_ms)
        except Exception:
            visible_ms = 1.0
        target_ms = max(1.0, visible_ms / 20.0)
        nice_ms = _nice_round_time(target_ms)
        horiz_frac = float(nice_ms) / max(1e-9, visible_ms)
        horiz_frac = float(max(0.02, min(0.45, horiz_frac)))

        rx = 1.0 - 0.005
        lx = rx - horiz_frac

        span = (ylim[1] - ylim[0]) if isinstance(ylim, tuple) else max(1e-9, float(ylim))
        vertical_multiplier = 5.0
        vertical_frac = float(max(0.02, min(0.9, horiz_frac * vertical_multiplier)))
        amp_label_override = None

        def _nice_percent_label(value):
            if not np.isfinite(value) or value <= 0:
                return None
            candidates = np.asarray([1.0, 2.5, 5.0, 10.0, 15.0, 20.0, 25.0, 30.0, 40.0, 50.0, 75.0, 100.0],
                                    dtype=float)
            return float(candidates[int(np.argmin(np.abs(np.log(candidates) - np.log(value))))])

        parent = self.parent()
        params = getattr(self, '_active_run_params', None)
        if not isinstance(params, dict):
            params = parent.params if parent is not None else {}
        if str(params.get('RAW_SCALE_BAR_UNIT', 'Sigma')) == 'dF/F (%)':
            f0 = float(baseline_value) if baseline_value is not None else np.nan
            if np.isfinite(f0) and abs(f0) > 1e-12 and span > 0:
                target_pct = 100.0 * (vertical_frac * span) / abs(f0)
                nice_pct = _nice_percent_label(target_pct)
                if nice_pct is not None:
                    candidate_frac = (nice_pct / 100.0) * abs(f0) / span
                    if 0.02 <= candidate_frac <= 0.9:
                        vertical_frac = float(candidate_frac)
                        pct_text = f"{nice_pct:.1f}".rstrip('0').rstrip('.')
                        unit_text = '-ΔF/F' if bool(params.get('NEGATIVE_GOING', True)) else 'ΔF/F'
                        amp_label_override = f"{pct_text}% {unit_text}"

        if anchor_top_y_data is None:
            anchor_top_y_data = ylim[0] + 0.08 * span
        ty_axes = (float(anchor_top_y_data) - ylim[0]) / max(1e-9, span)
        ty_axes = float(max(ty_axes - 0.01 - shift_frac, -0.5))
        ry_axes = ty_axes - vertical_frac
        if ry_axes < -0.5:
            ry_axes = -0.5
            ty_axes = ry_axes + vertical_frac

        axis.plot([rx, rx], [ry_axes, ty_axes], transform=axis.transAxes, color='k', lw=_get_linewidth(2), clip_on=False)
        axis.plot([lx, rx], [ry_axes, ry_axes], transform=axis.transAxes, color='k', lw=_get_linewidth(2), clip_on=False)

        win_label = f"{int(nice_ms)} ms"
        raw_bar_height = float(vertical_frac * span)

        def _amplitude_label():
            if amp_label_override is not None:
                return amp_label_override
            sigma_safe = sigma if (sigma is not None and np.isfinite(sigma) and sigma != 0) else 1.0
            actual_z = raw_bar_height / sigma_safe
            amp_z_label = float(round(actual_z * 2.0) / 2.0)
            if amp_z_label <= 0:
                amp_z_label = max(0.5, actual_z)
            return f"{amp_z_label:.1f} σ"

        axis.text((lx + rx) / 2.0, ry_axes - 0.02, win_label, transform=axis.transAxes,
                  va='top', ha='center', clip_on=False, fontsize=_scale_font(9))
        axis.text(rx + 0.01, (ry_axes + ty_axes) / 2.0, _amplitude_label(), transform=axis.transAxes,
                  va='center', ha='left', rotation='vertical', clip_on=False, fontsize=_scale_font(9))

    def plot_detection(self):
        t = np.asarray(self.data['time_ms'], dtype=float)
        raw = self.data['raw_data'][:, self.cell_idx]
        fs = float(self.data['fs'])
        res = self.data['results'][self.cell_idx]

        parent = self.parent()
        colors = parent.colors if parent is not None else {'raw':'#333333','baseline':'#FFC20A','cs_trace':'#009E73','ss_trace':'#D55E00','cs_thresh':'#56B4E9','ss_thresh':'#CC79A7'}
        run_context = self.data.get('detection_run_context', {})
        if not isinstance(run_context, dict):
            run_context = {}
        params = run_context.get('params')
        if not isinstance(params, dict):
            params = parent.params if parent is not None else {}
        self._active_run_params = params

        # compute window
        center_pct = self.slider_time.value() / 1000.0
        total_ms = t[-1] - t[0]
        center_time = t[0] + center_pct * total_ms
        win_ms = float(self.spin_window.value())
        window_start = center_time - win_ms/2.0
        window_end = center_time + win_ms/2.0
        mask = (t >= window_start) & (t <= window_end)
        try:
            self.lbl_start_time.setText(f'Start: {int(window_start)} ms')
        except Exception:
            pass
        two_step_mode = bool(res.get('two_step_enabled', False))
        desired_mode = 'two_step' if two_step_mode else 'standard'
        if self._viewer_mode != desired_mode:
            self._build_axes(two_step_mode)

        processed_matrix = np.asarray(self.data.get('processed_raw_data', np.array([])))
        baseline_matrix = np.asarray(self.data.get('baseline_traces', np.array([])))
        expected_shape = np.asarray(self.data['raw_data']).shape
        if processed_matrix.shape == expected_shape and baseline_matrix.shape == expected_shape:
            raw_proc = np.asarray(processed_matrix[:, self.cell_idx], dtype=float)
            baseline_gui = np.asarray(baseline_matrix[:, self.cell_idx], dtype=float)
        else:
            frames = int(run_context.get('avg_frames', 0))
            mode = str(run_context.get('frame_processing_mode', 'Rolling average'))
            raw_proc = apply_frame_processing(raw, frames=frames, mode=mode)
            baseline_params = run_context.get('baseline_params')
            baseline_gui = parent.compute_baseline(
                raw_proc,
                fs,
                baseline_params=baseline_params,
            ) if (parent is not None and hasattr(parent, 'compute_baseline')) else np.zeros_like(raw_proc)
        vis_raw = np.asarray(raw_proc, dtype=float)

        if not two_step_mode:
            for a in [self.ax_raw_top, self.ax_cs, self.ax_ss, self.ax_raw_bot]:
                a.clear()

            baseline_display = res.get('baseline', baseline_gui)
            vis_top = vis_raw
            self.ax_raw_top.plot(t[mask], vis_top[mask], color=colors.get('raw', '#333333'), lw=_get_linewidth(1))
            self.ax_raw_top.plot(t[mask], baseline_display[mask], color=colors.get('baseline', '#FFC20A'), ls='--', lw=_get_linewidth(1.6))
            self.ax_raw_bot.plot(t[mask], vis_raw[mask], color=colors.get('raw', '#333333'), lw=_get_linewidth(1))

            det_method = str(res.get('det_method', 'Threshold'))
            is_template_mode = ('Template' in det_method)
            cs_plot_trace = res.get('cs_similarity_trace', res.get('cs_trace', np.zeros_like(raw_proc))) if is_template_mode else res.get('cs_trace', np.zeros_like(raw_proc))
            ss_plot_trace = res.get('ss_similarity_trace', res.get('ss_trace', np.zeros_like(raw_proc))) if is_template_mode else res.get('ss_trace', np.zeros_like(raw_proc))
            cs_not_run = _result_channel_not_run_message(res, 'CS')
            ss_not_run = _result_channel_not_run_message(res, 'SS')
            if cs_not_run is None:
                self.ax_cs.plot(t[mask], cs_plot_trace[mask], color=colors.get('cs_trace', '#009E73'))
            else:
                self.ax_cs.text(0.5, 0.5, cs_not_run, ha='center', va='center', transform=self.ax_cs.transAxes)
            if ss_not_run is None:
                self.ax_ss.plot(t[mask], ss_plot_trace[mask], color=colors.get('ss_trace', '#D55E00'))
            else:
                self.ax_ss.text(0.5, 0.5, ss_not_run, ha='center', va='center', transform=self.ax_ss.transAxes)

            if is_template_mode:
                cs_thr_line = float(res.get('cs_threshold_used', np.nan))
                ss_thr_line = float(res.get('ss_threshold_used', np.nan))
                if cs_not_run is None and np.isfinite(cs_thr_line):
                    self.ax_cs.axhline(cs_thr_line, color=colors.get('cs_thresh', '#56B4E9'), ls='--')
                if ss_not_run is None and np.isfinite(ss_thr_line):
                    self.ax_ss.axhline(ss_thr_line, color=colors.get('ss_thresh', '#CC79A7'), ls='--')
            else:
                if res.get('local_baseline', False) and 'cs_threshold_trace' in res:
                    self.ax_cs.plot(t[mask], np.asarray(res['cs_threshold_trace'])[mask], color=colors.get('cs_thresh', '#56B4E9'), ls='--')
                else:
                    self.ax_cs.axhline(float(res.get('cs_threshold_used', np.nan)), color=colors.get('cs_thresh', '#56B4E9'), ls='--')
                if res.get('local_baseline', False) and 'ss_threshold_trace' in res:
                    self.ax_ss.plot(t[mask], np.asarray(res['ss_threshold_trace'])[mask], color=colors.get('ss_thresh', '#CC79A7'), ls='--')
                else:
                    self.ax_ss.axhline(float(res.get('ss_threshold_used', np.nan)), color=colors.get('ss_thresh', '#CC79A7'), ls='--')

            cs_idx = np.asarray(res.get('cs_peaks', []), dtype=int)
            ss_idx = np.asarray(res.get('ss_peaks', []), dtype=int)
            valid_cs = cs_idx[(t[cs_idx] >= window_start) & (t[cs_idx] <= window_end)] if len(cs_idx)>0 else np.array([])
            valid_ss = ss_idx[(t[ss_idx] >= window_start) & (t[ss_idx] <= window_end)] if len(ss_idx)>0 else np.array([])

            for a in [self.ax_raw_top, self.ax_cs, self.ax_ss, self.ax_raw_bot]:
                a.set_xlim(window_start, window_end)

            y_range = float(self.spin_zoom.value()) if hasattr(self, 'spin_zoom') else 0.0
            if np.any(mask):
                center = 0.5 * (np.max(vis_top[mask]) + np.min(vis_top[mask]))
                vmin = np.min(vis_top[mask]); vmax = np.max(vis_top[mask])
                span = vmax - vmin
                local_std = np.std(vis_top[mask]) if len(vis_top[mask])>0 else 1.0
                if y_range <= 0.0:
                    pad = max(span * 0.05, local_std * 0.5, 1e-9)
                    ylim = (vmin - pad, vmax + pad)
                else:
                    half_range = float(y_range) / 2.0
                    ylim = (center - half_range, center + half_range)
            else:
                ylim = (-1.0, 1.0)
            # Keep the two raw panels strictly on the same Y scale and lock autoscale.
            for a in [self.ax_raw_top, self.ax_raw_bot]:
                a.set_ylim(ylim)
                try:
                    a.set_autoscaley_on(False)
                except Exception:
                    pass

            raw_span_original = max(1e-9, span if 'span' in locals() else 1.0)
            factor = float(y_range) / raw_span_original if y_range > 0.0 else 1.0
            cs_masked = cs_plot_trace[mask] if np.any(mask) else np.array([])
            ss_masked = ss_plot_trace[mask] if np.any(mask) else np.array([])
            cs_std = np.std(cs_masked) if cs_masked.size > 0 else 1.0
            ss_std = np.std(ss_masked) if ss_masked.size > 0 else 1.0
            if is_template_mode:
                cs_thresh = abs(float(res.get('cs_threshold_used', np.nan))) if np.isfinite(res.get('cs_threshold_used', np.nan)) else cs_std
                ss_thresh = abs(float(res.get('ss_threshold_used', np.nan))) if np.isfinite(res.get('ss_threshold_used', np.nan)) else ss_std
                cs_half = max(cs_thresh * 1.25, cs_std * 4.0)
                ss_half = max(ss_thresh * 1.25, ss_std * 5.0)
            else:
                cs_thresh = abs(float(res.get('cs_threshold_used', np.nan))) if np.isfinite(res.get('cs_threshold_used', np.nan)) else cs_std
                ss_thresh = abs(float(res.get('ss_threshold_used', np.nan))) if np.isfinite(res.get('ss_threshold_used', np.nan)) else ss_std
                cs_half = max(cs_thresh * 1.5, cs_std * 3.0) * factor
                ss_half = max(ss_thresh * 1.5, ss_std * 3.0) * factor
            if cs_masked.size > 0:
                cs_half = max(cs_half, np.max(np.abs(cs_masked)) * 1.2)
            if ss_masked.size > 0:
                ss_half = max(ss_half, np.max(np.abs(ss_masked)) * (1.35 if is_template_mode else 1.2))
            self.ax_cs.set_ylim(-max(cs_half, 1e-6), max(cs_half, 1e-6))
            self.ax_ss.set_ylim(-max(ss_half, 1e-6), max(ss_half, 1e-6))

            # Lower CS/SS marker tracks by an extra 5% to avoid overlap with trace.
            shift_frac = 0.15
            span_raw = (ylim[1] - ylim[0])
            ss_mark_center_desired = ylim[0] + 0.10 * span_raw - shift_frac * span_raw
            ss_mark_center = max(ylim[0] + 0.01 * span_raw, ss_mark_center_desired)
            ss_half_h = 0.04 * span_raw
            for p in valid_ss:
                if 0 <= p < len(t):
                    self.ax_raw_bot.plot([t[p], t[p]], [ss_mark_center - ss_half_h, ss_mark_center + ss_half_h], color=colors.get('ss_trace', '#D55E00'), lw=_get_linewidth(1.8))

            half_win = int((100.0/2.0) * fs / 1000.0)
            for p in valid_cs:
                if p < 0 or p >= len(res.get('cs_trace', [])):
                    continue
                s = max(0, int(p - half_win)); e = min(len(res.get('cs_trace', [])), int(p + half_win) + 1)
                wave = np.asarray(res.get('cs_trace', np.array([])))[s:e]
                if len(wave) <= 5:
                    continue
                x_new, interp = get_interpolated_wave(wave, fs)
                center_offset = (p - s)
                time_axis_ms = (x_new - center_offset) * 1000.0 / fs
                _, fwhm = get_wave_stats(interp, time_axis_ms)
                if np.isnan(fwhm) or fwhm <= 0:
                    continue
                x0 = t[p] - fwhm / 2.0
                x1 = t[p] + fwhm / 2.0
                y = max(ss_mark_center - ss_half_h, ylim[0] + 0.005 * span_raw)
                self.ax_raw_bot.plot([x0, x1], [y, y], color=colors.get('cs_trace', '#009E73'), lw=_get_linewidth(3))

            for a in [self.ax_raw_top, self.ax_cs, self.ax_ss, self.ax_raw_bot]:
                a.set_xticks([]); a.set_yticks([])
                for sp in a.spines.values():
                    sp.set_visible(False)

            try:
                vis_ms = float(window_end - window_start)
            except Exception:
                vis_ms = float(total_ms) if 'total_ms' in locals() else 1.0
            self._draw_classic_scale_bar(
                self.ax_raw_bot,
                vis_ms,
                ylim,
                res.get('raw_sigma', 1.0),
                anchor_top_y_data=(ss_mark_center - ss_half_h),
                shift_frac=shift_frac,
                baseline_value=float(np.nanmedian(np.asarray(baseline_display)[mask])) if np.any(mask) else None,
            )

            self.canvas.draw()
            return

        # two-step mode (6 traces)
        axes = [self.ax_raw_corr, self.ax_cs_score, self.ax_ss_score, self.ax_cs_simple, self.ax_ss_simple, self.ax_raw_spikes]
        for a in axes:
            a.clear()

        # Keep same style as classic 4-plot mode:
        # top raw + baseline, middle traces, bottom raw + final spikes
        baseline_display = res.get('baseline', baseline_gui)
        vis_top = vis_raw
        self.ax_raw_corr.plot(t[mask], vis_top[mask], color=colors.get('raw', '#333333'), lw=_get_linewidth(1))
        self.ax_raw_corr.plot(t[mask], baseline_display[mask], color=colors.get('baseline', '#FFC20A'), ls='--', lw=_get_linewidth(1.6))

        cs_score = np.asarray(res.get('cs_similarity_trace', np.zeros_like(raw_proc)), dtype=float)
        ss_score = np.asarray(res.get('ss_similarity_trace', np.zeros_like(raw_proc)), dtype=float)
        cs_not_run = _result_channel_not_run_message(res, 'CS')
        ss_not_run = _result_channel_not_run_message(res, 'SS')
        if cs_not_run is None:
            self.ax_cs_score.plot(t[mask], cs_score[mask], color=colors.get('cs_trace', '#009E73'))
        else:
            self.ax_cs_score.text(0.5, 0.5, cs_not_run, ha='center', va='center', transform=self.ax_cs_score.transAxes)
        if ss_not_run is None:
            self.ax_ss_score.plot(t[mask], ss_score[mask], color=colors.get('ss_trace', '#D55E00'))
        else:
            self.ax_ss_score.text(0.5, 0.5, ss_not_run, ha='center', va='center', transform=self.ax_ss_score.transAxes)
        cs_thr_line = float(res.get('cs_threshold_used', np.nan))
        ss_thr_line = float(res.get('ss_threshold_used', np.nan))
        if cs_not_run is None and np.isfinite(cs_thr_line):
            self.ax_cs_score.axhline(cs_thr_line, color=colors.get('cs_thresh', '#56B4E9'), ls='--')
        if ss_not_run is None and np.isfinite(ss_thr_line):
            self.ax_ss_score.axhline(ss_thr_line, color=colors.get('ss_thresh', '#CC79A7'), ls='--')

        cs_simple = np.asarray(res.get('cs_simple_trace', np.zeros_like(raw_proc)), dtype=float)
        ss_simple = np.asarray(res.get('ss_simple_trace', np.zeros_like(raw_proc)), dtype=float)
        if cs_not_run is None:
            self.ax_cs_simple.plot(t[mask], cs_simple[mask], color=colors.get('cs_trace', '#009E73'))
        else:
            self.ax_cs_simple.text(0.5, 0.5, cs_not_run, ha='center', va='center', transform=self.ax_cs_simple.transAxes)
        if ss_not_run is None:
            self.ax_ss_simple.plot(t[mask], ss_simple[mask], color=colors.get('ss_trace', '#D55E00'))
        else:
            self.ax_ss_simple.text(0.5, 0.5, ss_not_run, ha='center', va='center', transform=self.ax_ss_simple.transAxes)
        cs_simple_thr = float(res.get('cs_simple_threshold_used', np.nan))
        ss_simple_thr = float(res.get('ss_simple_threshold_used', np.nan))
        if cs_not_run is None and res.get('simple_local_baseline', False) and 'cs_simple_threshold_trace' in res:
            self.ax_cs_simple.plot(t[mask], np.asarray(res['cs_simple_threshold_trace'])[mask], color=colors.get('cs_thresh', '#56B4E9'), ls='--')
        elif cs_not_run is None and np.isfinite(cs_simple_thr):
            self.ax_cs_simple.axhline(cs_simple_thr, color=colors.get('cs_thresh', '#56B4E9'), ls='--')
        if ss_not_run is None and res.get('simple_local_baseline', False) and 'ss_simple_threshold_trace' in res:
            self.ax_ss_simple.plot(t[mask], np.asarray(res['ss_simple_threshold_trace'])[mask], color=colors.get('ss_thresh', '#CC79A7'), ls='--')
        elif ss_not_run is None and np.isfinite(ss_simple_thr):
            self.ax_ss_simple.axhline(ss_simple_thr, color=colors.get('ss_thresh', '#CC79A7'), ls='--')

        self.ax_raw_spikes.plot(t[mask], vis_raw[mask], color=colors.get('raw', '#333333'), lw=_get_linewidth(1))
        cs_idx = np.asarray(res.get('cs_peaks', []), dtype=int)
        ss_idx = np.asarray(res.get('ss_peaks', []), dtype=int)
        valid_cs = cs_idx[(t[cs_idx] >= window_start) & (t[cs_idx] <= window_end)] if cs_idx.size > 0 else np.array([])
        valid_ss = ss_idx[(t[ss_idx] >= window_start) & (t[ss_idx] <= window_end)] if ss_idx.size > 0 else np.array([])

        for a in axes:
            a.set_xlim(window_start, window_end)

        # --- scaling: match classic 4-plot behavior ---
        y_range = float(self.spin_zoom.value()) if hasattr(self, 'spin_zoom') else 0.0
        if np.any(mask):
            vmin = np.min(vis_top[mask]); vmax = np.max(vis_top[mask])
            span = vmax - vmin
            local_std = np.std(vis_top[mask]) if len(vis_top[mask]) > 0 else 1.0
            if y_range <= 0.0:
                pad = max(span * 0.05, local_std * 0.5, 1e-9)
                ylim_raw = (vmin - pad, vmax + pad)
            else:
                center = 0.5 * (vmax + vmin)
                half_range = float(y_range) / 2.0
                ylim_raw = (center - half_range, center + half_range)
        else:
            ylim_raw = (-1.0, 1.0)
            span = 2.0

        # Keep the two raw panels strictly on the same Y scale and lock autoscale.
        self.ax_raw_corr.set_ylim(ylim_raw)
        self.ax_raw_spikes.set_ylim(ylim_raw)
        try:
            self.ax_raw_corr.set_autoscaley_on(False)
            self.ax_raw_spikes.set_autoscaley_on(False)
        except Exception:
            pass

        # short CS/SS markers in bottom raw panel (same style as standard mode)
        span_raw = (ylim_raw[1] - ylim_raw[0])
        # Lower CS/SS marker tracks by an extra 5% to avoid overlap with trace.
        shift_frac = 0.15
        ss_mark_center_desired = ylim_raw[0] + 0.10 * span_raw - shift_frac * span_raw
        ss_mark_center = max(ylim_raw[0] + 0.01 * span_raw, ss_mark_center_desired)
        ss_half_h = 0.04 * span_raw
        for p in valid_ss:
            if 0 <= p < len(t):
                self.ax_raw_spikes.plot([t[p], t[p]], [ss_mark_center - ss_half_h, ss_mark_center + ss_half_h], color=colors.get('ss_trace', '#D55E00'), lw=_get_linewidth(1.8))

        half_win = int((100.0/2.0) * fs / 1000.0)
        cs_trace_for_fwhm = np.asarray(res.get('cs_trace', np.array([])), dtype=float)
        for p in valid_cs:
            if p < 0 or p >= len(cs_trace_for_fwhm):
                continue
            s = max(0, int(p - half_win)); e = min(len(cs_trace_for_fwhm), int(p + half_win) + 1)
            wave = cs_trace_for_fwhm[s:e]
            if len(wave) <= 5:
                continue
            x_new, interp = get_interpolated_wave(wave, fs)
            center_offset = (p - s)
            time_axis_ms = (x_new - center_offset) * 1000.0 / fs
            _, fwhm = get_wave_stats(interp, time_axis_ms)
            if np.isnan(fwhm) or fwhm <= 0:
                continue
            x0 = t[p] - fwhm / 2.0
            x1 = t[p] + fwhm / 2.0
            y = max(ss_mark_center - ss_half_h, ylim_raw[0] + 0.005 * span_raw)
            self.ax_raw_spikes.plot([x0, x1], [y, y], color=colors.get('cs_trace', '#009E73'), lw=_get_linewidth(3))

        raw_span_original = max(1e-9, span)
        factor = float(y_range) / raw_span_original if y_range > 0.0 else 1.0

        # template score traces use template-style scaling
        cs_masked = cs_score[mask] if np.any(mask) else np.array([])
        ss_masked = ss_score[mask] if np.any(mask) else np.array([])
        cs_std = np.std(cs_masked) if cs_masked.size > 0 else 1.0
        ss_std = np.std(ss_masked) if ss_masked.size > 0 else 1.0
        cs_thresh = abs(float(cs_thr_line)) if np.isfinite(cs_thr_line) else cs_std
        ss_thresh = abs(float(ss_thr_line)) if np.isfinite(ss_thr_line) else ss_std
        cs_half = max(cs_thresh * 1.25, cs_std * 4.0)
        ss_half = max(ss_thresh * 1.25, ss_std * 5.0)
        if cs_masked.size > 0:
            cs_half = max(cs_half, np.max(np.abs(cs_masked)) * 1.2)
        if ss_masked.size > 0:
            ss_half = max(ss_half, np.max(np.abs(ss_masked)) * 1.35)
        self.ax_cs_score.set_ylim(-max(cs_half, 1e-6), max(cs_half, 1e-6))
        self.ax_ss_score.set_ylim(-max(ss_half, 1e-6), max(ss_half, 1e-6))

        # simple threshold traces use threshold-style scaling
        cs_simple_masked = cs_simple[mask] if np.any(mask) else np.array([])
        ss_simple_masked = ss_simple[mask] if np.any(mask) else np.array([])
        cs_simple_std = np.std(cs_simple_masked) if cs_simple_masked.size > 0 else 1.0
        ss_simple_std = np.std(ss_simple_masked) if ss_simple_masked.size > 0 else 1.0
        cs_simple_thr_abs = abs(float(cs_simple_thr)) if np.isfinite(cs_simple_thr) else cs_simple_std
        ss_simple_thr_abs = abs(float(ss_simple_thr)) if np.isfinite(ss_simple_thr) else ss_simple_std
        cs_simple_half = max(cs_simple_thr_abs * 1.5, cs_simple_std * 3.0) * factor
        ss_simple_half = max(ss_simple_thr_abs * 1.5, ss_simple_std * 3.0) * factor
        if cs_simple_masked.size > 0:
            cs_simple_half = max(cs_simple_half, np.max(np.abs(cs_simple_masked)) * 1.2)
        if ss_simple_masked.size > 0:
            ss_simple_half = max(ss_simple_half, np.max(np.abs(ss_simple_masked)) * 1.2)
        self.ax_cs_simple.set_ylim(-max(cs_simple_half, 1e-6), max(cs_simple_half, 1e-6))
        self.ax_ss_simple.set_ylim(-max(ss_simple_half, 1e-6), max(ss_simple_half, 1e-6))

        # same clean frame/axis style as classic mode
        for a in axes:
            a.set_xticks([])
            a.set_yticks([])
            for sp in a.spines.values():
                sp.set_visible(False)

        # left indicators only
        labels = ['Raw', 'CS score', 'SS score', 'CS filt', 'SS filt', 'Raw+spk']
        for ax, txt in zip(axes, labels):
            ax.text(-0.03, 0.5, txt, transform=ax.transAxes, ha='right', va='center', fontsize=_scale_font(8), clip_on=False)

        try:
            vis_ms = float(window_end - window_start)
        except Exception:
            vis_ms = float(total_ms) if 'total_ms' in locals() else 1.0
        self._draw_classic_scale_bar(
            self.ax_raw_spikes,
            vis_ms,
            ylim_raw,
            res.get('raw_sigma', 1.0),
            anchor_top_y_data=(ss_mark_center - ss_half_h),
            shift_frac=shift_frac,
            baseline_value=float(np.nanmedian(np.asarray(baseline_display)[mask])) if np.any(mask) else None,
        )

        self.canvas.draw()

    def _extract_waveforms(self, trace, peaks, half_win):
        waves = []
        if trace is None or peaks is None:
            return np.array([])
        arr = np.asarray(trace, dtype=float).ravel()
        pks = np.asarray(peaks, dtype=int).ravel()
        for p in pks:
            s = int(p - half_win)
            e = int(p + half_win)
            if s < 0 or e > arr.size:
                continue
            w = arr[s:e]
            if w.size == 2 * half_win:
                waves.append(w)
        if len(waves) == 0:
            return np.array([])
        return np.asarray(waves, dtype=float)

    def _preprocess_for_template_export(self, raw, fs, cell_idx=None):
        parent = self.parent()
        if (
            parent is not None
            and cell_idx is not None
            and hasattr(parent, '_get_waveform_source_trace_for_stats')
        ):
            run_trace = parent._get_waveform_source_trace_for_stats(
                self.data,
                int(cell_idx),
            )
            if run_trace is not None:
                return np.asarray(run_trace, dtype=float)

        run_context = self.data.get('detection_run_context', {})
        if not isinstance(run_context, dict):
            run_context = {}
        run_params = run_context.get('params')
        if not isinstance(run_params, dict):
            run_params = parent.params if parent is not None else {}
        sig = np.asarray(raw, dtype=float)
        frames = int(run_context.get('avg_frames', 0))
        mode = str(run_context.get('frame_processing_mode', 'Rolling average'))
        sig = apply_frame_processing(sig, frames=frames, mode=mode)
        try:
            baseline = parent.compute_baseline(
                sig,
                fs,
                baseline_params=run_context.get('baseline_params'),
            ) if (parent is not None and hasattr(parent, 'compute_baseline')) else np.zeros_like(sig)
        except Exception:
            baseline = np.zeros_like(sig)
        sig = sig - baseline
        try:
            if bool(run_params.get('NEGATIVE_GOING', True)):
                sig = -sig
        except Exception:
            pass
        return np.asarray(sig, dtype=float)

    def export_detected_templates(self):
        try:
            parent = self.parent()
            params = parent.params if parent is not None else {}

            dlg = QtWidgets.QDialog(self)
            dlg.setWindowTitle('Export as templates')
            form = QtWidgets.QFormLayout(dlg)
            combo_scope = QtWidgets.QComboBox(dlg)
            combo_scope.addItems(['Current Cell', 'All Cells'])
            combo_scope.setCurrentText('All Cells')
            chk_cs = QtWidgets.QCheckBox('Export CS templates', dlg)
            chk_ss = QtWidgets.QCheckBox('Export SS templates', dlg)
            chk_cs.setChecked(True)
            chk_ss.setChecked(True)
            form.addRow('Extract from:', combo_scope)
            form.addRow(chk_cs)
            form.addRow(chk_ss)
            spin_cs_w = QtWidgets.QDoubleSpinBox(dlg)
            spin_cs_w.setRange(1.0, 200.0)
            spin_cs_w.setDecimals(1)
            spin_cs_w.setSuffix(' ms')
            spin_cs_w.setValue(float(params.get('TEMPLATE_CS_WINDOW_MS', 30.0)))
            spin_ss_w = QtWidgets.QDoubleSpinBox(dlg)
            spin_ss_w.setRange(1.0, 100.0)
            spin_ss_w.setDecimals(1)
            spin_ss_w.setSuffix(' ms')
            spin_ss_w.setValue(float(params.get('TEMPLATE_SS_WINDOW_MS', 8.0)))
            form.addRow('CS window:', spin_cs_w)
            form.addRow('SS window:', spin_ss_w)
            try:
                bb_buttons = QtWidgets.QDialogButtonBox.StandardButton.Ok | QtWidgets.QDialogButtonBox.StandardButton.Cancel
            except Exception:
                bb_buttons = QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel
            btn_box = QtWidgets.QDialogButtonBox(bb_buttons, parent=dlg)
            btn_box.accepted.connect(dlg.accept)
            btn_box.rejected.connect(dlg.reject)
            form.addRow(btn_box)
            try:
                accepted_code = QtWidgets.QDialog.DialogCode.Accepted
            except Exception:
                accepted_code = QtWidgets.QDialog.Accepted
            ok = (dlg.exec() == accepted_code)
            if not ok:
                return
            scope = str(combo_scope.currentText())
            do_cs = bool(chk_cs.isChecked())
            do_ss = bool(chk_ss.isChecked())
            if not do_cs and not do_ss:
                QMessageBox.warning(self, 'No selection', 'Please check CS and/or SS for export.')
                return

            fs = float(self.data.get('fs', 1000.0))
            cs_w_ms = float(spin_cs_w.value())
            ss_w_ms = float(spin_ss_w.value())
            try:
                params['TEMPLATE_CS_WINDOW_MS'] = cs_w_ms
                params['TEMPLATE_SS_WINDOW_MS'] = ss_w_ms
            except Exception:
                pass
            cs_half = max(2, int((cs_w_ms / 1000.0) * fs / 2.0))
            ss_half = max(2, int((ss_w_ms / 1000.0) * fs / 2.0))

            cell_indices = [self.cell_idx] if scope == 'Current Cell' else list(range(int(self.data['raw_data'].shape[1])))
            cs_all = []
            ss_all = []
            for ci in cell_indices:
                try:
                    res = self.data['results'][ci]
                except Exception:
                    continue
                if res is None:
                    continue
                raw_cell = self.data['raw_data'][:, ci]
                src = self._preprocess_for_template_export(raw_cell, fs, cell_idx=ci)
                cs_src = src
                ss_src = src
                cs_w = self._extract_waveforms(cs_src, res.get('cs_peaks', None), cs_half)
                ss_w = self._extract_waveforms(ss_src, res.get('ss_peaks', None), ss_half)
                if cs_w.size > 0:
                    cs_all.append(cs_w)
                if ss_w.size > 0:
                    ss_all.append(ss_w)

            cs_stack = np.vstack(cs_all) if len(cs_all) > 0 else np.array([])
            ss_stack = np.vstack(ss_all) if len(ss_all) > 0 else np.array([])
            if (do_cs and cs_stack.size == 0) and (do_ss and ss_stack.size == 0):
                QMessageBox.warning(self, 'No spikes', 'No detected spikes found for template extraction in selected scope.')
                return

            saved_files = []
            if do_cs:
                if cs_stack.size == 0:
                    QMessageBox.warning(self, 'No CS spikes', 'No detected CS spikes found for selected scope.')
                else:
                    cs_name, _ = QFileDialog.getSaveFileName(self, 'Save CS Templates', os.path.expanduser('~/detected_cs_templates.npz'), 'NPZ Files (*.npz)')
                    if cs_name:
                        if not cs_name.lower().endswith('.npz'):
                            cs_name += '.npz'
                        fs_out = float(TEMPLATE_TARGET_FS)
                        cs_stack_rs = np.vstack([_resample_template_to_fs(w, fs, fs_out) for w in cs_stack])
                        np.savez_compressed(
                            cs_name,
                            fs=fs_out,
                            fs_cs=fs_out,
                            scope=scope,
                            cs_waveforms=cs_stack_rs,
                            template_cs=np.mean(cs_stack_rs, axis=0),
                        )
                        saved_files.append(cs_name)

            if do_ss:
                if ss_stack.size == 0:
                    QMessageBox.warning(self, 'No SS spikes', 'No detected SS spikes found for selected scope.')
                else:
                    ss_name, _ = QFileDialog.getSaveFileName(self, 'Save SS Templates', os.path.expanduser('~/detected_ss_templates.npz'), 'NPZ Files (*.npz)')
                    if ss_name:
                        if not ss_name.lower().endswith('.npz'):
                            ss_name += '.npz'
                        fs_out = float(TEMPLATE_TARGET_FS)
                        ss_stack_rs = np.vstack([_resample_template_to_fs(w, fs, fs_out) for w in ss_stack])
                        np.savez_compressed(
                            ss_name,
                            fs=fs_out,
                            fs_ss=fs_out,
                            scope=scope,
                            ss_waveforms=ss_stack_rs,
                            template_ss=np.mean(ss_stack_rs, axis=0),
                        )
                        saved_files.append(ss_name)

            if len(saved_files) > 0:
                QMessageBox.information(self, 'Saved', 'Templates saved:\n' + '\n'.join(saved_files))
        except Exception as e:
            QMessageBox.critical(self, 'Export Error', f'Failed to export templates: {e}')

    def save_figure(self):
        try:
            filename = save_figure_with_dialog(
                lambda title, default, flt: QFileDialog.getSaveFileName(self, title, default, flt),
                self.canvas.figure,
                default_name='detection_figure.svg',
            )
            if filename:
                QMessageBox.information(self, 'Saved', f'Figure saved as {filename}')
        except Exception as e:
            QMessageBox.critical(self, 'Error', f'Failed to save figure: {e}')


class TemplateViewerDialog(QtWidgets.QDialog):
    def __init__(self, template_store, parent=None):
        super().__init__(parent)
        self.setWindowTitle('Template Waveforms')
        self.resize(*_scaled_size(900, 420))
        self.template_store = template_store if isinstance(template_store, dict) else {}
        self.fig = _make_figure(9, 4)
        self.canvas = FigureCanvas(self.fig)
        layout = QtWidgets.QVBoxLayout()
        layout.addWidget(self.canvas)
        self.setLayout(layout)
        self.plot_templates()

    def _plot_bank(self, ax, bank_key, fs_key, color, title):
        bank = self.template_store.get(bank_key, [])
        fs_bank = self.template_store.get(fs_key, [])
        if bank is None or len(bank) == 0:
            ax.text(0.5, 0.5, 'No templates', ha='center', va='center', transform=ax.transAxes)
            ax.set_title(title)
            return
        traces = []
        for i, tpl in enumerate(bank):
            try:
                t = np.asarray(tpl, dtype=float).ravel()
                if t.size > 3 and np.all(np.isfinite(t)):
                    traces.append(t)
            except Exception:
                continue
        if len(traces) == 0:
            ax.text(0.5, 0.5, 'No valid templates', ha='center', va='center', transform=ax.transAxes)
            ax.set_title(title)
            return
        min_len = int(np.min([tr.size for tr in traces]))
        stack = np.vstack([tr[:min_len] for tr in traces])
        mean_tpl = np.mean(stack, axis=0)
        try:
            fs0 = float(fs_bank[0]) if fs_bank is not None and len(fs_bank) > 0 and fs_bank[0] is not None else TEMPLATE_TARGET_FS
        except Exception:
            fs0 = TEMPLATE_TARGET_FS
        if not np.isfinite(fs0) or fs0 <= 0:
            fs0 = TEMPLATE_TARGET_FS
        t_ms = np.arange(min_len, dtype=float) * 1000.0 / fs0
        for tr in stack:
            ax.plot(t_ms, tr, color=color, alpha=0.2, lw=_get_linewidth(0.8))
        ax.plot(t_ms, mean_tpl, color=color, lw=_get_linewidth(2.0))
        ax.set_title(f'{title} (n={stack.shape[0]})')
        ax.set_xlabel('ms')
        try:
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
        except Exception:
            pass

    def _plot_parallel_bank(self, ax, bank_key, fs_key, color, title):
        bank = self.template_store.get(bank_key, [])
        fs_bank = self.template_store.get(fs_key, [])
        groups = _build_parallel_template_banks(bank, fs_bank, TEMPLATE_TARGET_FS, force_peak_positive=False, max_use_types=3)
        if groups is None or len(groups) == 0:
            self._plot_bank(ax, bank_key, fs_key, color, title)
            return
        for gi, (tpl_bank, tpl_fs_bank) in enumerate(groups):
            if tpl_bank is None or len(tpl_bank) == 0:
                continue
            rows = [np.asarray(x, dtype=float).ravel() for x in tpl_bank if np.asarray(x, dtype=float).ravel().size > 3]
            if len(rows) == 0:
                continue
            min_len = int(np.min([r.size for r in rows]))
            stack = np.vstack([r[:min_len] for r in rows])
            mean_tpl = np.mean(stack, axis=0)
            try:
                fs0 = float(tpl_fs_bank[0]) if tpl_fs_bank is not None and len(tpl_fs_bank) > 0 else TEMPLATE_TARGET_FS
            except Exception:
                fs0 = TEMPLATE_TARGET_FS
            if not np.isfinite(fs0) or fs0 <= 0:
                fs0 = TEMPLATE_TARGET_FS
            t_ms = np.arange(min_len, dtype=float) * 1000.0 / fs0
            ax.plot(t_ms, mean_tpl, lw=_get_linewidth(2.0), alpha=0.95, label=f'Type {gi+1} (n={stack.shape[0]})', color=color)
        ax.set_title(f'{title} (parallel types)')
        ax.set_xlabel('ms')
        try:
            ax.legend(frameon=False, fontsize=_scale_font(8), loc='best')
        except Exception:
            pass
        try:
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
        except Exception:
            pass

    def plot_templates(self):
        self.fig.clf()
        parent = self.parent()
        cols = parent.colors if parent is not None and hasattr(parent, 'colors') else {}
        cs_color = cols.get('cs_trace', '#009E73')
        ss_color = cols.get('ss_trace', '#D55E00')
        ax1 = self.fig.add_subplot(1, 2, 1)
        ax2 = self.fig.add_subplot(1, 2, 2)
        parallel_mode = bool(getattr(parent, 'params', {}).get('TEMPLATE_PARALLEL', False)) if parent is not None else False
        if parallel_mode:
            self._plot_parallel_bank(ax1, 'cs_templates', 'fs_cs', cs_color, 'CS Templates')
            self._plot_parallel_bank(ax2, 'ss_templates', 'fs_ss', ss_color, 'SS Templates')
        else:
            self._plot_bank(ax1, 'cs_templates', 'fs_cs', cs_color, 'CS Templates')
            self._plot_bank(ax2, 'ss_templates', 'fs_ss', ss_color, 'SS Templates')
        self.fig.tight_layout()
        self.canvas.draw()


class StatsViewerDialog(QtWidgets.QDialog):
    def __init__(self, data, parent=None):
        super().__init__(parent)
        self.setWindowTitle('Spike Statistics')
        # make stats dialog 20% wider (additional 20% -> total 1296px width)
        self.resize(*_scaled_size(1296, 600))
        self.data = data
        self.fig = _make_figure(10, 8)
        self.canvas = FigureCanvas(self.fig)
        # Top control row: session selector, cell selector, Save Figure
        top_h = QtWidgets.QHBoxLayout()
        parent_win = parent
        # session selector (All + session names)
        self.combo_session = QtWidgets.QComboBox()
        sess_names = []
        try:
            if parent_win is not None and hasattr(parent_win, 'session_names'):
                sess_names = [
                    name
                    for name in parent_win.session_names
                    if _session_has_complete_detection_results(
                        parent_win.loaded_sessions.get(name)
                    )
                ]
            else:
                sess_names = [
                    name
                    for name, session_data in parent_win.loaded_sessions.items()
                    if _session_has_complete_detection_results(session_data)
                ] if parent_win is not None else []
        except Exception:
            sess_names = []
        self.combo_session.addItem('All')
        for n in sess_names:
            self.combo_session.addItem(n)
        self.combo_session.currentIndexChanged.connect(self._on_session_change)

        # cell selector (will be populated by session change)
        self.combo_cell = QtWidgets.QComboBox()
        self.combo_cell.addItem('All')
        self.combo_cell.currentIndexChanged.connect(self.compute_stats)

        self.spin_cs_bg_alpha = QtWidgets.QDoubleSpinBox()
        self.spin_cs_bg_alpha.setRange(0.0, 1.0)
        self.spin_cs_bg_alpha.setDecimals(3)
        self.spin_cs_bg_alpha.setSingleStep(0.01)
        self.spin_cs_bg_alpha.setValue(float(parent.params.get('STATS_CS_BG_ALPHA', 0.3)) if parent is not None else 0.3)
        self.spin_cs_bg_alpha.valueChanged.connect(self.compute_stats)

        self.spin_ss_bg_alpha = QtWidgets.QDoubleSpinBox()
        self.spin_ss_bg_alpha.setRange(0.0, 1.0)
        self.spin_ss_bg_alpha.setDecimals(3)
        self.spin_ss_bg_alpha.setSingleStep(0.005)
        self.spin_ss_bg_alpha.setValue(float(parent.params.get('STATS_SS_BG_ALPHA', 0.003)) if parent is not None else 0.003)
        self.spin_ss_bg_alpha.valueChanged.connect(self.compute_stats)

        top_h.addWidget(QtWidgets.QLabel('Session:'))
        top_h.addWidget(self.combo_session)
        top_h.addWidget(QtWidgets.QLabel('Cell:'))
        top_h.addWidget(self.combo_cell)
        top_h.addWidget(QtWidgets.QLabel('CS bg alpha:'))
        top_h.addWidget(self.spin_cs_bg_alpha)
        top_h.addWidget(QtWidgets.QLabel('SS bg alpha:'))
        top_h.addWidget(self.spin_ss_bg_alpha)
        top_h.addStretch(1)
        btn_save = QtWidgets.QPushButton('Save Figure')
        btn_save.clicked.connect(self.save_figure)
        top_h.addWidget(btn_save)

        layout = QtWidgets.QVBoxLayout()
        layout.addLayout(top_h)
        layout.addWidget(self.canvas)
        self.setLayout(layout)

        # initialize cell list based on current session selection
        self._on_session_change(0)
        # initial plot
        self.compute_stats()

    def _on_session_change(self, idx):
        # Populate the cell combobox based on selected session.
        self.combo_cell.blockSignals(True)
        try:
            self.combo_cell.clear()
            self.combo_cell.addItem('All')
            parent_win = self.parent()
            sel = 'All'
            try:
                sel = self.combo_session.currentText()
            except Exception:
                sel = 'All'
            if sel == 'All':
                # Collect union of cell names across sessions
                names = []
                try:
                    if parent_win is not None and hasattr(parent_win, 'session_names'):
                        for s in parent_win.session_names:
                            sdata = parent_win.loaded_sessions.get(s, None)
                            if not _session_has_complete_detection_results(sdata):
                                continue
                            for n in sdata.get('cell_names', []):
                                if n not in names:
                                    names.append(n)
                except Exception:
                    names = []
                for n in names:
                    self.combo_cell.addItem(n)
            else:
                try:
                    sdata = parent_win.loaded_sessions.get(sel, None) if parent_win is not None else None
                    if _session_has_complete_detection_results(sdata):
                        for n in sdata.get('cell_names', []):
                            self.combo_cell.addItem(n)
                except Exception:
                    pass
        except Exception:
            pass
        finally:
            self.combo_cell.blockSignals(False)
        # Trigger recompute
        try:
            self.compute_stats()
        except Exception:
            pass

    def compute_stats(self):
        parent = self.parent()
        defaults = {'cs_trace': '#009E73', 'ss_trace': '#D55E00', 'raw': '#333333', 'baseline': '#FFC20A'}
        colors = dict(defaults)
        if parent is not None and isinstance(parent, object):
            try:
                colors.update(parent.colors)
            except Exception:
                pass
        # Build list of (res, session_data, cell_idx) according to user selection
        sel_session = None
        sel_cell = None
        try:
            sel_session = self.combo_session.currentText()
        except Exception:
            sel_session = 'All'
        try:
            sel_cell = self.combo_cell.currentText()
        except Exception:
            sel_cell = 'All'

        # gather items: list of tuples (res, session_data, cell_idx)
        items = []
        parent_win = self.parent()
        if sel_session == 'All':
            # iterate all sessions
            sessions_iter = []
            try:
                if parent_win is not None and hasattr(parent_win, 'session_names'):
                    sessions_iter = list(parent_win.session_names)
                else:
                    sessions_iter = list(parent_win.loaded_sessions.keys()) if parent_win is not None else []
            except Exception:
                sessions_iter = []
            for sname in sessions_iter:
                sdata = parent_win.loaded_sessions.get(sname, None) if parent_win is not None else None
                if not _session_has_complete_detection_results(sdata):
                    continue
                # If a specific cell name requested, try to find its index in this session
                if sel_cell != 'All':
                    try:
                        idx = sdata.get('cell_names', []).index(sel_cell)
                        res = sdata.get('results', [None])[idx]
                        items.append((res, sdata, idx))
                    except Exception:
                        # cell not found in this session
                        continue
                else:
                    # add all cells for this session
                    for idx, res in enumerate(sdata.get('results', [])):
                        items.append((res, sdata, idx))
        else:
            # single session selected
            sdata = parent_win.loaded_sessions.get(sel_session, None) if parent_win is not None else None
            if _session_has_complete_detection_results(sdata):
                if sel_cell != 'All':
                    try:
                        idx = sdata.get('cell_names', []).index(sel_cell)
                        res = sdata.get('results', [None])[idx]
                        items.append((res, sdata, idx))
                    except Exception:
                        pass
                else:
                    for idx, res in enumerate(sdata.get('results', [])):
                        items.append((res, sdata, idx))

        # Now compute stats across collected items
        all_stats = {'CS': {'waves': [], 'snr': [], 'fwhm': [], 'inst_rate': []}, 'SS': {'waves': [], 'snr': [], 'fwhm': [], 'inst_rate': []}}
        rates = {'CS': [], 'SS': []}
        channel_run_counts = {
            'CS': {'attempted': 0, 'not_attempted': 0},
            'SS': {'attempted': 0, 'not_attempted': 0},
        }
        for res, sdata, cell_idx in items:
            if res is None or sdata is None:
                continue
            try:
                fs = float(sdata.get('fs', 1000.0))
                duration_s = (np.array(sdata.get('time_ms', [])).flatten()[-1] - np.array(sdata.get('time_ms', [])).flatten()[0]) / 1000.0 if len(sdata.get('time_ms', []))>1 else np.nan
            except Exception:
                fs = float(self.data.get('fs', 1000.0))
                duration_s = np.nan

            trace_for_waveforms = None
            try:
                if parent_win is not None and hasattr(parent_win, '_get_waveform_source_trace_for_stats'):
                    trace_for_waveforms = parent_win._get_waveform_source_trace_for_stats(sdata, cell_idx)
            except Exception:
                trace_for_waveforms = None

            for spike_type in ['CS', 'SS']:
                if not _result_channel_attempted(res, spike_type):
                    channel_run_counts[spike_type]['not_attempted'] += 1
                    continue
                channel_run_counts[spike_type]['attempted'] += 1
                try:
                    window_ms_type = _stats_window_ms(spike_type)
                    half_win = int((window_ms_type / 2.0) * fs / 1000.0)
                    peaks_key = 'cs_peaks' if spike_type == 'CS' else 'ss_peaks'
                    peaks = np.array(res.get(peaks_key, []), dtype=int)
                    if duration_s and duration_s > 0:
                        rates[spike_type].append(len(peaks) / duration_s)
                    try:
                        chosen_for_rate = _select_event_bank(peaks, max_per_cell=None)
                        if chosen_for_rate is not None and len(chosen_for_rate) >= 2:
                            inst_rate = _instantaneous_rates_hz(
                                chosen_for_rate,
                                sdata.get('time_ms', []),
                                spike_type,
                            )
                            if inst_rate.size > 0:
                                all_stats[spike_type]['inst_rate'].extend(list(inst_rate))
                    except Exception:
                        pass
                    # compute SNRs
                    event_snrs = compute_event_snrs(
                        res,
                        spike_type,
                        fs,
                        window_ms=window_ms_type,
                        max_per_cell=None,
                        trace_override=trace_for_waveforms,
                    )
                    if len(event_snrs) > 0:
                        all_stats[spike_type]['snr'].extend(event_snrs)
                    # collect waveforms and fwhm
                    if trace_for_waveforms is not None:
                        trace = np.asarray(trace_for_waveforms, dtype=float)
                    else:
                        trace = res.get('cs_trace') if spike_type == 'CS' else (res.get('ss_trace') if res.get('ss_trace', None) is not None else res.get('detrended', None))
                    if trace is None or peaks.size == 0:
                        continue
                    fwhm_trace = np.asarray(res.get('cs_trace', trace), dtype=float) if spike_type == 'CS' else np.asarray(trace, dtype=float)
                    chosen = _select_event_bank(peaks, max_per_cell=None)
                    for p in chosen:
                        s = int(p - half_win); e = int(p + half_win)
                        if s < 0 or e > len(trace):
                            continue
                        wave = trace[s:e]
                        if len(wave) != (2 * half_win):
                            continue
                        if len(wave) > 5:
                            wave = wave - np.mean(wave[:5])
                        all_stats[spike_type]['waves'].append(wave)
                        fwhm = _event_fwhm_from_trace(fwhm_trace, p, fs, window_ms_type)
                        if np.isfinite(fwhm):
                            all_stats[spike_type]['fwhm'].append(fwhm)
                except Exception:
                    pass

        cs_r_mean, cs_r_std, cs_r_n = mean_std_count(rates['CS'])
        ss_r_mean, ss_r_std, ss_r_n = mean_std_count(rates['SS'])
        cs_snr_mean, cs_snr_std, cs_snr_n = mean_std_count(all_stats['CS']['snr'])
        ss_snr_mean, ss_snr_std, ss_snr_n = mean_std_count(all_stats['SS']['snr'])
        cs_fwhm_mean, cs_fwhm_std, cs_fwhm_n = mean_std_count(all_stats['CS']['fwhm'])
        ss_fwhm_mean, ss_fwhm_std, ss_fwhm_n = mean_std_count(all_stats['SS']['fwhm'])
        cs_inst_mean, cs_inst_std, cs_inst_n = mean_std_count(all_stats['CS']['inst_rate'])
        ss_inst_mean, ss_inst_std, ss_inst_n = mean_std_count(all_stats['SS']['inst_rate'])

        # Plot: 2 rows x 5 cols (last col for text summary)
        self.fig.clf()
        gs = self.fig.add_gridspec(2, 5, width_ratios=[1.0, 1.0, 1.0, 1.0, 0.8], wspace=0.4, hspace=0.5)
        # Shift full panel block left while keeping its width unchanged.
        self.fig.subplots_adjust(left=0.08, right=0.855)

        def _robust_hist_range(arr, q_lo=0.01, q_hi=0.99, floor_zero=True):
            x = np.asarray(arr, dtype=float)
            x = x[np.isfinite(x)]
            if x.size <= 0:
                return None
            try:
                lo = float(np.nanquantile(x, q_lo))
                hi = float(np.nanquantile(x, q_hi))
            except Exception:
                lo = float(np.nanmin(x))
                hi = float(np.nanmax(x))
            if floor_zero:
                lo = max(0.0, lo)
            # Fallback for degenerate/near-degenerate distributions.
            if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
                lo = max(0.0, float(np.nanmin(x))) if floor_zero else float(np.nanmin(x))
                hi = float(np.nanmax(x))
            if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
                return None
            # Small pad so last bin edge doesn't cut peak values too tightly.
            pad = 0.02 * (hi - lo)
            return (lo, hi + pad)

        def _pick_color(d, keys, default):
            for k in keys:
                try:
                    if k in d and d.get(k) is not None:
                        return d.get(k)
                except Exception:
                    pass
            return default

        for row, spike_type in enumerate(['CS', 'SS']):
            stats = all_stats[spike_type]
            waves = stats['waves']
            snr = stats['snr']
            fwhm = stats['fwhm']
            inst_rate = stats['inst_rate']
            channel_was_attempted = channel_run_counts[spike_type]['attempted'] > 0
            if channel_was_attempted:
                no_data_label = 'No data'
            else:
                no_data_label = f'{spike_type} not run\n(template missing)'
            # Try common color keys in parent/colors for robustness: prefer *_trace, then short name
            if spike_type == 'CS':
                color = _pick_color(colors, ['cs_trace', 'cs'], '#009E73')
            else:
                color = _pick_color(colors, ['ss_trace', 'ss'], '#D55E00')

            try:
                bg_alpha = float(self.spin_cs_bg_alpha.value()) if spike_type == 'CS' else float(self.spin_ss_bg_alpha.value())
            except Exception:
                bg_alpha = 0.3 if spike_type == 'CS' else 0.003
            bg_alpha = float(max(0.0, min(1.0, bg_alpha)))
            try:
                if parent is not None:
                    if spike_type == 'CS':
                        parent.params['STATS_CS_BG_ALPHA'] = bg_alpha
                    else:
                        parent.params['STATS_SS_BG_ALPHA'] = bg_alpha
            except Exception:
                pass

            # per-spike-type time window: CS=100ms, SS=50ms
            w_ms = _stats_window_ms(spike_type)

            ax1 = self.fig.add_subplot(gs[row, 0])
            mean_wave = None
            std_wave = None
            if len(waves) > 0:
                wave_list = [np.asarray(w, dtype=float).ravel() for w in waves if np.asarray(w).size > 0]
                wave_list = [w for w in wave_list if np.all(np.isfinite(w))]
                max_cap = 500 if spike_type == 'SS' else 500
                max_bg = min(len(waves), max_cap)
                for w in wave_list[:max_bg]:
                    ax1.plot(np.linspace(-w_ms/2.0, w_ms/2.0, len(w)), w, color=color, alpha=bg_alpha, lw=_get_linewidth(0.5))
                if len(wave_list) > 0:
                    min_len = int(min([len(w) for w in wave_list]))
                    if min_len > 1:
                        stack = np.vstack([w[:min_len] for w in wave_list])
                        mean_wave = np.mean(stack, axis=0)
                        std_wave = np.std(stack, axis=0)
                        ax1.plot(np.linspace(-w_ms/2.0, w_ms/2.0, min_len), mean_wave, color=color, lw=_get_linewidth(3))
            # Keep y=0 anchored by the mean waveform envelope instead of outlier traces.
            if mean_wave is not None and std_wave is not None and len(mean_wave) > 1:
                try:
                    y_low = float(np.nanmin(mean_wave - 2.0 * std_wave))
                    y_high = float(np.nanmax(mean_wave + 2.0 * std_wave))
                    if np.isfinite(y_low) and np.isfinite(y_high) and y_high > y_low:
                        pad = 0.08 * (y_high - y_low)
                        y_low -= pad
                        y_high += pad
                        if y_low > 0.0:
                            y_low = -pad
                        if y_high < 0.0:
                            y_high = pad
                        ax1.set_ylim(y_low, y_high)
                except Exception:
                    pass
            ax1.axhline(0.0, color='0.5', lw=_get_linewidth(0.8), alpha=0.6, zorder=1)
            if not channel_was_attempted:
                ax1.text(0.5, 0.5, no_data_label, ha='center', va='center', transform=ax1.transAxes)
            ax1.set_title(f"{spike_type} Waveforms")
            ax1.set_xlabel('ms')
            try:
                ax1.spines['top'].set_visible(False)
            except Exception:
                pass
            try:
                ax1.spines['right'].set_visible(False)
            except Exception:
                pass

            ax2 = self.fig.add_subplot(gs[row, 1])
            if len(fwhm) > 0:
                fwhm_arr = np.asarray(fwhm, dtype=float)
                fwhm_arr = fwhm_arr[np.isfinite(fwhm_arr)]
                ax2.hist(fwhm_arr, bins=20, color=color, alpha=0.8)
                ax2.set_title('FWHM')
                if fwhm_arr.size > 0:
                    lo = max(0.0, float(np.nanmin(fwhm_arr)) * 0.95)
                    hi = float(np.nanmax(fwhm_arr)) * 1.05
                    if hi > lo:
                        ax2.set_xlim(lo, hi)
            ax2.set_xlabel('FWHM (ms)')
            ax2.set_ylabel('Count')
            try:
                ax2.spines['top'].set_visible(False)
            except Exception:
                pass
            try:
                ax2.spines['right'].set_visible(False)
            except Exception:
                pass
            if len(fwhm) == 0:
                ax2.text(0.5, 0.5, no_data_label, ha='center', va='center')

            ax3 = self.fig.add_subplot(gs[row, 2])
            if len(snr) > 0:
                snr_arr = np.asarray(snr, dtype=float)
                snr_arr = snr_arr[np.isfinite(snr_arr)]
                snr_range = _robust_hist_range(snr_arr, q_lo=0.01, q_hi=0.99, floor_zero=True)
                if snr_range is not None:
                    ax3.hist(snr_arr, bins=20, range=snr_range, color=color, alpha=0.8)
                else:
                    ax3.hist(snr_arr, bins=20, color=color, alpha=0.8)
                ax3.set_title('SNR')
                if snr_arr.size > 0:
                    if snr_range is not None and snr_range[1] > snr_range[0]:
                        ax3.set_xlim(snr_range[0], snr_range[1])
                    else:
                        lo = max(0.0, float(np.nanmin(snr_arr)) * 0.95)
                        hi = float(np.nanmax(snr_arr)) * 1.05
                        if hi > lo:
                            ax3.set_xlim(lo, hi)
            ax3.set_xlabel('SNR')
            ax3.set_ylabel('Count')
            try:
                ax3.spines['top'].set_visible(False)
            except Exception:
                pass
            try:
                ax3.spines['right'].set_visible(False)
            except Exception:
                pass
            if len(snr) == 0:
                ax3.text(0.5, 0.5, no_data_label, ha='center', va='center')

            ax4 = self.fig.add_subplot(gs[row, 3])
            if len(inst_rate) > 0:
                rate_arr = np.asarray(inst_rate, dtype=float)
                rate_arr = rate_arr[np.isfinite(rate_arr)]
                rate_range = _robust_hist_range(rate_arr, q_lo=0.01, q_hi=0.99, floor_zero=True)
                if rate_range is not None:
                    ax4.hist(rate_arr, bins=20, range=rate_range, color=color, alpha=0.8)
                else:
                    ax4.hist(rate_arr, bins=20, color=color, alpha=0.8)
                ax4.set_title('Instantaneous rate')
                if rate_arr.size > 0:
                    if rate_range is not None and rate_range[1] > rate_range[0]:
                        ax4.set_xlim(rate_range[0], rate_range[1])
                    else:
                        lo = max(0.0, float(np.nanmin(rate_arr)) * 0.95)
                        hi = float(np.nanmax(rate_arr)) * 1.05
                        if hi > lo:
                            ax4.set_xlim(lo, hi)
            ax4.set_xlabel('Rate (Hz)')
            ax4.set_ylabel('Count')
            try:
                ax4.spines['top'].set_visible(False)
            except Exception:
                pass
            try:
                ax4.spines['right'].set_visible(False)
            except Exception:
                pass
            if len(inst_rate) == 0:
                ax4.text(0.5, 0.5, no_data_label, ha='center', va='center')

            # right-side text summary
            ax_txt = self.fig.add_subplot(gs[row, 4])
            ax_txt.axis('off')
            txt_lines = []
            if not channel_was_attempted:
                txt_lines.append('Rate: N/A')
                txt_lines.append('Not run: template missing')
            else:
                txt_lines.append(f"Rate: {cs_r_mean:.2f}±{cs_r_std:.2f} Hz" if spike_type == 'CS' else f"Rate: {ss_r_mean:.2f}±{ss_r_std:.2f} Hz")
                if spike_type == 'CS':
                    txt_lines.append(f"FWHM: {cs_fwhm_mean:.2f}±{cs_fwhm_std:.2f} ms (n={cs_fwhm_n})")
                    txt_lines.append(f"SNR: {cs_snr_mean:.2f}±{cs_snr_std:.2f} (n={cs_snr_n})")
                    txt_lines.append(f"Inst rate: {cs_inst_mean:.2f}±{cs_inst_std:.2f} Hz (n={cs_inst_n})")
                else:
                    txt_lines.append(f"FWHM: {ss_fwhm_mean:.2f}±{ss_fwhm_std:.2f} ms (n={ss_fwhm_n})")
                    txt_lines.append(f"SNR: {ss_snr_mean:.2f}±{ss_snr_std:.2f} (n={ss_snr_n})")
                    txt_lines.append(f"Inst rate: {ss_inst_mean:.2f}±{ss_inst_std:.2f} Hz (n={ss_inst_n})")
                not_attempted = channel_run_counts[spike_type]['not_attempted']
                if not_attempted > 0:
                    txt_lines.append(f'Excluded not-run cells: {not_attempted}')
            ax_txt.text(0.02, 0.5, '\n'.join(txt_lines), va='center', ha='left', fontsize=10)

        self.canvas.draw()

    def save_figure(self):
        try:
            filename = save_figure_with_dialog(
                lambda title, default, flt: QFileDialog.getSaveFileName(self, title, default, flt),
                self.canvas.figure,
                default_name='stats_figure.svg',
            )
            if filename:
                QMessageBox.information(self, 'Saved', f'Figure saved as {filename}')
        except Exception as e:
            QMessageBox.critical(self, 'Error', f'Failed to save figure: {e}')


class SettingsDialog(QtWidgets.QDialog):
    """Advanced settings: keep only detection toggle; color scheme stays in main UI."""
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle('Advanced Settings')
        self.resize(*_scaled_size(460, 280))
        self.parent_win = parent

        layout = QtWidgets.QVBoxLayout()

        form = QtWidgets.QFormLayout()
        p = parent.params if parent is not None else {}

        # Negative going toggle (only detection-related control retained)
        self.chk_negative = QtWidgets.QCheckBox('Negative going (invert)')
        self.chk_negative.setChecked(p.get('NEGATIVE_GOING', True))
        form.addRow(self.chk_negative)
        self.chk_denoise_cs = QtWidgets.QCheckBox('Use denoised trace for CS detection')
        self.chk_denoise_cs.setChecked(bool(p.get('DENOISE_APPLY_TO_CS', False)))
        form.addRow(self.chk_denoise_cs)
        # CS min dist and SS-specific params moved into Advanced Settings
        self.spin_cs_mind = QtWidgets.QDoubleSpinBox(); self.spin_cs_mind.setRange(0.0,1000.0); self.spin_cs_mind.setValue(p.get('CS_MIN_DIST_MS', 25.0))
        self.spin_cs_min_fwhm = QtWidgets.QDoubleSpinBox(); self.spin_cs_min_fwhm.setRange(0.0,1000.0); self.spin_cs_min_fwhm.setDecimals(2); self.spin_cs_min_fwhm.setValue(p.get('CS_MIN_FWHM_MS', 4.0))
        self.spin_ss_mind = QtWidgets.QDoubleSpinBox(); self.spin_ss_mind.setRange(0.0,1000.0); self.spin_ss_mind.setValue(p.get('SS_MIN_DIST_MS', 4.0))
        self.spin_ss_blank = QtWidgets.QDoubleSpinBox(); self.spin_ss_blank.setRange(0.0,1000.0); self.spin_ss_blank.setValue(p.get('SS_BLANK_MS', 18.0))
        self.spin_initial_blank = QtWidgets.QDoubleSpinBox(); self.spin_initial_blank.setRange(0.0,5000.0); self.spin_initial_blank.setValue(p.get('INITIAL_BLANK_MS', 150.0))
        self.spin_tpl_cs_window = QtWidgets.QDoubleSpinBox(); self.spin_tpl_cs_window.setRange(1.0,200.0); self.spin_tpl_cs_window.setDecimals(1); self.spin_tpl_cs_window.setValue(p.get('TEMPLATE_CS_WINDOW_MS', 30.0))
        self.spin_tpl_ss_window = QtWidgets.QDoubleSpinBox(); self.spin_tpl_ss_window.setRange(1.0,100.0); self.spin_tpl_ss_window.setDecimals(1); self.spin_tpl_ss_window.setValue(p.get('TEMPLATE_SS_WINDOW_MS', 8.0))
        self.spin_line_scale = QtWidgets.QDoubleSpinBox(); self.spin_line_scale.setRange(0.2,5.0); self.spin_line_scale.setDecimals(2); self.spin_line_scale.setSingleStep(0.1); self.spin_line_scale.setValue(float(p.get('LINE_WIDTH_SCALE', 0.7)))
        self.combo_raw_scale_unit = QtWidgets.QComboBox()
        self.combo_raw_scale_unit.addItems(['Sigma', 'dF/F (%)'])
        self.combo_raw_scale_unit.setCurrentText(str(p.get('RAW_SCALE_BAR_UNIT', 'Sigma')))
        form.addRow('CS min dist (ms):', self.spin_cs_mind)
        form.addRow('CS min FWHM (ms):', self.spin_cs_min_fwhm)
        form.addRow('SS min dist (ms):', self.spin_ss_mind)
        form.addRow('SS blank centered on CS (ms):', self.spin_ss_blank)
        form.addRow('Initial blank (ms):', self.spin_initial_blank)
        form.addRow('Template CS window (ms):', self.spin_tpl_cs_window)
        form.addRow('Template SS window (ms):', self.spin_tpl_ss_window)
        form.addRow('Global line thickness:', self.spin_line_scale)
        form.addRow('Raw scale-bar unit:', self.combo_raw_scale_unit)

        layout.addLayout(form)

        # Inline color pickers (embed color scheme settings here — no extra dialog)
        layout.addWidget(QtWidgets.QLabel('Colors:'))
        self.color_keys = ['raw','baseline','cs_trace','ss_trace','cs_thresh','ss_thresh']
        self.color_labels = {}
        grid = QtWidgets.QGridLayout()
        cols = parent.colors if parent is not None else {}
        # default (original) color scheme to fall back to when parent lacks keys
        default_colors = {
            'raw': '#333333',
            'baseline': '#FFC20A',
            'cs_trace': '#009E73',
            'ss_trace': '#D55E00',
            'cs_thresh': '#56B4E9',
            'ss_thresh': '#CC79A7'
        }
        # store defaults on the instance for use in other methods
        self.default_colors = dict(default_colors)
        color_display = ['Raw', 'Baseline', 'CS Trace', 'SS Trace', 'CS Threshold', 'SS Threshold']
        for i, key in enumerate(self.color_keys):
            grid.addWidget(QtWidgets.QLabel(color_display[i]+':'), i, 0)
            lbl = QtWidgets.QLabel('   ')
            lbl.setFixedHeight(20)
            curcol = cols.get(key, default_colors.get(key, '#FFFFFF'))
            lbl.setStyleSheet(f'background-color: {curcol};')
            lbl.setProperty('color_hex', curcol)
            btn = QtWidgets.QPushButton('Pick')
            # handler captures label and key
            def _make_handler(l=lbl, k=key):
                def _h():
                    cur = l.property('color_hex') or cols.get(k, '#ffffff')
                    col = QColorDialog.getColor(QColor(cur), self, f'Pick color for {k}')
                    if col.isValid():
                        hexc = col.name()
                        l.setStyleSheet(f'background-color: {hexc};')
                        l.setProperty('color_hex', hexc)
                return _h
            btn.clicked.connect(_make_handler())
            grid.addWidget(lbl, i, 1)
            grid.addWidget(btn, i, 2)
            self.color_labels[key] = lbl
        layout.addLayout(grid)

        # Buttons
        btns = QtWidgets.QHBoxLayout()
        ok = QtWidgets.QPushButton('OK'); cancel = QtWidgets.QPushButton('Cancel')
        ok.clicked.connect(self.save_and_close); cancel.clicked.connect(self.reject)
        btns.addStretch(1); btns.addWidget(ok); btns.addWidget(cancel)
        layout.addLayout(btns)

        self.setLayout(layout)

    def save_and_close(self):
        # Apply negative-going toggle
        try:
            self.parent_win.params['NEGATIVE_GOING'] = bool(self.chk_negative.isChecked())
            self.parent_win.params['DENOISE_APPLY_TO_CS'] = bool(self.chk_denoise_cs.isChecked())
        except Exception:
            pass
        # Apply SS settings
        try:
            self.parent_win.params['CS_MIN_DIST_MS'] = float(self.spin_cs_mind.value())
            self.parent_win.params['CS_MIN_FWHM_MS'] = float(self.spin_cs_min_fwhm.value())
            self.parent_win.params['SS_MIN_DIST_MS'] = float(self.spin_ss_mind.value())
            self.parent_win.params['SS_BLANK_MS'] = float(self.spin_ss_blank.value())
            self.parent_win.params['INITIAL_BLANK_MS'] = float(self.spin_initial_blank.value())
            self.parent_win.params['TEMPLATE_CS_WINDOW_MS'] = float(self.spin_tpl_cs_window.value())
            self.parent_win.params['TEMPLATE_SS_WINDOW_MS'] = float(self.spin_tpl_ss_window.value())
            self.parent_win.params['LINE_WIDTH_SCALE'] = float(self.spin_line_scale.value())
            self.parent_win.params['RAW_SCALE_BAR_UNIT'] = str(self.combo_raw_scale_unit.currentText())
            _set_user_linewidth_scale(self.parent_win.params['LINE_WIDTH_SCALE'])
            for attr, key in [
                ('spin_ss_mind', 'SS_MIN_DIST_MS'),
                ('spin_ss_blank', 'SS_BLANK_MS'),
            ]:
                w = getattr(self.parent_win, attr, None)
                if w is not None:
                    try:
                        old = bool(w.blockSignals(True))
                    except Exception:
                        old = False
                    try:
                        w.setValue(float(self.parent_win.params[key]))
                    finally:
                        try:
                            w.blockSignals(old)
                        except Exception:
                            pass
        except Exception:
            pass
        # Apply inline color choices to parent.colors
        try:
            cols = self.parent_win.colors
            for k, lbl in self.color_labels.items():
                hexc = lbl.property('color_hex') if lbl.property('color_hex') is not None else self.default_colors.get(k, cols.get(k))
                if hexc is None:
                    continue
                cols[k] = hexc
        except Exception:
            pass
        self.accept()


class DenoisingSettingsDialog(QtWidgets.QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle('Denoising Settings')
        self.resize(*_scaled_size(1180, 760))
        self.parent_win = parent
        p = parent.params if parent is not None else {}
        cfg = default_denoise_config()
        self._sig = None
        self._t = None
        self._fs = None
        self._last_meta = None
        self._preview_timer = QtCore.QTimer(self)
        self._preview_timer.setSingleShot(True)
        self._preview_timer.setInterval(120)
        self._preview_timer.timeout.connect(self.run_preview)

        root = QtWidgets.QVBoxLayout()

        # Controls (left) + preview (right) to keep plots readable.
        splitter = QtWidgets.QSplitter(Qt.Orientation.Horizontal)

        left_container = QtWidgets.QWidget()
        left_layout = QtWidgets.QVBoxLayout(left_container)

        top_form = QtWidgets.QFormLayout()
        self.spin_preview_window = QtWidgets.QDoubleSpinBox()
        self.spin_preview_window.setRange(100.0, 10000.0)
        self.spin_preview_window.setDecimals(0)
        self.spin_preview_window.setSuffix(' ms')
        self.spin_preview_window.setValue(float(p.get('DENOISE_PREVIEW_WINDOW_MS', 1000.0)))
        top_form.addRow('Preview window:', self.spin_preview_window)

        self.spin_f_min = QtWidgets.QDoubleSpinBox(); self.spin_f_min.setRange(0.5, 2000.0); self.spin_f_min.setValue(float(p.get('DENOISE_F_MIN_HZ', cfg['f_min_hz'])))
        self.spin_f_max = QtWidgets.QDoubleSpinBox(); self.spin_f_max.setRange(1.0, 5000.0); self.spin_f_max.setValue(float(p.get('DENOISE_F_MAX_HZ', cfg['f_max_hz'])))
        self.spin_n_freqs = QtWidgets.QSpinBox(); self.spin_n_freqs.setRange(8, 256); self.spin_n_freqs.setValue(int(p.get('DENOISE_N_FREQS', cfg['n_freqs'])))
        self.spin_min_clusters = QtWidgets.QSpinBox(); self.spin_min_clusters.setRange(1, 20); self.spin_min_clusters.setValue(int(p.get('DENOISE_MIN_CLUSTERS', cfg['min_clusters'])))
        self.spin_max_clusters = QtWidgets.QSpinBox(); self.spin_max_clusters.setRange(1, 20); self.spin_max_clusters.setValue(int(p.get('DENOISE_MAX_CLUSTERS', cfg['max_clusters'])))
        self.spin_pca = QtWidgets.QSpinBox(); self.spin_pca.setRange(1, 32); self.spin_pca.setValue(int(p.get('DENOISE_MAX_PCA_COMPONENTS', cfg['max_pca_components'])))
        self.spin_thr_sigma = QtWidgets.QDoubleSpinBox(); self.spin_thr_sigma.setRange(0.1, 10.0); self.spin_thr_sigma.setDecimals(2); self.spin_thr_sigma.setValue(float(p.get('DENOISE_THRESHOLD_SIGMA', cfg['threshold_sigma'])))
        self.spin_att_min = QtWidgets.QDoubleSpinBox(); self.spin_att_min.setRange(0.0, 1.0); self.spin_att_min.setDecimals(2); self.spin_att_min.setValue(float(p.get('DENOISE_ATTENUATION_MIN', cfg['attenuation_min'])))
        self.chk_soft = QtWidgets.QCheckBox('Graded below-threshold attenuation')
        self.chk_soft.setChecked(bool(p.get('DENOISE_SOFT_THRESHOLD', cfg['soft_threshold'])))
        self.spin_cycles = QtWidgets.QDoubleSpinBox(); self.spin_cycles.setRange(0.5, 10.0); self.spin_cycles.setDecimals(2); self.spin_cycles.setValue(float(p.get('DENOISE_MOVING_CYCLES', cfg['moving_cycles'])))
        self.spin_max_tp = QtWidgets.QSpinBox(); self.spin_max_tp.setRange(1000, 200000); self.spin_max_tp.setValue(int(p.get('DENOISE_MAX_TIMEPOINTS_FOR_CLUSTERING', cfg['max_timepoints_for_clustering'])))

        self.chk_event_refine = QtWidgets.QCheckBox('Event refinement (PC1-based attenuation)')
        self.chk_event_refine.setChecked(bool(p.get('DENOISE_EVENT_REFINE_ENABLED', cfg['event_refine_enabled'])))
        self.spin_evt_win = QtWidgets.QDoubleSpinBox(); self.spin_evt_win.setRange(2.0, 200.0); self.spin_evt_win.setValue(float(p.get('DENOISE_EVENT_REFINE_WINDOW_MS', cfg['event_refine_window_ms'])))
        self.spin_evt_sigma = QtWidgets.QDoubleSpinBox(); self.spin_evt_sigma.setRange(0.5, 10.0); self.spin_evt_sigma.setValue(float(p.get('DENOISE_EVENT_REFINE_SIGMA', cfg['event_refine_sigma'])))
        self.spin_evt_z = QtWidgets.QDoubleSpinBox(); self.spin_evt_z.setRange(-5.0, 5.0); self.spin_evt_z.setDecimals(2); self.spin_evt_z.setValue(float(p.get('DENOISE_EVENT_REFINE_PC1_Z_CUTOFF', cfg['event_refine_pc1_z_cutoff'])))
        self.spin_evt_att = QtWidgets.QDoubleSpinBox(); self.spin_evt_att.setRange(0.0, 1.0); self.spin_evt_att.setDecimals(2); self.spin_evt_att.setValue(float(p.get('DENOISE_EVENT_REFINE_ATTENUATION', cfg['event_refine_attenuation'])))

        group_main = QtWidgets.QGroupBox('General')
        group_main.setLayout(top_form)
        left_layout.addWidget(group_main)

        group_tf = QtWidgets.QGroupBox('Time-frequency transform')
        form_tf = QtWidgets.QFormLayout()
        form_tf.addRow('Min frequency (Hz):', self.spin_f_min)
        form_tf.addRow('Max frequency (Hz):', self.spin_f_max)
        form_tf.addRow('Frequency bins (resolution):', self.spin_n_freqs)
        group_tf.setLayout(form_tf)
        left_layout.addWidget(group_tf)

        self.chk_show_advanced = QtWidgets.QCheckBox('Show advanced settings')
        self.chk_show_advanced.setChecked(False)
        self.chk_show_advanced.toggled.connect(self._toggle_advanced)
        left_layout.addWidget(self.chk_show_advanced)

        group_cluster = QtWidgets.QGroupBox('Frequency clustering')
        form_cluster = QtWidgets.QFormLayout()
        form_cluster.addRow('Min clusters:', self.spin_min_clusters)
        form_cluster.addRow('Max clusters:', self.spin_max_clusters)
        form_cluster.addRow('Max PCA components:', self.spin_pca)
        form_cluster.addRow('Max timepoints for clustering:', self.spin_max_tp)
        group_cluster.setLayout(form_cluster)
        left_layout.addWidget(group_cluster)

        group_thr = QtWidgets.QGroupBox('Adaptive threshold and attenuation')
        form_thr = QtWidgets.QFormLayout()
        form_thr.addRow('Adaptive threshold sigma:', self.spin_thr_sigma)
        form_thr.addRow('Min attenuation factor:', self.spin_att_min)
        form_thr.addRow(self.chk_soft)
        group_thr.setLayout(form_thr)
        left_layout.addWidget(group_thr)

        group_evt = QtWidgets.QGroupBox('Event refinement')
        form_evt = QtWidgets.QFormLayout()
        form_evt.addRow(self.chk_event_refine)
        form_evt.addRow('Event refine window (ms):', self.spin_evt_win)
        form_evt.addRow('Event refine sigma:', self.spin_evt_sigma)
        form_evt.addRow('Event PC1 z cutoff:', self.spin_evt_z)
        form_evt.addRow('Event attenuation factor:', self.spin_evt_att)
        group_evt.setLayout(form_evt)
        left_layout.addWidget(group_evt)

        group_adv = QtWidgets.QGroupBox('Advanced')
        form_adv = QtWidgets.QFormLayout()
        form_adv.addRow('Moving cycles for local threshold:', self.spin_cycles)
        group_adv.setLayout(form_adv)
        left_layout.addWidget(group_adv)

        self._advanced_groups = [group_cluster, group_evt, group_adv]
        self._toggle_advanced(False)
        left_layout.addStretch(1)

        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(left_container)
        splitter.addWidget(scroll)

        right_container = QtWidgets.QWidget()
        right_layout = QtWidgets.QVBoxLayout(right_container)
        self.fig = _make_figure(11.2, 7.2)
        self.canvas = FigureCanvas(self.fig)
        right_layout.addWidget(self.canvas, 1)
        self.lbl_plot_hint = QtWidgets.QLabel('QC panels show raw vs denoised trace, wavelet power, cluster masks, thresholding, and event-PC rejection.')
        self.lbl_plot_hint.setWordWrap(True)
        right_layout.addWidget(self.lbl_plot_hint)
        splitter.addWidget(right_container)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)

        root.addWidget(splitter, 1)

        btn_row = QtWidgets.QHBoxLayout()
        self.btn_tips = QtWidgets.QPushButton('Tips')
        self.btn_tips.clicked.connect(self.show_tips)
        self.lbl_info = QtWidgets.QLabel('Preview uses averaged + baseline-corrected trace of selected cell.')
        self.lbl_info.setWordWrap(True)
        btn_row.addWidget(self.btn_tips)
        btn_row.addWidget(self.lbl_info)
        btn_row.addStretch(1)

        ok = QtWidgets.QPushButton('OK')
        cancel = QtWidgets.QPushButton('Cancel')
        ok.clicked.connect(self.save_and_accept)
        cancel.clicked.connect(self.reject)
        btn_row.addWidget(ok)
        btn_row.addWidget(cancel)
        root.addLayout(btn_row)

        self.setLayout(root)
        self._connect_live_preview_signals()
        self._schedule_preview()

    def _connect_live_preview_signals(self):
        watch_widgets = [
            self.spin_preview_window,
            self.spin_f_min,
            self.spin_f_max,
            self.spin_n_freqs,
            self.spin_min_clusters,
            self.spin_max_clusters,
            self.spin_pca,
            self.spin_thr_sigma,
            self.spin_att_min,
            self.chk_soft,
            self.spin_cycles,
            self.spin_max_tp,
            self.chk_event_refine,
            self.spin_evt_win,
            self.spin_evt_sigma,
            self.spin_evt_z,
            self.spin_evt_att,
            self.chk_show_advanced,
        ]
        for w in watch_widgets:
            try:
                if hasattr(w, 'valueChanged'):
                    w.valueChanged.connect(self._schedule_preview)
                if hasattr(w, 'stateChanged'):
                    w.stateChanged.connect(self._schedule_preview)
                if hasattr(w, 'toggled'):
                    w.toggled.connect(self._schedule_preview)
            except Exception:
                pass
        try:
            if self.parent_win is not None and hasattr(self.parent_win, 'slider_time'):
                self.parent_win.slider_time.valueChanged.connect(self._schedule_preview)
        except Exception:
            pass

    def _schedule_preview(self, *_args):
        try:
            self._preview_timer.start()
        except Exception:
            self.run_preview()

    def _cfg_from_controls(self):
        min_k = int(self.spin_min_clusters.value())
        max_k = int(self.spin_max_clusters.value())
        if max_k < min_k:
            max_k = min_k
        return {
            'f_min_hz': float(self.spin_f_min.value()),
            'f_max_hz': float(self.spin_f_max.value()),
            'n_freqs': int(self.spin_n_freqs.value()),
            'min_clusters': int(min_k),
            'max_clusters': int(max_k),
            'max_pca_components': int(self.spin_pca.value()),
            'threshold_sigma': float(self.spin_thr_sigma.value()),
            'attenuation_min': float(self.spin_att_min.value()),
            'soft_threshold': bool(self.chk_soft.isChecked()),
            'moving_cycles': float(self.spin_cycles.value()),
            'max_timepoints_for_clustering': int(self.spin_max_tp.value()),
            'event_refine_enabled': bool(self.chk_event_refine.isChecked()),
            'event_refine_window_ms': float(self.spin_evt_win.value()),
            'event_refine_sigma': float(self.spin_evt_sigma.value()),
            'event_refine_pc1_z_cutoff': float(self.spin_evt_z.value()),
            'event_refine_attenuation': float(self.spin_evt_att.value()),
        }

    def _set_preview_trace_ylim(self, ax, arr, mask):
        try:
            vals = np.asarray(arr, dtype=float)[mask]
            vals = vals[np.isfinite(vals)]
            if vals.size < 5:
                return
            lo, hi = np.nanpercentile(vals, [0.5, 99.5])
            if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
                lo, hi = float(np.nanmin(vals)), float(np.nanmax(vals))
            span = max(float(hi - lo), 1e-9)
            pad = max(0.15 * span, 1e-9)
            ax.set_ylim(float(lo - pad), float(hi + pad))
        except Exception:
            pass

    def _denoise_setting_diagnosis(self, cfg, meta):
        notes = []
        try:
            if float(cfg.get('f_min_hz', 0.0)) >= 100.0:
                notes.append('high min freq removes subthreshold/slow components')
            if float(cfg.get('threshold_sigma', 1.5)) <= 1.1:
                notes.append('low threshold sigma is aggressive')
            if float(cfg.get('attenuation_min', 0.25)) <= 0.10:
                notes.append('very low attenuation can strongly suppress below-threshold frames')
            if int(cfg.get('n_freqs', 72)) <= 32:
                notes.append('few frequency bins give coarse clustering')
            if isinstance(meta, dict) and int(meta.get('n_clusters', 1)) <= 1:
                notes.append('only one frequency cluster was used')
            if isinstance(meta, dict):
                atten = np.asarray(meta.get('attenuation_mask', np.array([])), dtype=float)
                if atten.size > 0:
                    frac = 100.0 * float(np.mean(atten < 0.99))
                    if frac > 30.0:
                        notes.append(f'{frac:.0f}% of frames attenuated')
        except Exception:
            pass
        return '; '.join(notes) if notes else 'settings look moderate'

    def run_preview(self):
        if self.parent_win is None or not hasattr(self.parent_win, '_get_current_corrected_signal_full'):
            return
        sig, t, fs = self.parent_win._get_current_corrected_signal_full()
        if sig is None or t is None or fs is None:
            QMessageBox.warning(self, 'No data', 'No active session/cell trace available.')
            return
        self._sig = np.asarray(sig, dtype=float)
        self._t = np.asarray(t, dtype=float)
        self._fs = float(fs)

        cfg = self._cfg_from_controls()
        y, meta = adaptive_wavelet_denoise(self._sig, self._fs, cfg=cfg)

        # Show a local time window to make spike-level QC easier.
        preview_ms = float(self.spin_preview_window.value())
        preview_ms = max(100.0, preview_ms)
        center_t = self._get_main_center_time(float(self._t[0]), float(self._t[-1]))
        x0 = center_t - 0.5 * preview_ms
        x1 = center_t + 0.5 * preview_ms
        if x0 < float(self._t[0]):
            x0 = float(self._t[0])
            x1 = min(float(self._t[-1]), x0 + preview_ms)
        if x1 > float(self._t[-1]):
            x1 = float(self._t[-1])
            x0 = max(float(self._t[0]), x1 - preview_ms)

        self.fig.clf()
        gs = self.fig.add_gridspec(3, 2, wspace=0.30, hspace=0.68)
        trace_gs = gs[0, 0].subgridspec(2, 1, hspace=0.04)
        ax1_raw = self.fig.add_subplot(trace_gs[0, 0])
        ax1 = self.fig.add_subplot(trace_gs[1, 0], sharex=ax1_raw)
        ax2 = self.fig.add_subplot(gs[0, 1])
        ax3 = self.fig.add_subplot(gs[1, 0])
        ax4 = self.fig.add_subplot(gs[1, 1])
        ax5 = self.fig.add_subplot(gs[2, 0])
        ax6 = self.fig.add_subplot(gs[2, 1])

        ax1_raw.plot(self._t, self._sig, color='#7a7a7a', lw=_get_linewidth(1.0), alpha=0.85)
        ax1.plot(self._t, y, color='#1f77b4', lw=_get_linewidth(1.0), alpha=0.95)
        ax1_raw.set_xlim(x0, x1)
        ax1.set_xlim(x0, x1)
        mwin = (self._t >= x0) & (self._t <= x1)
        self._set_preview_trace_ylim(ax1_raw, self._sig, mwin)
        self._set_preview_trace_ylim(ax1, y, mwin)
        ax1_raw.text(0.01, 0.88, 'Input trace', transform=ax1_raw.transAxes, ha='left', va='top', fontsize=_scale_font(9), color='#555555')
        ax1.text(0.01, 0.88, 'Denoised trace', transform=ax1.transAxes, ha='left', va='top', fontsize=_scale_font(9), color='#1f77b4')
        ax1_raw.set_ylabel('Input')
        ax1.set_ylabel('Denoised')
        ax1.set_xlabel('Time (ms)')
        try:
            ax1_raw.set_xticks([])
            ax1_raw.tick_params(axis='x', which='both', bottom=False, top=False, labelbottom=False)
            ax1_raw.spines['bottom'].set_visible(False)
        except Exception:
            pass

        if isinstance(meta, dict) and meta.get('ok', False):
            freq = np.asarray(meta.get('freqs_hz', np.array([])), dtype=float)
            mat = np.asarray(meta.get('coeff_abs_norm', np.array([])), dtype=float)
            if mat.ndim == 2 and mat.shape[0] > 0 and mat.shape[1] > 0 and freq.size == mat.shape[0]:
                ds = max(1, int(mat.shape[1] / 1200))
                t_img = self._t[::ds]
                mat_img = mat[:, ::ds]
                extent = [float(t_img[0]), float(t_img[-1]), float(np.min(freq)), float(np.max(freq))]
                im = ax2.imshow(mat_img, aspect='auto', origin='lower', extent=extent, cmap='viridis', interpolation='nearest')
                try:
                    labels = np.asarray(meta.get('cluster_labels', np.array([])), dtype=int)
                    for cid in np.unique(labels):
                        f_sel = freq[labels == cid]
                        if f_sel.size:
                            ax2.text(x1, float(np.mean(f_sel)), f'c{int(cid)}', va='center', ha='right', color='white', fontsize=7)
                except Exception:
                    pass
            else:
                ax2.text(0.5, 0.5, 'No coefficient map', ha='center', va='center', transform=ax2.transAxes)
            ax2.set_title('Complex Morlet power by frequency', fontsize=_scale_font(10), pad=3)
            ax2.set_xlabel('')
            ax2.set_ylabel('Frequency (Hz)')
            ax2.set_xlim(x0, x1)

            mask = np.asarray(meta.get('attenuation_mask', np.ones_like(self._sig)), dtype=float)
            ax3.plot(self._t, mask, color='#d55e00', lw=_get_linewidth(1.0))
            ax3.set_xlim(x0, x1)
            ax3.set_ylim(-0.05, 1.05)
            ax3.set_title('Attenuation multiplier over time', fontsize=_scale_font(10), pad=3)
            ax3.set_xlabel('')
            ax3.set_ylabel('Multiplier')

            labels = np.asarray(meta.get('cluster_labels', np.array([])), dtype=int)
            if labels.size == freq.size and labels.size > 0:
                order = np.argsort(freq)
                ax4.scatter(freq[order], labels[order], s=22, color='#009e73', alpha=0.9)
                ax4.set_xlabel('Frequency (Hz)')
                ax4.set_ylabel('Cluster id')
                ax4.set_title('Ward frequency clusters', fontsize=_scale_font(10), pad=3)
            else:
                ax4.text(0.5, 0.5, 'No cluster map', ha='center', va='center', transform=ax4.transAxes)
                ax4.set_title('Ward frequency clusters', fontsize=_scale_font(10), pad=3)

            # Cluster-wise threshold diagnostics (shows threshold is per-cluster).
            cstats = list(meta.get('cluster_stats', [])) if isinstance(meta.get('cluster_stats', []), list) else []
            if len(cstats) > 0:
                msel = (self._t >= x0) & (self._t <= x1)
                plotted = 0
                for cs in cstats[:6]:
                    env = np.asarray(cs.get('envelope', np.array([])), dtype=float)
                    thr = np.asarray(cs.get('threshold', np.array([])), dtype=float)
                    cid = int(cs.get('cluster_id', -1))
                    if env.size != self._t.size or thr.size != self._t.size:
                        continue
                    mask_i = np.asarray(cs.get('mask', np.array([])), dtype=float)
                    ax5.plot(self._t[msel], env[msel], lw=_get_linewidth(0.9), alpha=0.70, label=f'c{cid} signal')
                    ax5.plot(self._t[msel], thr[msel], lw=_get_linewidth(1.0), ls='--', alpha=0.85, label=f'c{cid} threshold')
                    if mask_i.size == self._t.size:
                        below = mask_i[msel] < 0.99
                        if np.any(below):
                            ax5.fill_between(self._t[msel], np.nanmin(env[msel]), np.nanmax(thr[msel]), where=below, color='#d55e00', alpha=0.06)
                    plotted += 1
                if plotted > 0:
                    ax5.legend(frameon=False, fontsize=7, ncol=2)
                else:
                    ax5.text(0.5, 0.5, 'No cluster threshold curves', ha='center', va='center', transform=ax5.transAxes)
            else:
                ax5.text(0.5, 0.5, 'No cluster diagnostics', ha='center', va='center', transform=ax5.transAxes)
            ax5.set_title('Cluster threshold gates', fontsize=_scale_font(10), pad=3)
            ax5.set_xlabel('Time (ms)')
            ax5.set_ylabel('Magnitude')
            ax5.set_xlim(x0, x1)

            # PCA-score diagnostics for event refinement.
            ev = meta.get('event_refine', {}) if isinstance(meta.get('event_refine', {}), dict) else {}
            pidx = np.asarray(ev.get('peak_indices', np.array([])), dtype=int)
            pz = np.asarray(ev.get('peak_scores_z', np.array([])), dtype=float)
            patt = np.asarray(ev.get('peak_att_mask', np.array([])), dtype=bool)
            cutoff = float(ev.get('cutoff', np.nan)) if np.isfinite(ev.get('cutoff', np.nan)) else float(cfg.get('event_refine_pc1_z_cutoff', -0.5))
            if pidx.size > 0 and pz.size == pidx.size:
                pt = self._t[np.clip(pidx, 0, self._t.size - 1)]
                keep = (pt >= x0) & (pt <= x1)
                if np.any(keep):
                    pt = pt[keep]
                    pz_k = pz[keep]
                    patt_k = patt[keep] if patt.size == pidx.size else np.zeros_like(pz_k, dtype=bool)
                    ax6.scatter(pt[~patt_k], pz_k[~patt_k], s=16, alpha=0.7, label='kept', color='#4c72b0')
                    if np.any(patt_k):
                        ax6.scatter(pt[patt_k], pz_k[patt_k], s=22, alpha=0.9, label='attenuated', color='#d55e00')
                else:
                    ax6.text(0.5, 0.5, 'No detected events in window', ha='center', va='center', transform=ax6.transAxes)
                ax6.axhline(cutoff, color='k', lw=_get_linewidth(1.0), ls='--', alpha=0.8)
            else:
                ax6.text(0.5, 0.5, 'Event PCA diagnostics unavailable', ha='center', va='center', transform=ax6.transAxes)
                ax6.axhline(cutoff, color='k', lw=_get_linewidth(1.0), ls='--', alpha=0.8)
            ax6.set_title('Per-cluster event PC1 rejection', fontsize=_scale_font(10), pad=3)
            ax6.set_xlabel('Time (ms)')
            ax6.set_ylabel('z-score')
            ax6.set_xlim(x0, x1)
            try:
                ax6.legend(frameon=False, fontsize=8)
            except Exception:
                pass

            txt = (
                f"wavelet={meta.get('wavelet', 'cmor')}, clusters={int(meta.get('n_clusters', 1))}, "
                f"PCA elbow={int(meta.get('cluster_pca_elbow_components', 0))}, "
                f"silhouette={float(meta.get('silhouette', np.nan)):.3f}, "
                f"event attenuated={int(meta.get('event_refined_count', 0))}"
            )
            cwarn = meta.get('cluster_warning', None)
            if cwarn:
                txt += f" | cluster_warning={cwarn}"
            txt += f" | diagnosis: {self._denoise_setting_diagnosis(cfg, meta)}"
            self.lbl_info.setText(txt)
        else:
            ax2.text(0.5, 0.5, 'Denoise failed', ha='center', va='center', transform=ax2.transAxes)
            ax3.text(0.5, 0.5, str(meta.get('error', 'unknown')) if isinstance(meta, dict) else 'unknown', ha='center', va='center', transform=ax3.transAxes)
            ax5.text(0.5, 0.5, 'No cluster diagnostics', ha='center', va='center', transform=ax5.transAxes)
            ax6.text(0.5, 0.5, 'No PCA event diagnostics', ha='center', va='center', transform=ax6.transAxes)
            self.lbl_info.setText('Denoise preview failed. Check settings/dependencies.')

        for a in [ax1_raw, ax1, ax2, ax3, ax4, ax5, ax6]:
            try:
                a.grid(False)
                a.tick_params(axis='both', labelsize=_scale_font(8))
                a.spines['top'].set_visible(False)
                a.spines['right'].set_visible(False)
            except Exception:
                pass
        self._last_meta = meta
        self.fig.tight_layout(pad=1.2)
        self.canvas.draw()

    def _get_main_center_time(self, t0, t1):
        try:
            if self.parent_win is not None and hasattr(self.parent_win, 'slider_time'):
                center_pct = float(self.parent_win.slider_time.value()) / 1000.0
                return float(t0 + center_pct * (t1 - t0))
        except Exception:
            pass
        return float(0.5 * (t0 + t1))

    def show_tips(self):
        tips = (
            '<b>Adaptive wavelet denoising tips</b><br><br>'
            '<b>What this method does</b><br>'
            'The trace is transformed with a complex Morlet wavelet, normalized per frequency, grouped into Ward frequency clusters after PCA elbow selection, thresholded per cluster, reconstructed per cluster, and then integrated back into one denoised trace.<br><br>'
            '<b>Good starting point</b><br>'
            'For your AOD voltage traces with 500-1000 Hz shot noise, start with 3-1000 Hz, 72 frequency bins, max clusters = 20, threshold sigma = 1.5, attenuation factor = 0.25, and moving cycles = 1.0. The max frequency is automatically capped below Nyquist if the sampling rate is lower. Keep event refinement ON when isolated high-frequency events remain.<br><br>'
            '<b>How to read the preview</b><br>'
            '- <i>Input vs denoised trace</i>: real spikes and slow events should keep their timing and shape; high-frequency noise should shrink.<br>'
            '- <i>Complex Morlet power</i>: bright vertical bands are transient events; persistent horizontal bands often indicate frequency-specific noise.<br>'
            '- <i>Attenuation multiplier</i>: 1 means untouched; lower values mark frames attenuated by cluster thresholds or event-PC rejection.<br>'
            '- <i>Ward frequency clusters</i>: nearby frequencies with similar temporal behavior should group together. Too many fragmented clusters can make masks unstable.<br>'
            '- <i>Cluster threshold gates</i>: signal above dashed threshold is preserved; below-threshold frames are attenuated for that cluster.<br>'
            '- <i>Event PC1 rejection</i>: events below the cutoff are treated as atypical/noisy for their cluster and attenuated.<br><br>'
            '<b>Tuning advice</b><br>'
            '- If spikes are flattened or CS shoulders shrink, increase attenuation factor toward 0.5-0.8, increase threshold sigma toward 2.0-2.5, or reduce max frequency to 700-800 Hz.<br>'
            '- If 500-1000 Hz shot noise remains, lower attenuation factor toward 0.1-0.25, reduce threshold sigma toward 1.0-1.5, increase frequency bins to 96, or keep max frequency near 1000 Hz when the sampling rate allows it.<br>'
            '- If slow depolarizations are distorted, raise min frequency from 3 Hz only cautiously; usually adjust threshold/attenuation before changing min frequency.<br>'
            '- If cluster maps look fragmented, reduce frequency bins or max clusters. If broad high-frequency noise is mixed with spikes, increase frequency bins or max clusters.<br>'
            '- If preview is slow, reduce frequency bins first, then reduce max timepoints for clustering. These speed changes affect clustering detail but not the basic detection settings.'
        )
        QMessageBox.information(self, 'Denoising Tips', tips)

    def _toggle_advanced(self, checked):
        show = bool(checked)
        for g in getattr(self, '_advanced_groups', []):
            try:
                g.setVisible(show)
            except Exception:
                pass

    def save_and_accept(self):
        if self.parent_win is None:
            self.accept()
            return
        cfg = self._cfg_from_controls()
        m = self.parent_win.params
        m['DENOISE_PREVIEW_WINDOW_MS'] = float(self.spin_preview_window.value())
        m['DENOISE_F_MIN_HZ'] = float(cfg['f_min_hz'])
        m['DENOISE_F_MAX_HZ'] = float(cfg['f_max_hz'])
        m['DENOISE_N_FREQS'] = int(cfg['n_freqs'])
        m['DENOISE_MIN_CLUSTERS'] = int(cfg['min_clusters'])
        m['DENOISE_MAX_CLUSTERS'] = int(cfg['max_clusters'])
        m['DENOISE_MAX_PCA_COMPONENTS'] = int(cfg['max_pca_components'])
        m['DENOISE_THRESHOLD_SIGMA'] = float(cfg['threshold_sigma'])
        m['DENOISE_ATTENUATION_MIN'] = float(cfg['attenuation_min'])
        m['DENOISE_SOFT_THRESHOLD'] = bool(cfg['soft_threshold'])
        m['DENOISE_MOVING_CYCLES'] = float(cfg['moving_cycles'])
        m['DENOISE_MAX_TIMEPOINTS_FOR_CLUSTERING'] = int(cfg['max_timepoints_for_clustering'])
        m['DENOISE_EVENT_REFINE_ENABLED'] = bool(cfg['event_refine_enabled'])
        m['DENOISE_EVENT_REFINE_WINDOW_MS'] = float(cfg['event_refine_window_ms'])
        m['DENOISE_EVENT_REFINE_SIGMA'] = float(cfg['event_refine_sigma'])
        m['DENOISE_EVENT_REFINE_PC1_Z_CUTOFF'] = float(cfg['event_refine_pc1_z_cutoff'])
        m['DENOISE_EVENT_REFINE_ATTENUATION'] = float(cfg['event_refine_attenuation'])
        try:
            self.parent_win._denoise_cache.clear()
        except Exception:
            pass
        self.accept()


class ColorSchemeDialog(QtWidgets.QDialog):
    """Dialog for selecting color scheme for plots"""
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle('Color Scheme Settings')
        self.resize(*_scaled_size(400, 300))
        
        self.color_schemes = {
            'Default': {
                'raw': '#333333',
                'baseline': '#FFC20A',
                'cs_trace': '#009E73',
                'ss_trace': '#D55E00',
                'cs_thresh': '#56B4E9',
                'ss_thresh': '#CC79A7'
            },
            'Dark': {
                'raw': '#CCCCCC',
                'baseline': '#FFD700',
                'cs_trace': '#00FF41',
                'ss_trace': '#FF6B35',
                'cs_thresh': '#00D4FF',
                'ss_thresh': '#FF1493'
            },
            'Light': {
                'raw': '#000000',
                'baseline': '#FF8C00',
                'cs_trace': '#228B22',
                'ss_trace': '#DC143C',
                'cs_thresh': '#4169E1',
                'ss_thresh': '#8B008B'
            },
            'Colorblind-friendly': {
                'raw': '#000000',
                'baseline': '#FF7F00',
                'cs_trace': '#0173B2',
                'ss_trace': '#DE8F05',
                'cs_thresh': '#CC78BC',
                'ss_thresh': '#CA9161'
            }
        }
        
        layout = QtWidgets.QVBoxLayout()
        
        label = QtWidgets.QLabel('Select Color Scheme:')
        layout.addWidget(label)
        
        self.combo = QtWidgets.QComboBox()
        self.combo.addItems(self.color_schemes.keys())
        layout.addWidget(self.combo)
        
        # Preview and customize area
        preview_group = QtWidgets.QGroupBox('Color Preview / Customize')
        preview_layout = QtWidgets.QGridLayout()
        self.color_labels = {}
        self.color_buttons = {}
        color_names = ['raw', 'baseline', 'cs_trace', 'ss_trace', 'cs_thresh', 'ss_thresh']
        color_display = ['Raw', 'Baseline', 'CS Trace', 'SS Trace', 'CS Threshold', 'SS Threshold']

        for idx, (color_key, color_display_name) in enumerate(zip(color_names, color_display)):
            preview_layout.addWidget(QtWidgets.QLabel(color_display_name), idx, 0)
            self.color_labels[color_key] = QtWidgets.QLabel('   ')
            self.color_labels[color_key].setFixedHeight(22)
            preview_layout.addWidget(self.color_labels[color_key], idx, 1)
            btn = QtWidgets.QPushButton('Pick')
            btn.clicked.connect(self._make_pick_handler(color_key))
            preview_layout.addWidget(btn, idx, 2)
            self.color_buttons[color_key] = btn

        preview_group.setLayout(preview_layout)
        layout.addWidget(preview_group)

        # Buttons: OK / Cancel
        btns_h = QtWidgets.QHBoxLayout()
        btn_ok = QtWidgets.QPushButton('OK')
        btn_cancel = QtWidgets.QPushButton('Cancel')
        btn_ok.clicked.connect(self.accept)
        btn_cancel.clicked.connect(self.reject)
        btns_h.addStretch(1); btns_h.addWidget(btn_ok); btns_h.addWidget(btn_cancel)
        layout.addLayout(btns_h)

        self.setLayout(layout)
        self.combo.currentTextChanged.connect(self.update_preview)
        self.update_preview()

    def _make_pick_handler(self, key):
        def handler():
            cur = self.color_labels[key].property('color_hex') or self.color_schemes[self.combo.currentText()].get(key, '#ffffff')
            col = QColorDialog.getColor(QColor(cur), self, f'Pick color for {key}')
            if col.isValid():
                hexc = col.name()
                self.color_labels[key].setStyleSheet(f'background-color: {hexc};')
                self.color_labels[key].setProperty('color_hex', hexc)
        return handler
    
    def update_preview(self):
        scheme = self.color_schemes[self.combo.currentText()]
        for color_key, label in self.color_labels.items():
            color = scheme.get(color_key, '#FFFFFF')
            label.setStyleSheet(f'background-color: {color};')
            label.setProperty('color_hex', color)
    
    def get_scheme(self):
        # return current edited scheme
        scheme = dict(self.color_schemes[self.combo.currentText()])
        for k, lbl in self.color_labels.items():
            hexc = lbl.property('color_hex') if lbl.property('color_hex') is not None else scheme.get(k)
            scheme[k] = hexc
        return scheme


def main():
    try:
        policy = Qt.HighDpiScaleFactorRoundingPolicy.PassThrough
        QtWidgets.QApplication.setHighDpiScaleFactorRoundingPolicy(policy)
    except Exception:
        pass
    app = QtWidgets.QApplication(sys.argv)
    try:
        s = _get_screen_scale()
        if s > 1.0 and sys.platform != 'darwin':
            f = app.font()
            ps = float(f.pointSizeF()) if f.pointSizeF() > 0 else float(f.pointSize())
            if ps > 0:
                f.setPointSizeF(ps * (1.0 + 0.12 * max(0.0, s - 1.0)))
                app.setFont(f)
    except Exception:
        pass
    w = MainWindow()
    w.show()
    sys.exit(app.exec())


if __name__ == '__main__':
    main()
