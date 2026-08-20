import ast
import copy
import hashlib
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
GUI_PATH = REPO_ROOT / 'src' / 'spike_detector' / 'gui.py'
GUI_SOURCE = GUI_PATH.read_text(encoding='utf-8')
GUI_TREE = ast.parse(GUI_SOURCE, filename=str(GUI_PATH))


SHARED_PROCESSING_NAMES = {
    'estimate_noise_mad',
    'detrend_trace',
    'butter_bandpass',
    'apply_filter',
    'apply_frame_processing',
    '_resample_template_to_fs',
    '_resample_to_length',
    '_resample_trace_to_fs',
    '_orient_template_peak_positive',
    '_build_template_distribution',
    '_llr_probability_vector',
    '_compute_llr_from_template_bank',
    '_kmeans_points',
    '_build_parallel_template_banks',
    '_filter_peaks_by_reference',
    '_filter_peaks_min_fwhm',
    'process_cell_template_matching',
    'process_cell_simple',
    'get_interpolated_wave',
    'get_wave_stats',
    '_select_event_bank',
    'compute_event_snrs',
}


def _contract_namespace():
    selected_names = {
        '_DETECTION_CONTROL_BINDINGS',
        '_coerce_control_value',
        '_sync_control_bindings_to_params',
        '_apply_params_to_control_bindings',
        '_validated_time_axis_ms',
        '_validated_peak_indices',
        '_result_channel_attempted',
        '_result_channel_not_run_message',
        '_effective_detection_params',
        '_freeze_template_store',
        '_template_store_provenance',
        '_template_bank_object_array',
        '_session_has_complete_detection_results',
        '_invalidate_detection_session',
        '_instantaneous_rates_hz',
        '_show_preview_error_status',
        '_clear_preview_error_status',
        '_new_staging_path',
        '_atomic_publish_files',
        '_write_atomic_npz_and_json',
    }
    selected_nodes = []
    for node in GUI_TREE.body:
        if isinstance(node, ast.Assign):
            target_names = {
                target.id for target in node.targets if isinstance(target, ast.Name)
            }
            if target_names & selected_names:
                selected_nodes.append(node)
        elif isinstance(node, ast.FunctionDef) and node.name in selected_names:
            selected_nodes.append(node)
    module = ast.fix_missing_locations(ast.Module(body=selected_nodes, type_ignores=[]))
    namespace = {
        'json': json,
        'copy': copy,
        'hashlib': hashlib,
        'np': np,
        'os': os,
        'tempfile': tempfile,
    }
    exec(compile(module, str(GUI_PATH), 'exec'), namespace)
    return namespace


class _FakeControl:
    def __init__(self, value=None):
        self.current_value = value
        self.signals_blocked = False

    def value(self):
        return self.current_value

    def currentText(self):
        return self.current_value

    def isChecked(self):
        return self.current_value

    def setValue(self, value):
        self.current_value = value

    def setCurrentText(self, value):
        self.current_value = value

    def setChecked(self, value):
        self.current_value = value

    def blockSignals(self, blocked):
        previous = self.signals_blocked
        self.signals_blocked = bool(blocked)
        return previous


class GuiContractsTest(unittest.TestCase):
    def test_gui_does_not_redefine_shared_processing_helpers(self):
        module_definitions = {
            node.name for node in GUI_TREE.body if isinstance(node, ast.FunctionDef)
        }
        self.assertFalse(module_definitions & SHARED_PROCESSING_NAMES)

        processing_imports = [
            node
            for node in GUI_TREE.body
            if isinstance(node, ast.ImportFrom)
            and node.level == 1
            and node.module == 'utils.processing'
        ]
        self.assertEqual(len(processing_imports), 1)
        imported_names = {alias.name for alias in processing_imports[0].names}
        required = {
            'apply_filter',
            'apply_frame_processing',
            'compute_event_snrs',
            'process_cell_simple',
            'process_cell_template_matching',
        }
        self.assertTrue(required <= imported_names)

    def test_all_gui_snr_calls_use_shared_trace_override_and_fail_closed(self):
        snr_calls = [
            node
            for node in ast.walk(GUI_TREE)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == 'compute_event_snrs'
        ]
        self.assertGreater(len(snr_calls), 0)
        for call in snr_calls:
            self.assertIn('trace_override', {kw.arg for kw in call.keywords})

        self.assertNotIn(
            "except Exception:\n                                        cs_snr_i = np.array([], dtype=float)",
            GUI_SOURCE,
        )
        self.assertNotIn(
            "except Exception:\n                                        ss_snr_i = np.array([], dtype=float)",
            GUI_SOURCE,
        )
        self.assertIn("raise RuntimeError(f'Failed to build detection export", GUI_SOURCE)

    def test_peak_indices_are_validated_before_real_time_axis_lookup(self):
        namespace = _contract_namespace()
        validate_axis = namespace['_validated_time_axis_ms']
        validate_peaks = namespace['_validated_peak_indices']

        time_ms = validate_axis([125.0, 125.8, 126.7, 127.9], 4)
        indices = validate_peaks([0, 2, 3], len(time_ms), 'SS')
        np.testing.assert_array_equal(time_ms[indices], [125.0, 126.7, 127.9])

        with self.assertRaisesRegex(ValueError, 'must be integers'):
            validate_peaks([1.5], len(time_ms), 'CS')
        with self.assertRaisesRegex(IndexError, 'out of bounds'):
            validate_peaks([-1, 4], len(time_ms), 'CS')
        with self.assertRaisesRegex(ValueError, 'non-finite'):
            validate_peaks([np.nan], len(time_ms), 'SS')
        with self.assertRaisesRegex(ValueError, 'raw_data has 3'):
            validate_axis(time_ms, 3)

        self.assertIn('time_axis_ms[cs_peak_indices]', GUI_SOURCE)
        self.assertIn('time_axis_ms[ss_peak_indices]', GUI_SOURCE)
        self.assertIn('cs_times = t[cs_indices]', GUI_SOURCE)
        self.assertIn('ss_times = t[ss_indices]', GUI_SOURCE)
        self.assertNotIn("(res['cs_peaks'] / fs) * 1000.0", GUI_SOURCE)
        self.assertNotIn("(res['ss_peaks'] / fs) * 1000.0", GUI_SOURCE)
        self.assertNotIn("(det['cs_peaks'] / fs) * 1000.0", GUI_SOURCE)
        self.assertNotIn("(det['ss_peaks'] / fs) * 1000.0", GUI_SOURCE)

    def test_failed_sessions_and_unrun_channels_are_not_treated_as_zero_events(self):
        namespace = _contract_namespace()
        has_complete_results = namespace['_session_has_complete_detection_results']
        invalidate = namespace['_invalidate_detection_session']
        channel_attempted = namespace['_result_channel_attempted']

        complete = {
            'detection_run_ok': True,
            'results': [{'cs_peaks': np.array([], dtype=int)}],
        }
        self.assertTrue(has_complete_results(complete))
        self.assertTrue(channel_attempted(complete['results'][0], 'CS'))

        partial = {
            'detection_run_ok': False,
            'results': [{'cs_peaks': np.array([3], dtype=int)}, None],
            'spike_times_cs': [np.array([125.0]), np.array([])],
        }
        self.assertFalse(has_complete_results(partial))
        invalidate(partial, 'cell 2 failed')
        self.assertEqual(partial['results'], [])
        self.assertEqual(partial['spike_times_cs'], [])
        self.assertEqual(partial['detection_run_error'], 'cell 2 failed')

        missing_ss = {
            'ss_detection_attempted': False,
            'ss_detection_status': 'not_attempted_missing_template',
            'ss_peaks': np.array([], dtype=int),
        }
        self.assertFalse(channel_attempted(missing_ss, 'SS'))
        not_run_message = namespace['_result_channel_not_run_message']
        self.assertEqual(
            not_run_message(missing_ss, 'SS'),
            'SS not run: template missing',
        )
        self.assertIsNone(
            not_run_message({'ss_detection_attempted': True}, 'SS')
        )
        self.assertIn("if _result_channel_attempted(res, 'SS')", GUI_SOURCE)
        self.assertIn('if not _result_channel_attempted(res, spike_type)', GUI_SOURCE)
        self.assertIn("txt_lines.append('Rate: N/A')", GUI_SOURCE)

    def test_invalid_filter_preview_is_visible_and_does_not_relabel_raw_as_filtered(self):
        self.assertIn('CS filter unavailable:', GUI_SOURCE)
        self.assertIn('SS filter unavailable:', GUI_SOURCE)
        self.assertIn('_show_preview_error_status(self, message)', GUI_SOURCE)

    def test_detection_control_bindings_round_trip_orders_and_parallel(self):
        namespace = _contract_namespace()
        bindings = namespace['_DETECTION_CONTROL_BINDINGS']
        apply_params = namespace['_apply_params_to_control_bindings']
        sync_params = namespace['_sync_control_bindings_to_params']

        owner = type('FakeOwner', (), {})()
        loaded = {}
        for index, (key, attr, _, _, value_type) in enumerate(bindings):
            setattr(owner, attr, _FakeControl(False if value_type == 'bool' else 0))
            if value_type == 'bool':
                loaded[key] = True
            elif value_type == 'int':
                loaded[key] = 7 if key == 'CS_FILTER_ORDER' else 6
            elif value_type == 'float':
                loaded[key] = 10.5 + index
            else:
                loaded[key] = f'loaded-{index}'

        loaded['CS_FILTER_ORDER'] = 7
        loaded['SS_FILTER_ORDER'] = 5
        loaded['TEMPLATE_PARALLEL'] = True
        apply_params(owner, loaded)

        round_tripped = {}
        sync_params(owner, round_tripped)
        self.assertEqual(round_tripped['CS_FILTER_ORDER'], 7)
        self.assertEqual(round_tripped['SS_FILTER_ORDER'], 5)
        self.assertIs(round_tripped['TEMPLATE_PARALLEL'], True)
        for _, attr, _, _, _ in bindings:
            self.assertFalse(getattr(owner, attr).signals_blocked)

    def test_detection_attempt_and_status_arrays_are_exported_without_pickle(self):
        payload_calls = [
            node
            for node in ast.walk(GUI_TREE)
            if isinstance(node, ast.Assign)
            and any(
                isinstance(target, ast.Name) and target.id == 'npz_payload'
                for target in node.targets
            )
            and isinstance(node.value, ast.Call)
            and isinstance(node.value.func, ast.Name)
            and node.value.func.id == 'dict'
        ]
        self.assertEqual(len(payload_calls), 1)
        result_save_keywords = {
            kw.arg: kw.value
            for kw in payload_calls[0].value.keywords
            if kw.arg is not None
        }
        self.assertIsNotNone(result_save_keywords)

        for key in (
            'cs_detection_attempted',
            'ss_detection_attempted',
            'cs_detection_status',
            'ss_detection_status',
            'source_time_unit',
            'source_time_unit_source',
            'time_provenance_json',
            'trace_imputation_json',
            'template_cs_bank',
            'template_ss_bank',
            'template_cs_fs',
            'template_ss_fs',
            'template_provenance_json',
        ):
            self.assertIn(key, result_save_keywords)

        for key in ('cs_detection_status', 'ss_detection_status'):
            value = result_save_keywords[key]
            self.assertIsInstance(value, ast.Call)
            dtype_keywords = {kw.arg: kw.value for kw in value.keywords}
            self.assertIsInstance(dtype_keywords.get('dtype'), ast.Name)
            self.assertEqual(dtype_keywords['dtype'].id, 'str')

    def test_denoise_and_session_save_failures_are_user_visible(self):
        self.assertIn("if not bool(denoise_meta.get('ok', False))", GUI_SOURCE)
        self.assertIn('Denoising was enabled but failed for cell', GUI_SOURCE)
        self.assertIn("session_failures.append((sname, str(e)))", GUI_SOURCE)
        self.assertIn("'Detection completed with failures'", GUI_SOURCE)
        self.assertNotIn('print(f"Failed to save detection results', GUI_SOURCE)
        self.assertNotIn('print(f"Detection failed for session', GUI_SOURCE)
        self.assertIn("'Skipped invalid session files'", GUI_SOURCE)
        self.assertIn('self._last_session_load_failures = list(invalid_sessions)', GUI_SOURCE)

    def test_atomic_result_pair_preserves_existing_files_if_sidecar_write_fails(self):
        namespace = _contract_namespace()
        atomic_write = namespace['_write_atomic_npz_and_json']

        with tempfile.TemporaryDirectory() as temp_dir:
            npz_target = Path(temp_dir) / 'result.npz'
            json_target = Path(temp_dir) / 'result_settings.json'
            npz_target.write_bytes(b'previous-npz')
            json_target.write_text('previous-json', encoding='utf-8')

            with mock.patch.object(
                namespace['json'],
                'dump',
                side_effect=RuntimeError('sidecar failed'),
            ):
                with self.assertRaisesRegex(RuntimeError, 'sidecar failed'):
                    atomic_write(
                        npz_target,
                        json_target,
                        {'values': np.arange(4)},
                        {'version': 'new'},
                    )

            self.assertEqual(npz_target.read_bytes(), b'previous-npz')
            self.assertEqual(json_target.read_text(encoding='utf-8'), 'previous-json')
            self.assertFalse(any('.staging-' in path.name for path in Path(temp_dir).iterdir()))

    def test_atomic_group_publication_rolls_back_if_second_replace_fails(self):
        namespace = _contract_namespace()
        publish = namespace['_atomic_publish_files']

        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            first_target = root / 'first.txt'
            second_target = root / 'second.txt'
            first_staged = root / 'first.staged'
            second_staged = root / 'second.staged'
            first_target.write_text('old-first', encoding='utf-8')
            second_target.write_text('old-second', encoding='utf-8')
            first_staged.write_text('new-first', encoding='utf-8')
            second_staged.write_text('new-second', encoding='utf-8')
            original_replace = namespace['os'].replace

            def fail_second_publish(source, destination):
                if os.fspath(source) == os.fspath(second_staged):
                    raise OSError('second publish failed')
                return original_replace(source, destination)

            with mock.patch.object(namespace['os'], 'replace', side_effect=fail_second_publish):
                with self.assertRaisesRegex(OSError, 'second publish failed'):
                    publish(
                        [
                            (first_staged, first_target),
                            (second_staged, second_target),
                        ]
                    )

            self.assertEqual(first_target.read_text(encoding='utf-8'), 'old-first')
            self.assertEqual(second_target.read_text(encoding='utf-8'), 'old-second')

    def test_live_preview_uses_the_same_detection_parameters_and_fails_closed(self):
        slider_class = next(
            node
            for node in GUI_TREE.body
            if isinstance(node, ast.ClassDef) and node.name == 'SliderViewerDialog'
        )
        update_method = next(
            node
            for node in slider_class.body
            if isinstance(node, ast.FunctionDef) and node.name == 'update_plot'
        )
        detector_calls = [
            node
            for node in ast.walk(update_method)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == 'process_cell_simple'
        ]
        self.assertEqual(len(detector_calls), 1)
        keywords = {kw.arg for kw in detector_calls[0].keywords}
        self.assertTrue({'initial_blank_ms', 'cs_order', 'ss_order'} <= keywords)
        self.assertIn('Denoising preview unavailable:', GUI_SOURCE)
        self.assertGreaterEqual(
            GUI_SOURCE.count("not bool(denoise_meta.get('ok', False))"),
            3,
        )

    def test_auto_open_considers_only_sessions_completed_by_the_current_run(self):
        self.assertIn("self._last_detection_completed_sessions = []", GUI_SOURCE)
        self.assertIn("self._last_detection_completed_sessions.append(sname)", GUI_SOURCE)
        self.assertGreaterEqual(
            GUI_SOURCE.count("completed_names = set(getattr(self, '_last_detection_completed_sessions', []))"),
            2,
        )

    def test_forced_two_step_run_saves_the_effective_detection_mode(self):
        namespace = _contract_namespace()
        effective_params = namespace['_effective_detection_params']
        live_params = {'DETECTION_METHOD': 'Threshold', 'CS_THRESHOLD_SIGMA': 6.0}

        frozen = effective_params(live_params, 'Template Matching', True)

        self.assertEqual(live_params['DETECTION_METHOD'], 'Threshold')
        self.assertEqual(frozen['DETECTION_METHOD'], 'Template Matching')
        self.assertIs(frozen['TWO_STEP_ENABLED'], True)
        self.assertIn("'params': dict(effective_params)", GUI_SOURCE)
        self.assertIn('detection_params_json=json.dumps(effective_params)', GUI_SOURCE)
        self.assertIn("settings_snapshot['params'] = dict(effective_params)", GUI_SOURCE)
        self.assertIn("settings_snapshot['run_mode']", GUI_SOURCE)

    def test_template_inputs_are_frozen_hashed_and_embedded(self):
        namespace = _contract_namespace()
        freeze = namespace['_freeze_template_store']
        provenance = namespace['_template_store_provenance']
        object_bank = namespace['_template_bank_object_array']

        original_wave = np.array([0.0, 1.0, 0.0])
        original = {
            'cs_templates': [original_wave],
            'ss_templates': [],
            'fs_cs': [5000.0],
            'fs_ss': [],
            'cs_sources': ['/data/templates/cs_reference.npz'],
            'ss_sources': [],
        }
        frozen = freeze(original)
        original_wave[1] = 99.0
        np.testing.assert_array_equal(frozen['cs_templates'][0], [0.0, 1.0, 0.0])

        details = provenance(frozen)
        self.assertEqual(details['CS']['count'], 1)
        self.assertEqual(details['CS']['templates'][0]['fs_hz'], 5000.0)
        self.assertEqual(
            details['CS']['templates'][0]['waveform_sha256'],
            hashlib.sha256(np.asarray([0.0, 1.0, 0.0], dtype='<f8').tobytes()).hexdigest(),
        )
        self.assertEqual(details['CS']['sources'][0]['basename'], 'cs_reference.npz')
        self.assertNotIn('path', details['CS']['sources'][0])

        embedded = object_bank(frozen['cs_templates'])
        self.assertEqual(embedded.shape, (1,))
        np.testing.assert_array_equal(embedded[0], frozen['cs_templates'][0])
        self.assertIn("'template_provenance': copy.deepcopy(run_template_provenance)", GUI_SOURCE)

    def test_detection_run_is_non_reentrant_and_uses_frozen_inputs(self):
        self.assertIn("if getattr(self, '_detection_running', False):", GUI_SOURCE)
        self.assertIn('self._detection_running = True', GUI_SOURCE)
        self.assertIn('self._detection_running = False', GUI_SOURCE)
        self.assertIn('run_master_folder = str(', GUI_SOURCE)
        self.assertIn('run_loaded_sessions = {', GUI_SOURCE)
        self.assertIn("detect_cs=cs_template_attempted", GUI_SOURCE)
        self.assertIn("detect_ss=ss_template_attempted", GUI_SOURCE)
        self.assertIn("data['detection_run_context']", GUI_SOURCE)

    def test_viewers_and_template_export_reuse_saved_run_context(self):
        self.assertIn("run_context = self.data.get('detection_run_context', {})", GUI_SOURCE)
        self.assertIn("self.data.get('processed_raw_data'", GUI_SOURCE)
        self.assertIn("self.data.get('baseline_traces'", GUI_SOURCE)
        self.assertIn("float(res.get('cs_threshold_used', np.nan))", GUI_SOURCE)
        self.assertIn("float(res.get('ss_threshold_used', np.nan))", GUI_SOURCE)
        self.assertIn("parent._get_waveform_source_trace_for_stats(", GUI_SOURCE)

    def test_slider_preview_reports_detector_errors_instead_of_raising(self):
        self.assertIn('Detection preview unavailable:', GUI_SOURCE)
        slider_class = next(
            node
            for node in GUI_TREE.body
            if isinstance(node, ast.ClassDef) and node.name == 'SliderViewerDialog'
        )
        update_method = next(
            node
            for node in slider_class.body
            if isinstance(node, ast.FunctionDef) and node.name == 'update_plot'
        )
        detector_try_blocks = [
            node
            for node in ast.walk(update_method)
            if isinstance(node, ast.Try)
            and any(
                isinstance(call, ast.Call)
                and isinstance(call.func, ast.Name)
                and call.func.id == 'process_cell_simple'
                for statement in node.body
                for call in ast.walk(statement)
            )
        ]
        self.assertEqual(len(detector_try_blocks), 1)

    def test_missing_template_completion_summary_is_not_reported_as_nan_rate(self):
        self.assertIn("Overall CS: Not run (template missing)", GUI_SOURCE)
        self.assertIn("Overall SS: Not run (template missing)", GUI_SOURCE)

    def test_instantaneous_rates_use_recorded_timestamps(self):
        namespace = _contract_namespace()
        instantaneous_rates = namespace['_instantaneous_rates_hz']

        jittered_time_ms = np.array([0.0, 1.0, 2.04, 3.04, 4.04])
        jittered = instantaneous_rates([1, 2], jittered_time_ms, 'SS')
        np.testing.assert_allclose(jittered, [1000.0 / 1.04])

        uniform = instantaneous_rates([1, 2, 4], np.arange(6, dtype=float), 'CS')
        np.testing.assert_allclose(uniform, [1000.0, 500.0])
        self.assertNotIn("* (1000.0 / float(fs))", GUI_SOURCE)

    def test_reset_refreshes_denoise_state_after_blocked_control_updates(self):
        reset_method = next(
            node
            for node in ast.walk(GUI_TREE)
            if isinstance(node, ast.FunctionDef) and node.name == 'reset_app'
        )
        calls = [
            node.func.attr
            for node in ast.walk(reset_method)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr in {
                '_apply_detection_params_to_controls',
                '_sync_detection_controls_to_params',
                'on_denoise_toggle',
            }
        ]
        self.assertIn('on_denoise_toggle', calls)

    def test_preview_error_status_restores_the_status_it_replaced(self):
        namespace = _contract_namespace()
        show_error = namespace['_show_preview_error_status']
        clear_error = namespace['_clear_preview_error_status']

        class FakeStatusBar:
            def __init__(self):
                self.message = 'Master folder: /data'

            def currentMessage(self):
                return self.message

            def showMessage(self, message):
                self.message = str(message)

            def clearMessage(self):
                self.message = ''

        status_bar = FakeStatusBar()
        owner = type('FakeOwner', (), {'statusBar': lambda self: status_bar})()
        show_error(owner, 'CS filter unavailable: cutoff above Nyquist')
        self.assertEqual(status_bar.message, 'CS filter unavailable: cutoff above Nyquist')
        clear_error(owner)
        self.assertEqual(status_bar.message, 'Master folder: /data')


if __name__ == '__main__':
    unittest.main()
