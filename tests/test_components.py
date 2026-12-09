"""MAD protocol regression tests; no sibling checkout or missing APIs needed."""
import json
from pathlib import Path
import unittest

import numpy as np
import pandas as pd
import torch
from scipy.signal import butter, buttord
from sleepwalker.datasets.Basedataset import batch_collate, prepare_tensor_sample

from mad import MAD
from mad.evaluation import evaluate_mad, select_mad_thresholds, stitch_mad_predictions
from mad.preprocessing import prepare_mad_recording
from mad.targets import prepare_mad_events, prepare_mad_target

FIXTURES = Path(__file__).parent / 'fixtures'


class ModelTests(unittest.TestCase):
    def test_heads_checkpoint_roundtrip_and_batch_independence(self):
        torch.set_num_threads(1)
        torch.manual_seed(17)
        model = MAD(ts_len=256).eval()
        clone = MAD(ts_len=256).eval()
        clone.load_state_dict(model.state_dict(), strict=True)
        x = torch.randn(2, 256, 4)
        with torch.inference_mode():
            outputs, restored, alone = model(x), clone(x), model(x[:1])
        self.assertEqual(list(outputs), ['arousal', 'wake'])
        for task in outputs:
            self.assertEqual(outputs[task].shape, (2, 2, 2))
            torch.testing.assert_close(outputs[task], restored[task], rtol=0, atol=0)
            torch.testing.assert_close(outputs[task][:1], alone[task], rtol=1e-5, atol=1e-6)
        model.train()
        loss = sum(value.square().mean() for value in model(x).values())
        loss.backward()
        self.assertTrue(all(parameter.grad is not None and torch.isfinite(parameter.grad).all() for parameter in model.parameters()))

    def test_invalid_input(self):
        with self.assertRaises(ValueError):
            MAD(sampling_frequency=100)
        with self.assertRaises(ValueError):
            MAD(ts_len=129)
        with self.assertRaises(ValueError):
            MAD(ts_len=128)(torch.zeros(1, 128, 5))


class TargetTests(unittest.TestCase):
    def test_reference_targets_and_events(self):
        labels = pd.read_pickle(FIXTURES / 'labels.pkl')
        expected = np.load(FIXTURES / 'targets.npz')
        result = prepare_mad_target(labels, labels)
        for name, value in result.items():
            np.testing.assert_array_equal(value.numpy(), expected[name])
        events = pd.read_pickle(FIXTURES / 'events.pkl')
        original = events.copy(deep=True)
        primary, alternate = prepare_mad_events(events, events)
        pd.testing.assert_frame_equal(primary, pd.read_pickle(FIXTURES / 'prepared_events.pkl'))
        pd.testing.assert_frame_equal(primary, alternate)
        pd.testing.assert_frame_equal(events, original)
        self.assertIsNone(prepare_mad_target(None))
        self.assertIsNone(prepare_mad_events(events)[1])

    def test_sleepwalker_sample_contract(self):
        labels = pd.read_pickle(FIXTURES / 'labels.pkl')
        targets = prepare_mad_target(labels)
        data = pd.DataFrame(np.zeros((38400, 4), dtype=np.float32), columns=MAD.input_channels)
        sample = prepare_tensor_sample(data, patient='fixture', time=labels.index[0], **targets)
        batch = batch_collate([sample, sample])
        self.assertEqual(batch['data'].shape, (2, 38400, 4))
        self.assertEqual(batch['target'].shape, (2, 2, 300, 2))
        self.assertEqual(batch['target_mask'].shape, (2, 2, 300))

    def test_n1_and_grid_errors(self):
        labels = pd.DataFrame({'arousal': [1, 1], 'wake': [0, 1], 'n1': [1, 0]}, index=pd.date_range('2024', periods=2, freq='1s'))
        result = prepare_mad_target(labels)
        self.assertEqual(result['target'].argmax(-1).tolist(), [[0, 1], [0, 1]])
        self.assertTrue(result['target_mask'].all())
        shifted = labels.copy()
        shifted.index += pd.Timedelta('0.5s')
        with self.assertRaises(ValueError):
            prepare_mad_target(shifted)
        with self.assertRaises(ValueError):
            prepare_mad_target(labels, shifted)


class EvaluationTests(unittest.TestCase):
    def test_reference_stitching(self):
        frame = pd.read_pickle(FIXTURES / 'predictions.pkl')
        result = stitch_mad_predictions(frame)
        pd.testing.assert_frame_equal(result, pd.read_pickle(FIXTURES / 'stitched.pkl'))
        self.assertEqual(len(result), 300)
        self.assertEqual((result.time - result.window_start).min(), pd.Timedelta('75s'))
        self.assertEqual((result.time - result.window_start).max(), pd.Timedelta('224s'))
        with self.assertRaises(ValueError):
            stitch_mad_predictions(pd.concat([frame, frame]))
        with self.assertRaises(ValueError):
            stitch_mad_predictions(frame.drop(columns='window_start'))

    def test_threshold_objectives_and_report(self):
        # Supplied scoring dependencies are fixed test observations, not local
        # implementations of the deferred generic algorithms.
        frame = pd.read_pickle(FIXTURES / 'predictions.pkl')
        reference = pd.read_pickle(FIXTURES / 'reference.pkl')
        replay = json.loads((FIXTURES / 'event_replay.json').read_text())

        def convert(rows, *, probability_column, threshold, max_gap, min_duration):
            key = f'{probability_column}:{threshold}'
            item = replay[key]
            self.assertEqual([max_gap, min_duration], item['policy'])
            events = pd.DataFrame(item['events'], columns=['Label', 'Starttime', 'Endtime'])
            for name in ('Starttime', 'Endtime'):
                events[name] = pd.to_datetime(events[name])
            events.attrs['key'] = key
            return events

        def score(events, references):
            return replay[events.attrs['key']]['counts']

        helpers = dict(probabilities_to_events=convert, score_event_overlaps=score)
        selection = select_mad_thresholds(frame, {'v': reference}, **helpers)
        self.assertEqual(selection, json.loads((FIXTURES / 'selection.json').read_text()))
        # Every arousal candidate ties on this fixture, so the first wins.
        self.assertEqual(selection['arousal_threshold'], 0.025)
        test = frame.assign(patient='t')
        report = evaluate_mad([('v', frame, reference)], [('t', test, reference)], package_name='fixture', dataset_label='synthetic', **helpers)
        json.dumps(report, allow_nan=False)
        observed = json.loads((FIXTURES / 'selected_score.json').read_text())
        for name, value in observed['events'].items():
            self.assertEqual(report['test']['arousal_event'][name], value)
        for task, matrix in observed['matrices'].items():
            for name, value in zip(('tn', 'fp', 'fn', 'tp'), np.asarray(matrix).ravel()):
                self.assertEqual(report['test'][f'{task}_second'][name], value)
        self.assertEqual(report['thresholds']['arousal'], selection['arousal_threshold'])
        with self.assertRaises(ValueError):
            evaluate_mad([('v', frame, reference)], [('v', frame, reference)], package_name='fixture', dataset_label='synthetic', **helpers)
        with self.assertRaises(ValueError):
            select_mad_thresholds(frame, {'v': reference}, thresholds=[], **helpers)


class PreprocessingTests(unittest.TestCase):
    def test_filters_rls_parameters_and_standardization(self):
        source = np.load(FIXTURES / 'channels.npz')
        expected = np.load(FIXTURES / 'prepared.npz')
        intermediates = np.load(FIXTURES / 'rls.npz')
        calls = []

        def design(fs, passband, stopband, loss, attenuation):
            calls.append((passband, stopband, loss, attenuation))
            order, critical = buttord(passband, stopband, loss, attenuation, fs=fs)
            return butter(order, critical, btype='bandpass', fs=fs, output='sos')

        def remove(target, reference, *, n_weights, forgetting_factor):
            index = remove.calls
            np.testing.assert_allclose(target, intermediates[f'target{index}'], rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(reference, source['ecg'], rtol=1e-12, atol=1e-12)
            self.assertEqual((n_weights, forgetting_factor), (4, .995))
            remove.calls += 1
            return intermediates[f'cleaned{index}']

        remove.calls = 0
        channels = {name: (source[name], 'uV') for name in source.files}
        result = prepare_mad_recording(channels, design_butterworth_bandpass=design, remove_reference_artifact_rls=remove)
        self.assertEqual(calls, [((.5, 35), (.1, 50), 1, 20), ((10, 35), (5, 50), 1, 20)])
        self.assertEqual(list(result), list(MAD.input_channels))
        for name, (values, unit) in result.items():
            self.assertEqual(unit, 'dimensionless')
            np.testing.assert_allclose(values, expected[name], rtol=1e-12, atol=1e-12)
        remove.calls = 0
        volts = {name: (source[name] / 1e6, 'V') for name in source.files}
        converted = prepare_mad_recording(volts, design_butterworth_bandpass=design, remove_reference_artifact_rls=remove)
        for name in result:
            np.testing.assert_allclose(converted[name][0], result[name][0], rtol=1e-12, atol=1e-12)
        with self.assertRaises(ValueError):
            prepare_mad_recording({}, design_butterworth_bandpass=design, remove_reference_artifact_rls=remove)


if __name__ == '__main__':
    unittest.main()
