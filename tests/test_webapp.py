"""HTTP contracts, operator ownership, cancellation, archive fidelity and adapters.
No physical camera or serial port is opened by this suite.
"""
import argparse
import csv
import io
import json
from pathlib import Path
import queue
import subprocess
import sys
import threading
from types import SimpleNamespace
from unittest.mock import Mock, patch

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from webapp import data
from webapp.server import Controller, Settings, Command, create_app
from webapp.worker import Bridge, WebScanner, hardware, scanner_arguments, ACTIONS
from scan_plane import PlaneScanner, mosaic_selection
from survey_markers import Abort


@pytest.fixture
def client():
    with TestClient(create_app(demo_only=True)) as c:
        boot = c.get('/api/bootstrap').json()
        c.headers.update({'X-Operator-Key': boot['key'], 'X-Client-ID': 'test-operator-123456789'})
        yield c


@pytest.fixture
def synthetic(tmp_path, monkeypatch):
    monkeypatch.setattr(data, 'ROOT', tmp_path)
    p = tmp_path / 'scans' / 'test' / 'area'
    p.mkdir(parents=True)
    np.savez_compressed(p / 'area.npz', height_mm=np.array([[1.25, 2.5, np.nan], [4., 5., 6.]]),
                        confirmed=[[True, False, False], [False, False, False]],
                        votes=[[3, 2, 0], [1, 0, 0]], spread_mm=[[.03, .7, np.nan], [0., np.nan, np.nan]],
                        filled=[[False, False, False], [False, True, False]],
                        model_mm=[[1.25, 2.5, np.nan], [4., 4.8, 6.]], xy_origin=[10., -2.], cell_mm=.5)
    return p


def test_bootstrap_and_real_archives_are_offline(client):
    boot = client.get('/api/bootstrap').json()
    assert boot['demo_only']
    assert len(boot['profiles']) >= 1
    assert client.get('/api/state').json()['mode'] == 'offline'
    for kind in ('mosaic', 'area', 'scan'):
        item = next(x for x in boot['archive'] if x['kind'] == kind)
        result = client.get('/api/result', params={'id': item['id'], 'kind': kind})
        assert result.status_code == 200, result.text
        assert result.json()['id'] == item['id']
    assert client.get('/api/state').json()['telemetry'] == {}


@pytest.mark.parametrize('identifier', ['best_results/scan_test/area.npz', 'custom/deep/values.npz', 'height.npz'])
def test_height_archive_is_listed_and_served_from_any_project_folder(client, synthetic, identifier):
    saved = data.ROOT / identifier
    saved.parent.mkdir(parents=True, exist_ok=True)
    saved.write_bytes((synthetic / 'area.npz').read_bytes())
    item = next(row for row in client.get('/api/archive').json() if row['id'] == identifier)
    assert item['kind'] == 'area' and 'best' not in item
    assert item['label'] == identifier
    assert client.get('/api/result', params={'id': identifier, 'kind': 'area'}).json()['confirmed'] == 1
    assert client.get('/api/grid', params={'id': identifier}).status_code == 200
    exported = client.get('/api/file', params={'path': identifier})
    assert exported.content == saved.read_bytes()


def test_non_height_archives_in_other_folders_are_excluded(client, synthetic):
    other = data.ROOT / 'custom'
    other.mkdir()
    np.savez(other / 'calibration.npz', coefficients=[1., 2.])
    (other / 'broken.npz').write_bytes(b'broken')
    assert all(not row['id'].startswith('custom/') for row in client.get('/api/archive').json())
    for path in ('custom/calibration.npz', 'custom/broken.npz'):
        assert client.get('/api/file', params={'path': path}).status_code == 400


def test_local_3d_filter_hides_isolated_heights_without_changing_measurements(client, synthetic):
    p = synthetic / 'area.npz'
    z = np.full((14, 22), np.nan)
    z[1:12, 1:12] = 1.
    z[2, 2] = 3.
    z[7, 9:11] = 4.
    z[3, 14:17] = 1.25
    z[2, 6] = 4.
    z[9, 3:6] = [4., 1., 4.]
    confirmed = np.isfinite(z)
    confirmed[9, 3:6] = False
    ambiguous = np.zeros_like(confirmed)
    ambiguous[2, 6] = True
    filled = np.zeros_like(confirmed)
    filled[9, 5] = True
    np.savez_compressed(p, height_mm=z, confirmed=confirmed, filled=filled,
                        ambiguous_floor=ambiguous, votes=np.isfinite(z), xy_origin=[0., 0.], cell_mm=.5)
    (synthetic / 'area.json').write_text('{"part_only": true}', encoding='utf-8')
    params = {'id': data.relative(p)}
    response = client.get('/api/grid', params=params)
    assert response.status_code == 200
    grid = response.json()
    hidden = {divmod(idx, z.shape[1]) for idx in grid['local_outliers']}
    assert {(2, 2), (7, 9), (7, 10), (9, 3)} <= hidden
    assert not hidden.intersection({(2, 6), (9, 4), (9, 5), (3, 14), (3, 15), (3, 16)})
    assert grid['z'][2][2] == 3. and grid['state'][2][2] == 4
    part = client.get('/api/grid', params=dict(params, part_only=True)).json()
    assert part['z'][2][2] == 3. and part['state'][2][2] == 4


def test_part_grid_preserves_low_points_without_high_neighbors(client, synthetic):
    path = synthetic / 'area.npz'
    height = np.full((15, 15), -1.5)
    height[6:9, 6:9] = -1.15
    height[6, 7] = -1.25
    height[7, 7] = np.nan
    height[10, 10] = -1.25
    np.savez_compressed(path, height_mm=height, confirmed=np.isfinite(height),
                        xy_origin=[-3.5, -3.5], cell_mm=.5)
    (synthetic / 'area.json').write_text(
        json.dumps(dict(ref_position=[0, 0], area_mm=[3, 3])), encoding='utf-8',
    )
    identifier = 'scans/test/area/area.npz'
    raw = client.get('/api/grid', params={'id': identifier}).json()
    response = client.get('/api/grid', params={'id': identifier, 'part_only': True})
    assert response.status_code == 200, response.text
    part = response.json()
    assert raw['z'][5][5] == -1.5
    assert part['part']['floor_height_mm'] == pytest.approx(-1.5)
    assert part['part']['floor_band_mm'] == .05
    assert part['z'][6][7] == -1.25
    assert part['z'][7][7] is None
    assert part['z'][5][5] is None
    assert part['z'][8][8] == -1.15
    assert part['z'][10][10] == -1.25
    assert part['origin'] == raw['origin'] and part['pitch'] == raw['pitch']


def test_part_grid_removes_tilted_floor_with_outliers(client, synthetic):
    yy, xx = np.indices((41, 41))
    origin, pitch = [-10., -10.], .5
    height = .15 * (xx * pitch + origin[0]) - .10 * (yy * pitch + origin[1])
    height[:5, ::3] += 3.
    np.savez_compressed(synthetic / 'area.npz', height_mm=height, confirmed=np.isfinite(height),
                        xy_origin=origin, cell_mm=pitch)
    (synthetic / 'area.json').write_text(json.dumps(
        dict(ref_position=[0, 0], area_mm=[8, 8], table_reference="уровень пола вне области детали")),
        encoding="utf-8")
    response = client.get('/api/grid', params={'id': 'scans/test/area/area.npz', 'part_only': True})
    assert response.status_code == 200, response.text
    result = response.json()
    assert height[12:29, 12:29].max() > .6
    assert not np.any(result['state'])
    np.testing.assert_allclose(result['part']['floor_plane'], [.15, -.10, 0.], atol=1e-8)


def test_part_grid_and_export_keep_and_mark_ambiguous_floor(client, synthetic):
    yy, xx = np.indices((41, 41))
    roi = (np.abs(xx - 20) <= 8) & (np.abs(yy - 20) <= 8)
    height = np.where(roi, 0., np.where((xx + yy) % 2, .08, -.08))
    height[20, 20], height[21, 21], height[19, 19] = .18, .38, np.nan
    np.savez_compressed(synthetic / 'area.npz', height_mm=height, confirmed=np.isfinite(height),
                        xy_origin=[-10., -10.], cell_mm=.5)
    (synthetic / 'area.json').write_text(
        json.dumps(dict(ref_position=[0, 0], area_mm=[8, 8])), encoding="utf-8")
    params = {'id': 'scans/test/area/area.npz', 'part_only': True}
    response = client.get('/api/grid', params=params)
    assert response.status_code == 200, response.text
    part = response.json()
    assert part['z'][20][20] == .18 and part['ambiguous_floor'][20][20]
    assert part['z'][21][21] == .38 and not part['ambiguous_floor'][21][21]
    assert part['z'][19][19] is None
    export = Path(__file__).resolve().parents[1] / 'scripts' / 'height_replay' / 'export_part.py'
    part_dir = synthetic.parent / 'part-only'
    part_dir.mkdir()
    subprocess.run([sys.executable, str(export), str(synthetic), str(part_dir)], check=True)
    with np.load(part_dir / 'area.npz') as result:
        np.testing.assert_array_equal(result['height_mm'], np.asarray(part['z'], dtype=float))
        np.testing.assert_array_equal(result['confirmed'], np.asarray(part['state']) == 4)
        np.testing.assert_array_equal(result['ambiguous_floor'], part['ambiguous_floor'])
    params['id'] = 'scans/test/part-only/area.npz'
    for filtered in (False, True):
        response = client.get('/api/grid', params={**params, 'part_only': filtered})
        assert response.status_code == 200, response.text
        assert response.json()['ambiguous_floor'] == part['ambiguous_floor']
    manual = synthetic.parent / 'manual'
    manual.mkdir()
    subprocess.run([sys.executable, str(export), str(synthetic), str(manual), '0.6'], check=True)
    with np.load(manual / 'area.npz') as result:
        assert not result['confirmed'].any()


@pytest.mark.parametrize("line_support", [False, True])
def test_part_grid_refuses_insufficient_floor_support(client, synthetic, line_support):
    height = np.full((41, 41), np.nan)
    height[20, 20] = .25
    if line_support:
        height[0] = 0.
    np.savez_compressed(synthetic / 'area.npz', height_mm=height, confirmed=np.isfinite(height),
                        xy_origin=[-10., -10.], cell_mm=.5)
    (synthetic / 'area.json').write_text(
        json.dumps(dict(ref_position=[0, 0], area_mm=[8, 8])), encoding="utf-8")
    params = {'id': 'scans/test/area/area.npz'}
    assert client.get('/api/grid', params=params).status_code == 200
    response = client.get('/api/grid', params={**params, 'part_only': True})
    assert response.status_code == 400
    reason = "в двух направлениях" if line_support else "24 подтверждённых"
    assert reason in response.json()['detail']


def test_part_grid_opens_legacy_filtered_result_without_floor_support(client, synthetic):
    np.savez_compressed(synthetic / 'area.npz', height_mm=[[.25, np.nan]],
                        confirmed=[[True, False]], xy_origin=[0., 0.], cell_mm=.5)
    (synthetic / 'area.json').write_text(
        json.dumps(dict(confirmed_in_part=1, floor_cutoff_mm=.6)), encoding="utf-8")
    response = client.get('/api/grid', params={'id': 'scans/test/area/area.npz', 'part_only': True})
    assert response.status_code == 200, response.text
    assert response.json()['z'] == [[.25, None]]


def test_new_setup_can_measure_its_first_plane(tmp_path, monkeypatch):
    setup = tmp_path / 'calib' / 'setups' / 'new'
    setup.mkdir(parents=True)
    profile = tmp_path / 'calib' / 'optics.json'
    profile.write_text(json.dumps(dict(reliable=True, image_size=[1920, 1080],
                                      mode=dict(focus=199))))
    monkeypatch.setattr(data, 'ROOT', tmp_path)
    config = Settings(camera='0', profile='calib/optics.json',
                      frame_file='calib/setups/new/table_frame.json',
                      plane_file='calib/setups/new/table_plane.json').model_dump()
    args, optics, _ = scanner_arguments(config)
    assert args.plane_file == setup / 'table_plane.json'
    assert not args.plane_file.exists()
    assert optics['mode']['focus'] == 199


def test_all_available_archives_load_and_match_raw_metrics(client):
    for item in data.catalog():
        result = data.describe(item['id'], item['kind'])
        if item['kind'] == 'mosaic':
            raw = data.read_json(data.resolve(item['id']) / 'mosaic.json')
            assert result['coverage'] == raw['coverage_fraction']
            assert result['validation'] == (raw.get('registration') or {}).get('validation', {})
        elif item['kind'] == 'area':
            a = data.area_arrays(data.resolve(item['id']))
            assert result['confirmed'] == int(a['confirmed'].sum())
            assert result['cells'] == a['height'].size


def test_demo_never_opens_equipment(client):
    with patch('webapp.server.entry') as start:
        res = client.post('/api/start', json={'mode': 'hardware', 'settings': {}})
        assert res.status_code == 403
        res = client.post('/api/start', json={'mode': 'calibration', 'settings': {}})
        assert res.status_code == 403
        start.assert_not_called()


@pytest.mark.parametrize('path', ['../requirements.txt', 'scans/../../requirements.txt', '/etc/passwd',
                                 'calib\\..\\requirements.txt', 'webapp/server.py'])
def test_file_access_rejects_escape(client, path):
    assert client.get('/api/file', params={'path': path}).status_code == 400


def test_symlink_cannot_escape_measurement_roots(synthetic, tmp_path):
    external = tmp_path.parent / 'outside.txt'
    external.write_text('not an archive')
    try:
        (synthetic / 'escape.json').symlink_to(external)
    except OSError as exc:
        if getattr(exc, 'winerror', None) == 1314:
            pytest.skip('Windows requires symlink privileges or Developer Mode')
        raise
    with pytest.raises(ValueError):
        data.resolve('scans/test/area/escape.json')


def test_http_requires_same_origin_and_operator_key(client):
    path = '/api/heartbeat'
    assert client.post(path, json={}, headers={'X-Operator-Key': ''}).status_code == 403
    assert client.post(path, json={}, headers={'Origin': 'https://foreign.example'}).status_code == 403
    assert client.post(path, json={}, headers={'Origin': 'http://testserver'}).status_code == 200


def test_hardware_host_is_loopback_only():
    with TestClient(create_app(), base_url='http://untrusted.example') as c:
        assert c.get('/api/bootstrap').status_code == 403


@pytest.mark.parametrize('values', [dict(grid=4), dict(feed=float('nan')), dict(area_mm=[-1, 5]),
                                   dict(z_limits=[10, -10]), dict(z_up_sign=0), dict(area_mm=[1])])
def test_invalid_settings(values):
    with pytest.raises(ValueError):
        Settings(**values)


def test_command_schema_rejects_unknown_and_unbounded_moves():
    for args in ({'action': 'exec'}, {'action': 'jog', 'step': 400, 'direction': 'x+'},
                 {'action': 'goto_mosaic', 'pixel': [-1, 5], 'id': 'mosaics/test'},
                 {'action': 'roi', 'area': [float('nan'), 5]}):
        with pytest.raises(ValueError):
            Command(**args)


def test_grid_status_and_csv_keep_measurement_separate_from_model(synthetic):
    payload = data.grid_payload(synthetic / 'area.npz')
    assert payload['state'] == [[4, 2, 0], [1, 3, 0]]
    point = data.area_point(synthetic / 'area.npz', 1, 1)
    assert point == dict(xy=[10.5, -1.5], height=5., model=4.8, state='filled', votes=0, spread=None, pixel=[1, 1])
    rows = list(csv.DictReader(io.StringIO(data.area_csv(synthetic / 'area.npz'))))
    assert len(rows) == 6
    assert rows[4]['confirmed'] == 'False'
    assert rows[4]['model_mm'] == '4.8'
    assert rows[2]['measured_height_mm'] == ''


def test_original_mosaic_inverse_mapping_is_reused():
    meta = dict(polygon=[[0, 0], [1, 1]], ppm=10,
                records=[dict(position=[0., 0.], offset_mm=[.2, -.1])],
                registration=dict(scale_grid=dict(origin=[0, 0], spacing=1, values=[[.02]*2]*2)))
    valid = np.ones((10, 10), np.uint8)
    owners = np.ones((10, 10), np.uint16)
    point = mosaic_selection(meta, valid, owners, np.full((2, 2), .02, np.float32), 7, 5)
    np.testing.assert_allclose(point[1], np.array([.5, .6]) / 1.02)
    assert mosaic_selection(meta, valid, owners, None, -1, 5) is None


def make_bridge():
    return Bridge(queue.Queue(), queue.Queue(), queue.Queue(), queue.Queue(2),
                  threading.Event(), threading.Event(), SimpleNamespace(value=0))


def test_confirmation_never_auto_accepts_and_ignores_stale_answers():
    ui = make_bridge()
    answer = []
    worker = threading.Thread(target=lambda: answer.append(ui.confirm('Маршрут', lambda: False)))
    worker.start()
    kind, prompt = ui.events.get(timeout=1)
    assert kind == 'prompt'
    ui.answers.put({'id': 'stale', 'value': 'yes'})
    ui.answers.put({'id': prompt['id'], 'value': 'no'})
    worker.join(timeout=1)
    assert answer == [False]
    assert ui.events.get(timeout=1) == ('prompt', None)


def test_cancel_exits_prompt_without_approval():
    ui = make_bridge()
    def tick():
        ui.cancel.set()
        return True
    with pytest.raises(Abort):
        ui.confirm('Маршрут', tick)


def test_direction_uses_original_axis_vectors():
    tool = object.__new__(WebScanner)
    tool.ui = Mock()
    tool.ui.ask.return_value = 'y-'
    np.testing.assert_array_equal(tool.ask_direction('Следующая метка'), [0., -1.])
    tool.ui.ask.return_value = 'no'
    with pytest.raises(Abort):
        tool.ask_direction('Следующая метка')


def test_web_retains_core_acquisition_methods():
    # Overriding input/rendering must not fork any acquisition or numeric method.
    for name in ('scan_plane', 'scan_here', 'calibrate_axes', 'measure_table_plane', 'run_survey',
                 'go_selected', 'move', 'refine_mosaic_target', 'scan_focus_z', 'run_auto'):
        assert getattr(WebScanner, name) is getattr(PlaneScanner, name)
    assert set(ACTIONS) >= {'connect', 'axes', 'survey', 'plane', 'scan', 'heights', 'auto', 'focus_z'}


def test_web_archive_area_uses_supplemental_consensus(tmp_path, monkeypatch):
    from webapp import worker

    frames, meta = [], {"height_settings": {"max_height": 20.0}}
    ui = Mock()
    monkeypatch.setattr(worker, 'ROOT', tmp_path)
    monkeypatch.setattr(worker, 'resolve', lambda _: tmp_path / 'scan')
    monkeypatch.setattr(worker, 'relative', lambda path: path.relative_to(tmp_path).as_posix())
    with patch('measure_height.load_scan', return_value=(frames, meta)), patch('area_height.reconstruct') as reconstruct:
        worker.offline({'action': 'area', 'id': 'scan'}, ui)

    got_frames, got_meta, args, out = reconstruct.call_args.args
    assert got_frames is frames and got_meta is meta
    assert (args.fusion, args.supplemental_references, args.max_height) == ('robust', 4, 20.0)
    ui.emit.assert_called_with('result', dict(kind='area', id=(out / 'area.npz').relative_to(tmp_path).as_posix()))


def test_profile_uses_original_parser_defaults():
    from scan_plane import build_parser
    args, profile, _ = scanner_arguments(Settings().model_dump())
    original = build_parser().parse_args([])
    for name in ('min_score', 'peak_margin', 'max_sigma', 'texture_ratio', 'sweep_step', 'map_views', 'max_move'):
        assert getattr(args, name) == getattr(original, name)
    assert args.width == profile['image_size'][0]
    assert args.confirm is True and args.yes is False


def test_navigation_rejects_unusable_archive_before_any_move():
    tool = object.__new__(WebScanner)
    tool.args = SimpleNamespace(trial=False, head_z_mm=None)
    tool.profile_id = 'same'
    tool.mosaic_meta = dict(complete=False, head_z_mm=None)
    tool.open_mosaic = Mock()
    tool.move = Mock()
    with patch('webapp.worker.resolve', return_value=Path('mosaics/test')):
        with pytest.raises(Abort, match='маршрут'):
            tool.navigate('mosaics/test', [1, 1])
    tool.move.assert_not_called()


def test_single_owner_and_busy_rejection():
    c = Controller()
    try:
        c.process = Mock()
        c.process.is_alive.return_value = True
        c.process.exitcode = None
        c.owner = 'owner'
        c.shutdown = threading.Event()
        c.commands = queue.Queue(2)
        c.events, c.frames = queue.Queue(), queue.Queue()
        c.epoch = SimpleNamespace(value=3)
        c.state.update(mode='hardware', busy=None)
        c.heartbeat = float('inf')
        with pytest.raises(Exception) as exc:
            c.command({'action': 'connect'}, 'other')
        assert exc.value.status_code == 409
        c.command({'action': 'connect'}, 'owner')
        assert c.commands.get_nowait() == {'action': 'connect', 'epoch': 3}
        with pytest.raises(Exception) as exc:
            c.command({'action': 'axes'}, 'owner')
        assert exc.value.status_code == 409
    finally:
        c.process = None
        c.close()


def test_hardware_loop_rejects_command_from_before_stop():
    ui = make_bridge()
    ui.epoch.value = 1
    ui.commands.put({'action': 'connect', 'epoch': 0})
    cap = Mock()
    frame = np.zeros((16, 16, 3), np.uint8)
    fake = Mock(grbl=None)
    fake.seen_marker = False
    fake.render.return_value = frame
    calls = [0]
    def read(_):
        calls[0] += 1
        if calls[0] >= 3:
            ui.shutdown.set()
        return frame
    with patch('webapp.worker.open_camera', return_value=cap), patch('webapp.worker.read_frame', side_effect=read), \
         patch('webapp.worker.find_calibration', return_value=({'mode': {'focus': 185}}, Path('profile.json'))), \
         patch('webapp.worker.apply_calibration_focus', return_value=185), \
         patch('webapp.worker.capture_mode', return_value={}), patch('webapp.worker.detect', return_value={}), \
         patch('webapp.worker.WebScanner', return_value=fake):
        hardware(Settings().model_dump(), ui)
    fake.connect.assert_not_called()
    cap.release.assert_called_once()


def test_missing_heartbeat_requests_shutdown_without_killing_hardware():
    import time
    c = Controller()
    try:
        with c.lock:
            c.process = Mock()
            c.process.is_alive.return_value = True
            c.owner = 'owner'
            c.cancel, c.shutdown = threading.Event(), threading.Event()
            c.events, c.frames = queue.Queue(), queue.Queue()
            c.state.update(mode='hardware', busy='jog')
            c.heartbeat = time.monotonic()-11
        assert c.shutdown.wait(timeout=1)
        assert c.cancel.is_set()
        c.process.terminate.assert_not_called()
    finally:
        c.process = None
        c.close()


def test_planar_ruler_uses_mosaic_coordinates_not_motion_offsets(monkeypatch):
    meta = {'polygon': [[-20., 12.], [80., 12.], [80., 112.]], 'ppm': 2.,
            'records': [{'offset_mm': [100., -40.], 'position': [0., 0.]},
                        {'offset_mm': [-30., 60.], 'position': [0., 0.]}],
            'registration': {}}
    valid = np.ones((20, 20), np.uint8)
    owners = np.ones_like(valid, dtype=np.uint16)
    owners[:, 10:] = 2
    monkeypatch.setattr(data, 'mosaic_data', lambda _: (meta, valid, owners, None))
    r = data.measure_mosaic(None, (4, 2), (10, 10))
    assert r['first']['xy'] == [-18., 13.]
    assert r['second']['xy'] == [-15., 17.]
    assert (r['dx_mm'], r['dy_mm'], r['distance_mm']) == (3., 4., 5.)
    assert r['pixel_mm'] == .5 and r['frame'] == 'mosaic_plane'
    reverse = data.measure_mosaic(None, (10, 10), (4, 2))
    assert (reverse['dx_mm'], reverse['dy_mm'], reverse['distance_mm']) == (-3., -4., 5.)
    assert data.measure_mosaic(None, (4, 2), (4, 2))['distance_mm'] == 0.
    valid[10, 10] = 0
    with pytest.raises(ValueError, match='снятой области'):
        data.measure_mosaic(None, (4, 2), (10, 10))
    with pytest.raises(ValueError):
        data.measure_mosaic(None, (-1, 2), (4, 2))


def test_ruler_http_real_mosaic_is_read_only(client):
    item = next(x for x in data.catalog() if x['kind'] == 'mosaic')
    folder = data.resolve(item['id'])
    meta, valid, _, _ = data.mosaic_data(folder)
    v, u = np.nonzero(valid)
    i, j = len(u) // 3, 2 * len(u) // 3
    params = dict(id=item['id'], x1=int(u[i]), y1=int(v[i]), x2=int(u[j]), y2=int(v[j]))
    r = client.get('/api/measure', params=params)
    assert r.status_code == 200, r.text
    expected = np.hypot(int(u[j]) - int(u[i]), int(v[j]) - int(v[i])) / meta['ppm']
    assert r.json()['distance_mm'] == pytest.approx(expected)
    assert client.get('/api/state').json()['mode'] == 'offline'
    assert client.get('/api/measure', params={**params, 'x1': -1}).status_code == 400
    assert client.get('/api/measure', params={**params, 'x1': 'nan'}).status_code == 422
    assert client.get('/api/measure', params={**params, 'id': '../README.md'}).status_code == 400
