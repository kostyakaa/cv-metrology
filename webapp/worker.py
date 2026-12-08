"""One process owns camera and serial I/O. HTTP threads never touch hardware.

Only presentation and input are adapted; acquisition, checks and numerical methods
are inherited/called from the experimental branch.
"""
import argparse
import contextlib
import io
import json
import queue
import sys
import time
import uuid

import cv2
import numpy as np

from . import ROOT
from .data import clean, resolve, relative, select_mosaic
from common.camera import open_camera, read_frame, capture_mode, sharpness
from common.markers import detect
from common.registration import navigation_quality
from common.grbl import GrblAborted, GrblError
from scan_plane import PlaneScanner, build_parser, find_calibration, apply_calibration_focus, navigate_mosaic
from survey_markers import Abort, JOG_KEYS

ACTIONS = {
    'connect': 'connect', 'axes': 'calibrate_axes', 'record': 'center_and_record',
    'survey': 'run_survey', 'plane': 'measure_table_plane', 'scan': 'scan_plane',
    'home': 'go_home', 'zero': 'set_zero', 'auto': 'run_auto', 'focus_z': 'scan_focus_z',
    'heights': 'scan_here', 'goto_height': 'go_selected', 'unlock': 'unlock',
}
DIRECTIONS = {'x-': ord('a'), 'x+': ord('d'), 'y+': ord('w'), 'y-': ord('s')}


class EventLog(io.TextIOBase):
    def __init__(self, events):
        self.events, self.buffer = events, ''

    def write(self, value):
        self.buffer += value
        while '\n' in self.buffer:
            line, self.buffer = self.buffer.split('\n', 1)
            if line.strip():
                self.events.put(('log', line[:4000]))
        return len(value)

    def flush(self):
        if self.buffer:
            self.events.put(('log', self.buffer[:4000]))
            self.buffer = ''


class Bridge:
    closed = False

    def __init__(self, commands, answers, events, frames, cancel, shutdown, epoch):
        self.commands, self.answers, self.events, self.frames = commands, answers, events, frames
        self.cancel, self.shutdown, self.epoch = cancel, shutdown, epoch
        self.last_frame = 0.
        self.capture = None

    def emit(self, kind, data):
        self.events.put((kind, clean(data)))

    def stopped(self):
        return self.cancel.is_set() or self.shutdown.is_set()

    def show(self, frame):
        if time.monotonic() - self.last_frame >= .10:
            h, w = frame.shape[:2]
            preview = cv2.resize(frame, (min(w, 1280), round(h * min(w, 1280) / w)))
            ok, jpeg = cv2.imencode('.jpg', preview, [cv2.IMWRITE_JPEG_QUALITY, 82])
            if ok:
                try:
                    self.frames.put_nowait(jpeg.tobytes())
                except queue.Full:
                    pass  # Preview may drop frames; capture never does.
            self.last_frame = time.monotonic()
        return 27 if self.stopped() else -1

    def ask(self, message, tick, kind='confirm'):
        if self.stopped():
            raise Abort('Операция остановлена')
        request_id = uuid.uuid4().hex
        self.emit('prompt', dict(id=request_id, message=message, kind=kind))
        try:
            while not self.stopped():
                if tick():
                    raise Abort('Операция остановлена')
                try:
                    answer = self.answers.get(timeout=.03)
                except queue.Empty:
                    continue
                if answer.get('id') == request_id:
                    return answer['value']
            raise Abort('Операция остановлена')
        finally:
            self.emit('prompt', None)

    def confirm(self, message, tick):
        return self.ask(message, tick) == 'yes'

    def capture_loop(self, capture):
        self.capture = capture
        while not self.stopped():
            frame = read_frame(capture.cap)
            gray, det, scale = capture.preview(frame)
            self.show(capture.render(frame, det, scale, []))
            from calibrate_distortion import covered_cells, COVERAGE_GRID
            self.emit('calibration', dict(frames=len(capture.views), machine_frames=sum(o is not None for o in capture.offsets),
                                         corners=len(det[0]) if det else 0,
                                         coverage=len(covered_cells(capture.all_pts, capture.size)),
                                         cells=int(np.prod(COVERAGE_GRID))))
            try:
                cmd = self.commands.get_nowait()
            except queue.Empty:
                time.sleep(.03)
                continue
            if cmd.get('epoch') != self.epoch.value or self.stopped():
                self.emit('busy', None)
                continue
            self.emit('busy', cmd['action'])
            try:
                if cmd['action'] == 'calibration_finish':
                    if len(capture.views) < 8:
                        raise ValueError('Для расчёта нужно не менее 8 кадров')
                    return True
                if cmd['action'] == 'calibration_capture':
                    capture.capture_manual(frame, gray)
                elif cmd['action'] == 'calibration_grid':
                    capture.auto_grid()
                else:
                    raise ValueError('В режиме калибровки доступна только съёмка доски')
            except (ValueError, Abort, GrblError) as exc:
                self.emit('error', str(exc))
            finally:
                if cmd['action'] != 'calibration_finish' or len(capture.views) < 8:
                    self.emit('busy', None)
        return False


class WebScanner(PlaneScanner):
    def say(self, message):
        super().say(message)

    def confirm(self, message):
        if not self.args.confirm:  # Existing auto cycle's one-approval behavior.
            self.say(message)
            return True
        return self.ui.confirm(message, self.tick)

    def ask_direction(self, message):
        direction = self.ui.ask(message, self.tick, kind='direction')
        if direction not in DIRECTIONS:
            raise Abort('Выбор направления отменён')
        return np.array(JOG_KEYS[DIRECTIONS[direction]], float)

    def render(self, frame, found):
        # Presentation only: no duplicate console HUD burned into the video.
        shown = frame.copy()
        for marker_id, corners in found.items():
            pts = np.rint(corners).astype(np.int32).reshape(-1, 2)
            cv2.polylines(shown, [pts], True, (150, 210, 70), 2)
            cv2.putText(shown, str(marker_id), tuple(pts[0]), cv2.FONT_HERSHEY_SIMPLEX, .7, (150, 210, 70), 2)
        cv2.drawMarker(shown, tuple(np.rint(self.target).astype(int)), (170, 190, 210), cv2.MARKER_CROSS, 28, 1)
        if time.monotonic() - getattr(self, '_web_status', 0) >= .5:
            if self.grbl:
                self.grbl.status()
            self._web_status = time.monotonic()
            self.ui.emit('telemetry', dict(
                position=None if not self.grbl else self.grbl.reported_position,
                coordinate_frame=None if not self.grbl else self.grbl.reported_frame,
                grbl=None if not self.grbl else self.grbl.state, axes=self.A is not None,
                markers=sorted(found), recorded=sorted(self.markers), focus=self.focus,
                sharpness=sharpness(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)),
                backlash=self.backlash, closure=self.closure, size=self.size,
                profile=self.calib_name, area=self.args.area_mm,
                mosaic=relative(self.mosaic_folder) if self.mosaic_folder else None))
        return shown

    def show_mosaic(self):
        if self.mosaic_folder:
            self.ui.emit('result', dict(kind='mosaic', id=relative(self.mosaic_folder)))

    def show_map(self):
        if self.scan is not None and hasattr(self, 'scan_folder'):
            self.ui.emit('local_scan', relative(self.scan_folder))
            self.ui.emit('result', dict(kind='scan', id=relative(self.scan_folder)))
            area = self.scan_folder / 'area' / 'area.npz'
            if area.exists():
                self.ui.emit('result', dict(kind='area', id=relative(area)))

    def sweep_tick(self, i, n):
        self.ui.emit('progress', dict(current=i, total=n))
        return super().sweep_tick(i, n)

    def navigate(self, identifier, pixel):
        self.open_mosaic(resolve(identifier))
        meta = self.mosaic_meta
        quality = navigation_quality(meta)
        if (self.args.trial or meta.get('trial') or meta.get('head_z_mm') != self.args.head_z_mm
                or (meta.get('profile_id') and meta['profile_id'] != self.profile_id)):
            raise Abort('Мозаика доступна только для просмотра: режим, профиль или высота головки отличаются')
        if not quality['usable']:
            raise Abort('; '.join(quality['reasons']))
        self.require_grbl()
        self.check_mosaic_settings(self.grbl.settings())
        selected = select_mosaic(self.mosaic_folder, *pixel)
        image = cv2.imread(str(self.mosaic_folder / 'mosaic.png'))
        coverage = cv2.imread(str(self.mosaic_folder / 'coverage.png'), 0)
        navigate_mosaic(self, image, coverage, selected, meta['ppm'])


def scanner_arguments(config):
    # The original parser supplies every algorithm default, avoiding a second set.
    args = build_parser().parse_args([])
    profile_path = resolve(config['profile'])
    profile = json.loads(profile_path.read_text(encoding='utf-8'))
    if profile.get('reliable') is False:
        raise ValueError('Недостоверный профиль нельзя использовать для измерения')
    args.calib = str(profile_path)
    args.width, args.height = profile['image_size']
    args.fourcc = profile['mode'].get('fourcc') or ''
    for key in ('frame_file', 'plane_file'):
        if key in config:
            # A new setup has no plane until t writes it. Resolve the existing parent.
            from pathlib import PurePosixPath
            name = PurePosixPath(config[key])
            parent = resolve(name.parent.as_posix())
            if name.name not in ('table_frame.json', 'table_plane.json'):
                raise ValueError('Неверное имя файла геометрии установки')
            setattr(args, key, parent / name.name)
    for key in ('port', 'camera', 'head_z_mm', 'area_mm', 'area_margin', 'below', 'feed', 'slow_feed',
                'span_x', 'span_y', 'grid', 'baseline', 'capture_only', 'focus_z_span', 'focus_z_step',
                'z_up_sign', 'z_limits', 'z_feed'):
        if key in config:
            setattr(args, key, config[key])
    if isinstance(args.camera, str) and not args.camera.isdigit():
        if sys.platform != 'win32':
            raise ValueError('Для Linux укажите числовой индекс камеры')
        from pygrabber.dshow_graph import FilterGraph
        names = FilterGraph().get_input_devices()
        matches = [i for i, name in enumerate(names) if name.casefold() == args.camera.casefold()]
        if len(matches) != 1:
            raise ValueError(f'Неоднозначное имя камеры. Найдены: {names}')
        args.camera = matches[0]
    else:
        args.camera = int(args.camera)
    return args, profile, profile_path


def hardware(config, ui):
    args, profile, path = scanner_arguments(config)
    cap, tool = None, None
    try:
        cap = open_camera(args.camera, args.width, args.height, fourcc=args.fourcc or None, saved_focus=False)
        frame = read_frame(cap)
        calib, path = find_calibration(args.camera, frame.shape[1::-1], str(path))
        if calib is None:
            raise Abort('Режим камеры не совпадает с профилем')
        args.verified_focus = apply_calibration_focus(cap, calib['mode'].get('focus'))
        args.camera_mode = capture_mode(cap, frame.shape[1::-1], args.fourcc)
        tool = WebScanner(cap, args, ui, calib, path)
        ui.emit('ready', 'hardware')
        while not ui.shutdown.is_set():
            if ui.cancel.is_set():
                if tool.grbl:
                    tool.grbl.cancel()
                ui.cancel.clear()
                ui.emit('busy', None)
            frame = read_frame(cap)
            found = detect(tool.detector, cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
            tool.seen_marker |= bool(found)
            ui.show(tool.render(frame, found))
            try:
                cmd = ui.commands.get(timeout=.02)
            except queue.Empty:
                continue
            if ui.stopped() or cmd.get('epoch') != ui.epoch.value:
                ui.emit('busy', None)
                continue
            action = cmd['action']
            ui.emit('busy', action)
            try:
                if action in ACTIONS:
                    getattr(tool, ACTIONS[action])()
                elif action == 'jog':
                    tool.jog_step = cmd['step']
                    tool.jog_key(DIRECTIONS[cmd['direction']])
                elif action == 'goto_mosaic':
                    tool.navigate(cmd['id'], cmd['pixel'])
                elif action == 'roi':
                    tool.args.area_mm = cmd['area']
                    ui.emit('log', f"Область сканирования: {cmd['area']} мм; сначала наведите камеру в центр")
                elif action == 'measure':
                    if tool.scan is None:
                        raise ValueError('Сначала снимите локальную карту высот')
                    tool.handle_click(cmd['pixel'])
                    ui.emit('measurement', tool.sel)
                else:
                    raise ValueError('Неизвестная операция')
            except (Exception, SystemExit) as exc:
                if tool.grbl:
                    tool.grbl.cancel()
                ui.emit('error', str(exc))
            finally:
                ui.cancel.clear()
                ui.emit('progress', None)
                ui.emit('busy', None)
    finally:
        if tool and tool.grbl:
            try:
                tool.grbl.cancel()
            finally:
                tool.grbl.close()
        if cap:
            cap.release()


def offline(config, ui):
    """Use the original calculation APIs and saved replay parameters."""
    action = config['action']
    path = resolve(config['id'])
    out = ROOT / 'bench' / ('web-' + time.strftime('%Y%m%d-%H%M%S') + '-' + uuid.uuid4().hex[:6])
    out.parent.mkdir(exist_ok=True)
    if action == 'rebuild':
        from rebuild_mosaic import rebuild
        folder, _ = rebuild(path, out)
        ui.emit('result', dict(kind='mosaic', id=relative(folder)))
    elif action in ('analyze', 'area'):
        from measure_height import add_height_args, replay_args, load_scan, ScanResult
        from pose_refinement import stereo_positions
        frames, meta = load_scan(path)
        parser = add_height_args(argparse.ArgumentParser())
        args = replay_args(parser, meta, [])
        def tick(i, n):
            ui.emit('progress', dict(current=i, total=n))
            return ui.stopped()
        if action == 'area':
            from area_height import reconstruct
            from area_consensus import DEFAULT_SUPPLEMENTAL_REFERENCES
            args.fusion = 'robust'
            args.supplemental_references = DEFAULT_SUPPLEMENTAL_REFERENCES
            reconstruct(frames, meta, args, out, tick=tick)
            ui.emit('result', dict(kind='area', id=relative(out / 'area.npz')))
        else:
            g, gp = meta['guess'], meta.get('global_plane')
            scan = ScanResult(frames, stereo_positions(frames, meta, args), meta['ref_index'], meta['camera_matrix'],
                              np.array(meta['dist_coeffs']), meta['model'], meta['V_cam'],
                              (np.array(g['n']), g['d'], g['kind']),
                              None if gp is None else (np.array(gp['n']), gp['d']), args, tick=tick)
            out.mkdir()
            scan.save_analysis(out)
            # Reference original frames; do not masquerade output as a raw capture.
            (out / 'replay.json').write_text(json.dumps(dict(source=relative(path), settings=vars(args)), default=str), encoding='utf-8')
            ui.emit('log', f'Результат пересчёта: {relative(out)}')
            ui.emit('result', dict(kind='analysis', id=relative(out)))
    elif action == 'preflight':
        from scan_plane import preflight
        from serial.tools.list_ports import comports
        args, _, _ = scanner_arguments(config['settings'])
        if not preflight(args, None, [p.device for p in comports()]):
            raise ValueError('Проверка не пройдена; причины в журнале')
    else:
        raise ValueError('Неизвестный пересчёт')


def entry(mode, config, commands, answers, events, frames, cancel, shutdown, epoch):
    ui = Bridge(commands, answers, events, frames, cancel, shutdown, epoch)
    log = EventLog(events)
    with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
        try:
            if mode == 'hardware':
                hardware(config, ui)
            elif mode == 'calibration':
                from calibrate_distortion import main
                args, profile, _ = scanner_arguments(config)
                argv = ['--camera', str(args.camera), '--width', str(args.width), '--height', str(args.height),
                        '--focus', str(config.get('focus', profile['mode']['focus'])), '--grbl', args.port,
                        '--feed', str(args.slow_feed), '--fourcc', args.fourcc]
                if config.get('square_mm'):
                    argv += ['--square-mm', str(config['square_mm'])]
                ui.emit('ready', 'calibration')
                main(argv, ui=ui)
            else:
                offline(config, ui)
        except (Exception, SystemExit) as exc:
            ui.emit('error', str(exc))
        finally:
            if ui.capture is not None:
                if ui.capture.grbl is not None:
                    try:
                        ui.capture.grbl.cancel()
                    finally:
                        ui.capture.grbl.close()
                ui.capture.cap.release()
            log.flush()
            ui.emit('closed', None)
