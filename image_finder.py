"""PPT image source finder for Windows, with persistent incremental image index.

Setup: uv add pillow
Run:   uv run --no-managed-python python ppt_image_finder.py

All images are indexed only under user-selected directories. Fingerprints are
stored locally in SQLite; image contents are NOT copied into the database.
"""
from __future__ import annotations

import concurrent.futures
import json
import time
import math
import os
import queue
import sqlite3
import subprocess
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from PIL import Image, ImageChops, ImageGrab, ImageOps, ImageStat, ImageTk

EXTENSIONS = {'.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff', '.webp', '.gif'}
APP_DIR = Path.home() / '.ppt_image_finder'
CONFIG = APP_DIR / 'folders.json'
OLD_CONFIG = Path.home() / '.ppt_image_finder_folders.json'
DB_PATH = APP_DIR / 'image_index.sqlite3'
RESAMPLE = Image.Resampling.LANCZOS
FINGERPRINT_VERSION = 2
WORKERS = min(4, max(1, os.cpu_count() or 1))
MAX_RESULTS_PER_IMAGE = 8
HASH_LIMIT = .13
COLOR_LIMIT = .075
RATIO_LIMIT = .025
VERIFY_LIMIT = .095  # normalized full-resolution thumbnail pixel difference
VERIFY_SIZE = (128, 128)


def rgb_image(image):
    image = ImageOps.exif_transpose(image)
    image.load()
    if image.mode in ('RGBA', 'LA') or 'transparency' in image.info:
        rgba = image.convert('RGBA')
        backdrop = Image.new('RGBA', rgba.size, 'white')
        return Image.alpha_composite(backdrop, rgba).convert('RGB')
    return image.convert('RGB')


def describe(image):
    """Return (dhash-int, low-res RGB bytes, aspect ratio)."""
    rgb = rgb_image(image)
    w, h = rgb.size
    gray = rgb.convert('L').resize((17, 16), RESAMPLE)
    p = list(gray.getdata())
    dhash = 0
    for y in range(16):
        for x in range(16):
            dhash = (dhash << 1) | (p[y * 17 + x] > p[y * 17 + x + 1])
    return dhash, rgb.resize((24, 24), RESAMPLE).tobytes(), w / max(h, 1)


def metrics(a, b):
    return (
        (a[0] ^ b[0]).bit_count() / 256,
        sum(abs(x - y) for x, y in zip(a[1], b[1])) / (24 * 24 * 3 * 255),
        abs(math.log(max(a[2], 1e-9) / max(b[2], 1e-9))),
    )


def eligible(m):
    return m[0] <= HASH_LIMIT and m[1] <= COLOR_LIMIT and m[2] <= RATIO_LIMIT


def rank(m):
    return m[0] * .55 + m[1] * .4 + m[2] * .05


def verify(target_thumb, path):
    """Second stage: pixel-level verification of only shortlisted files."""
    with Image.open(path) as image:
        candidate = rgb_image(image).resize(VERIFY_SIZE, RESAMPLE)
    diff = ImageChops.difference(target_thumb, candidate)
    value = sum(ImageStat.Stat(diff).mean) / (3 * 255)
    return value <= VERIFY_LIMIT, value


def fingerprint_file(path):
    try:
        with Image.open(path) as im:
            dhash, color, ratio = describe(im)
        return str(path), format(dhash, '064x'), color, ratio, None
    except (OSError, ValueError, MemoryError, Image.DecompressionBombError) as e:
        return str(path), None, None, None, str(e)


def normalized(path):
    return os.path.normcase(os.path.abspath(path))


def inside(path, folder):
    try:
        return os.path.commonpath((path, folder)) == folder
    except ValueError:
        return False


def connect_db():
    APP_DIR.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(DB_PATH)
    con.execute('PRAGMA journal_mode=WAL')
    con.execute('PRAGMA busy_timeout=3000')
    con.execute('''CREATE TABLE IF NOT EXISTS images (
        path TEXT PRIMARY KEY, size INTEGER NOT NULL, mtime_ns INTEGER NOT NULL,
        version INTEGER NOT NULL, dhash TEXT NOT NULL,
        colors BLOB NOT NULL, ratio REAL NOT NULL)''')
    return con


class Cancelled(Exception):
    pass


def check_cancel(cancel):
    if cancel.is_set():
        raise Cancelled()


def scan_folders(folders, events, cancel):
    """Incremental index. Save completed work even when cancelled.

    Bounded outstanding futures ensure progress is based on *completed* files,
    rather than input order. A blocked Dropbox read cannot be killed safely;
    cancellation stops scheduling, leaves in-flight reads to finish, and returns
    control to the GUI without waiting for those reads.
    """
    con = connect_db()
    pool = None
    try:
        folders = [normalized(p) for p in folders if os.path.isdir(p)]
        if not folders:
            return [], 0, 0, 0, 0
        known = {p: (size, mt, version) for p, size, mt, version in
                 con.execute('SELECT path,size,mtime_ns,version FROM images')}
        found = {}
        walk_errors = []
        for folder in folders:
            check_cancel(cancel)
            for base, dirs, files in os.walk(folder, onerror=walk_errors.append, followlinks=False):
                check_cancel(cancel)
                for name in files:
                    if Path(name).suffix.lower() not in EXTENSIONS:
                        continue
                    path = normalized(os.path.join(base, name))
                    if path in found:
                        continue
                    try:
                        st = os.stat(path)
                        found[path] = (st.st_size, st.st_mtime_ns)
                    except OSError as exc:
                        walk_errors.append(exc)
                if len(found) % 200 == 0:
                    events.put(('status', f'파일 목록 확인 중: {len(found):,}개'))
        changed = [p for p, meta in found.items()
                   if p not in known or known[p] != (*meta, FINGERPRINT_VERSION)]
        total_changed = len(changed)
        events.put(('status', f'이미지 {len(found):,}개 / 새로 분석할 파일 {total_changed:,}개'))
        errors = len(walk_errors)
        updated = 0
        completed = 0
        pool = concurrent.futures.ThreadPoolExecutor(max_workers=WORKERS)
        pending = {}
        iterator = iter(changed)
        def submit_more():
            while len(pending) < WORKERS * 2 and not cancel.is_set():
                try:
                    path = next(iterator)
                except StopIteration:
                    break
                pending[pool.submit(fingerprint_file, path)] = (path, time.monotonic())

        submit_more()
        while pending:
            check_cancel(cancel)
            done, _ = concurrent.futures.wait(
                tuple(pending), timeout=0.25,
                return_when=concurrent.futures.FIRST_COMPLETED)
            for future in done:
                path, _started = pending.pop(future)
                completed += 1
                try:
                    _, dhash, colors, ratio, err = future.result()
                except Exception as exc:
                    dhash = colors = ratio = None
                    err = str(exc)
                if err is None:
                    size, mt = found[path]
                    con.execute("""INSERT INTO images(path,size,mtime_ns,version,dhash,colors,ratio)
                                   VALUES(?,?,?,?,?,?,?)
                                   ON CONFLICT(path) DO UPDATE SET
                                   size=excluded.size,mtime_ns=excluded.mtime_ns,
                                   version=excluded.version,dhash=excluded.dhash,
                                   colors=excluded.colors,ratio=excluded.ratio""",
                                (path, size, mt, FINGERPRINT_VERSION, dhash, colors, ratio))
                    updated += 1
                else:
                    errors += 1
                    con.execute('DELETE FROM images WHERE path=?', (path,))
                    events.put(('log', f'오류 건너뜀: {path} | {err}'))
                if completed % 25 == 0:
                    con.commit()
            submit_more()
            if pending:
                # Display a real active filename and how long it has been running.
                path, started = min(pending.values(), key=lambda item: item[1])
                elapsed = time.monotonic() - started
                events.put(('progress', completed, total_changed, path, elapsed))
            elif completed:
                events.put(('progress', completed, total_changed, '', 0))
        check_cancel(cancel)
        if not walk_errors:
            stale = [p for p in known if any(inside(p, folder) for folder in folders)
                     and p not in found]
            con.executemany('DELETE FROM images WHERE path=?', ((p,) for p in stale))
        else:
            stale = []
            for e in walk_errors[:10]:
                events.put(('log', f'폴더 탐색 오류: {e}'))
        con.commit()
        rows = [(p, int(dh, 16), colors, ratio) for p, dh, colors, ratio in
                con.execute('SELECT path,dhash,colors,ratio FROM images')
                if p in found]
        return rows, len(found), updated, len(stale), errors
    finally:
        # Cancellation must not wait for a Dropbox read stuck in Windows I/O.
        if pool is not None:
            pool.shutdown(wait=False, cancel_futures=True)
        con.commit()
        con.close()


def similarity(target_fp, candidate_fp):
    """Heuristic similarity 0..100, NOT a probability of an exact match."""
    h, c, ratio = metrics(target_fp, candidate_fp)
    # Wider candidate gate than previous hard match criteria.
    if ratio > .20 or h > .47 or c > .29:
        return None
    score = 100 * (1 - (.58 * h + .37 * min(c / .32, 1) +
                        .05 * min(ratio / .20, 1)))
    return max(0.0, min(100.0, score))


class App:
    def __init__(self, root):
        self.root = root
        root.title('PPT 사진 원본 찾기 (고속 인덱스)')
        root.geometry('1120x820')
        self.events = queue.Queue()
        self.folders = []
        self.targets = []  # dicts containing fingerprint and verified thumbnail
        self.running = False
        self.cancel_event = threading.Event()
        self.threshold = tk.DoubleVar(value=78)
        main = ttk.Frame(root, padding=12)
        main.pack(fill='both', expand=True)
        ttk.Label(main, text='1. 검색 폴더 선택 (하위 폴더 포함, 분석 결과 자동 저장)').pack(anchor='w')
        self.folder_list = tk.Listbox(main, height=4, selectmode=tk.EXTENDED)
        self.folder_list.pack(fill='x', pady=4)
        row = ttk.Frame(main)
        row.pack(fill='x', pady=(0, 12))
        ttk.Button(row, text='폴더 추가', command=self.add_folder).pack(side='left', padx=(0, 6))
        ttk.Button(row, text='선택 폴더 제거', command=self.remove_folder).pack(side='left')
        ttk.Label(main, text='2. PPT에서 사진 복사 후 아래 영역을 클릭해 Ctrl+V (여러 장은 반복 붙여넣기)').pack(anchor='w')
        row = ttk.Frame(main)
        row.pack(fill='x', pady=(5, 7))
        self.paste_area = tk.Label(row, text='여기를 클릭하고 Ctrl+V\n(사진을 하나씩 계속 붙여넣기)',
                                   relief='groove', borderwidth=2, height=5, width=36,
                                   bg='#f2f6fc', cursor='hand2', takefocus=1)
        self.paste_area.pack(side='left', padx=(0, 12))
        self.paste_area.bind('<Button-1>', lambda _: self.paste_area.focus_set())
        self.target_list = tk.Listbox(row, height=6, selectmode=tk.EXTENDED)
        self.target_list.pack(side='left', fill='both', expand=True)
        row = ttk.Frame(main)
        row.pack(fill='x', pady=(0, 10))
        ttk.Button(row, text='클립보드 사진 추가', command=self.paste).pack(side='left', padx=(0, 6))
        ttk.Button(row, text='사진 파일 추가', command=self.add_files).pack(side='left', padx=(0, 6))
        ttk.Button(row, text='선택 사진 제거', command=self.remove_targets).pack(side='left', padx=(0, 6))
        ttk.Button(row, text='전체 비우기', command=self.clear_targets).pack(side='left')
        ttk.Label(main, text='3. 이미지 찾기 / 인덱스 관리').pack(anchor='w')
        slider_row = ttk.Frame(main)
        slider_row.pack(fill='x', pady=(6, 2))
        ttk.Label(slider_row, text='최소 유사도 (낮추면 더 많은 후보 표시):').pack(side='left')
        ttk.Scale(slider_row, from_=50, to=98, variable=self.threshold,
                  orient='horizontal', length=260).pack(side='left', padx=10)
        self.threshold_label = ttk.Label(slider_row, width=7)
        self.threshold_label.pack(side='left')
        self.threshold.trace_add('write', lambda *_: self.threshold_label.configure(
            text=f'{self.threshold.get():.0f}%'))
        self.threshold_label.configure(text=f'{self.threshold.get():.0f}%')
        row = ttk.Frame(main)
        row.pack(fill='x', pady=5)
        self.search_button = ttk.Button(row, text='붙여넣은 사진 모두 찾기', command=self.search)
        self.search_button.pack(side='left', fill='x', expand=True, ipady=5, padx=(0, 7))
        self.index_button = ttk.Button(row, text='인덱스만 갱신', command=self.refresh_index)
        self.index_button.pack(side='left', ipady=5)
        self.cancel_button = ttk.Button(row, text='검색 취소', command=self.cancel,
                                        state='disabled')
        self.cancel_button.pack(side='left', ipady=5, padx=(8, 0))
        self.status = tk.StringVar(value='처음 검색 시에는 인덱스를 생성합니다. 이후에는 변경된 사진만 분석합니다.')
        ttk.Label(main, textvariable=self.status, wraplength=1000).pack(anchor='w', pady=(4, 8))
        self.progress = ttk.Progressbar(main, mode='determinate')
        self.progress.pack(fill='x', pady=(0, 5))
        self.current_file = tk.StringVar(value='현재 분석 파일: -')
        ttk.Label(main, textvariable=self.current_file, wraplength=1040).pack(anchor='w', pady=(0, 6))
        ttk.Label(main, text='검색 후보 (유사도는 참고용 점수이며, 파일을 더블클릭하면 탐색기에서 선택)').pack(anchor='w')
        self.tree = ttk.Treeview(main, columns=('number', 'result', 'score', 'path'), show='headings')
        for key, title, width in (('number', '붙여넣은 사진', 120), ('result', '검색 결과', 135), ('score', '유사도', 80), ('path', '원본 파일 경로', 670)):
            self.tree.heading(key, text=title)
            self.tree.column(key, width=width, stretch=(key == 'path'), anchor='center' if key != 'path' else 'w')
        self.tree.pack(fill='both', expand=True)
        self.tree.bind('<Double-1>', self.open_selected)
        ttk.Label(main, text='오류 / 건너뛴 파일 (최근 50개)').pack(anchor='w', pady=(7, 2))
        self.log_list = tk.Listbox(main, height=3)
        self.log_list.pack(fill='x')
        ttk.Label(main, foreground='#555555', wraplength=1000,
                  text='유사도는 일치 확률이 아닙니다. 낮은 기준은 더 많은 후보를 보여주지만 오탐이 늘어납니다. 클라우드 전용 파일을 읽을 때는 지연될 수 있습니다.').pack(anchor='w', pady=(5, 0))
        root.bind_all('<Control-v>', self.handle_paste)
        root.bind_all('<Control-V>', self.handle_paste)
        self.restore_folders()
        root.after(100, self.process_events)

    def restore_folders(self):
        try:
            p = CONFIG if CONFIG.exists() else OLD_CONFIG
            for path in json.loads(p.read_text(encoding='utf-8')):
                if isinstance(path, str) and Path(path).is_dir():
                    path = normalized(path)
                    if path not in self.folders:
                        self.folders.append(path)
                        self.folder_list.insert('end', path)
        except (OSError, ValueError, TypeError):
            pass

    def save_folders(self):
        try:
            APP_DIR.mkdir(parents=True, exist_ok=True)
            CONFIG.write_text(json.dumps(self.folders, ensure_ascii=False, indent=2), encoding='utf-8')
        except OSError as err:
            messagebox.showwarning('폴더 설정 저장 실패', str(err))

    def add_folder(self):
        path = filedialog.askdirectory(title='검색 폴더 선택')
        if path:
            path = normalized(path)
            if path not in self.folders:
                self.folders.append(path)
                self.folder_list.insert('end', path)
                self.save_folders()

    def remove_folder(self):
        for i in reversed(self.folder_list.curselection()):
            self.folders.pop(i)
            self.folder_list.delete(i)
        self.save_folders()

    def handle_paste(self, event):
        # Let text-editable controls receive their normal Ctrl+V.
        if isinstance(event.widget, (tk.Entry, tk.Text, ttk.Entry)):
            return None
        self.paste()
        return 'break'

    def add_target(self, image, label):
        if self.running:
            return
        copied = image.copy()
        copied.load()
        fingerprint = describe(copied)
        thumbnail = rgb_image(copied).resize(VERIFY_SIZE, RESAMPLE)
        self.targets.append({'label': label, 'fingerprint': fingerprint, 'thumb': thumbnail})
        self.target_list.insert('end', f'{len(self.targets)}. {label} ({copied.width} x {copied.height})')
        self.status.set(f'{len(self.targets)}개 사진 준비됨. 계속 붙여넣거나 검색하세요.')

    def paste(self):
        if self.running:
            return
        try:
            data = ImageGrab.grabclipboard()
            if isinstance(data, Image.Image):
                self.add_target(data, 'PPT에서 복사한 사진')
            elif isinstance(data, list):
                paths = [Path(p) for p in data if Path(p).suffix.lower() in EXTENSIONS]
                if not paths:
                    raise ValueError('클립보드에 이미지 파일이 없습니다.')
                for path in paths:
                    with Image.open(path) as im:
                        self.add_target(im, path.name)
            else:
                raise ValueError('클립보드에서 이미지를 읽을 수 없습니다. PPT 사진을 선택해 Ctrl+C 해주세요.')
        except Exception as err:
            messagebox.showerror('붙여넣기 실패', str(err))

    def add_files(self):
        if self.running:
            return
        paths = filedialog.askopenfilenames(title='찾을 사진 선택', filetypes=[('이미지', '*.png *.jpg *.jpeg *.bmp *.tif *.tiff *.webp *.gif')])
        for path in paths:
            try:
                with Image.open(path) as im:
                    self.add_target(im, Path(path).name)
            except (OSError, ValueError) as err:
                messagebox.showwarning('사진 열기 실패', f'{path}\n{err}')

    def remove_targets(self):
        if self.running:
            return
        for i in reversed(self.target_list.curselection()):
            self.targets.pop(i)
        self.rebuild_targets()

    def clear_targets(self):
        if self.running:
            return
        self.targets.clear()
        self.rebuild_targets()
        self.tree.delete(*self.tree.get_children())

    def rebuild_targets(self):
        self.target_list.delete(0, 'end')
        for i, target in enumerate(self.targets, 1):
            self.target_list.insert('end', f"{i}. {target['label']}")
        self.status.set(f'{len(self.targets)}개 사진 준비됨.')

    def refresh_index(self):
        self.start(index_only=True)

    def search(self):
        if not self.targets:
            messagebox.showinfo('사진 필요', 'PPT 사진을 Ctrl+V로 붙여넣으세요.')
            return
        self.start(index_only=False)

    def start(self, index_only):
        if self.running:
            return
        folders = [p for p in self.folders if os.path.isdir(p)]
        if not folders:
            messagebox.showinfo('폴더 필요', '검색 폴더를 먼저 추가하세요.')
            return
        self.running = True
        self.cancel_event.clear()
        self.search_button.configure(state='disabled')
        self.index_button.configure(state='disabled')
        self.cancel_button.configure(state='normal')
        self.progress.configure(value=0)
        self.current_file.set('현재 분석 파일: 파일 목록 확인 중')
        self.log_list.delete(0, 'end')
        if not index_only:
            self.tree.delete(*self.tree.get_children())
        self.status.set('검색 폴더의 파일 목록 확인 중...')
        threading.Thread(target=self.worker,
                         args=(folders, list(self.targets), index_only, self.threshold.get()),
                         daemon=True).start()

    def cancel(self):
        if self.running:
            self.cancel_event.set()
            self.cancel_button.configure(state='disabled')
            self.status.set('취소 요청됨: 새 파일 분석을 중단하고 저장된 결과를 보존하는 중...')

    def worker(self, folders, targets, index_only, threshold):
        try:
            rows, total, updated, removed, errors = scan_folders(
                folders, self.events, self.cancel_event)
            check_cancel(self.cancel_event)
            if index_only:
                self.events.put(('done', None, total, updated, removed, errors))
                return
            results = []
            for i, target in enumerate(targets):
                check_cancel(self.cancel_event)
                fp = target['fingerprint']
                candidates = []
                for j, (path, dhash, colors, ratio) in enumerate(rows):
                    if j % 300 == 0:
                        check_cancel(self.cancel_event)
                    # Low-cost filters before calculating image differences.
                    if abs(math.log(max(fp[2], 1e-9) / max(ratio, 1e-9))) > .20:
                        continue
                    if (fp[0] ^ dhash).bit_count() > .47 * 256:
                        continue
                    score = similarity(fp, (dhash, colors, ratio))
                    if score is not None and score >= threshold:
                        candidates.append((score, path))
                candidates.sort(key=lambda x: (-x[0], x[1]))
                results.append(candidates[:MAX_RESULTS_PER_IMAGE])
                self.events.put(('status', f'저장된 인덱스 비교 중 {i+1}/{len(targets)}개'))
            self.events.put(('done', results, total, updated, removed, errors))
        except Cancelled:
            self.events.put(('cancelled',))
        except Exception as err:
            self.events.put(('error', str(err)))

    def finish(self):
        self.running = False
        self.search_button.configure(state='normal')
        self.index_button.configure(state='normal')
        self.cancel_button.configure(state='disabled')
        self.current_file.set('현재 분석 파일: -')

    def process_events(self):
        try:
            while True:
                event = self.events.get_nowait()
                kind = event[0]
                if kind == 'status':
                    self.status.set(event[1])
                elif kind == 'progress':
                    _, n, total, path, seconds = event
                    self.progress.configure(maximum=max(1, total), value=n)
                    self.status.set(f'인덱스 분석 중: {n:,}/{total:,}개 완료')
                    self.current_file.set(
                        f'현재 분석 중 (가장 오래 걸리는 파일, {seconds:.1f}초): {path}'
                        if path else '현재 분석 파일: -')
                elif kind == 'log':
                    self.log_list.insert('end', event[1])
                    if self.log_list.size() > 50:
                        self.log_list.delete(0)
                    self.log_list.see('end')
                elif kind == 'error':
                    self.finish()
                    self.status.set('오류 발생: ' + event[1])
                    messagebox.showerror('검색 오류', event[1])
                elif kind == 'cancelled':
                    self.finish()
                    self.status.set('검색 취소됨. 완료된 인덱스는 저장되어 다음에 재사용합니다.')
                elif kind == 'done':
                    _, results, total, updated, removed, errors = event
                    if results is None:
                        self.status.set(f'인덱스 갱신 완료: {total:,}개 / 재분석 {updated:,}개 / 삭제 정리 {removed:,}개 / 오류 {errors}개')
                    else:
                        nfound = 0
                        for i, group in enumerate(results, 1):
                            if group:
                                nfound += 1
                                for score, path in group:
                                    self.tree.insert('', 'end', values=(
                                        f'{i}번 사진', '후보 (직접 확인)', f'{score:.1f}%', path))
                            else:
                                self.tree.insert('', 'end', values=(
                                    f'{i}번 사진', '후보 없음', '-', ''))
                        self.status.set(f'검색 완료: {len(results)}개 중 {nfound}개에서 후보 발견 / 인덱스 {total:,}장 / 재분석 {updated:,}개 / 오류 {errors}개')
                    self.finish()
        except queue.Empty:
            pass
        self.root.after(100, self.process_events)

    def open_selected(self, _event):
        selection = self.tree.selection()
        if not selection:
            return
        path = self.tree.item(selection[0], 'values')[3]
        if path and os.name == 'nt':
            subprocess.Popen(['explorer.exe', '/select,', os.path.normpath(path)])
        elif path:
            messagebox.showinfo('찾은 파일', path)


if __name__ == '__main__':
    root = tk.Tk()
    App(root)
    root.mainloop()
