"""One shared CPU worker slot for trainer runs and local league seasons."""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
from uuid import UUID

from basketworld_jax.eval.season_artifacts import prepare_season, write_season_inputs, read_season_inputs
from basketworld_jax.eval.season_checkpoint import verify_checkpoint
from basketworld_jax.eval.season_results import SeasonResultStore
from basketworld_jax.eval.season_ratings import summarize_season
from basketworld_jax.eval.season_three_factors import calculate_season_three_factors
from basketworld_jax.eval.season_skill_ratings import FILENAME as SKILL_RATINGS_FILENAME, WIN_FILENAME, ensure_skill_ratings
from basketworld_jax.provenance import capture_source_provenance
from .leagues import LeagueLibrary
from .season_repository import SeasonRepository

ACTIVE = {'starting', 'running', 'stopping'}


class SeasonJobs:
    def __init__(self, manager):
        self.manager = manager
        self.repository = SeasonRepository(manager.repository)
        self.settings = manager.settings
        self._processes = {}

    def directory(self, season_id):
        return self.settings.data_dir / 'seasons' / str(UUID(str(season_id)))

    def checkpoints(self, run_id):
        from basketworld_jax.checkpoints import load_checkpoint_metadata
        run = self.manager.repository.get_run(str(run_id))
        if run is None:
            raise KeyError('Training run not found.')
        roots = set()
        if run.get('checkpoint_path'):
            path = Path(run['checkpoint_path']).expanduser()
            roots.add(path.parent if path.name in {'latest', 'phase_a_latest'} or path.name.startswith('update_') or (path / 'metadata.json').exists() else path)
        argv = run.get('command', [])
        for flag in ('--checkpoint-dir',):
            if flag in argv and argv.index(flag) + 1 < len(argv):
                roots.add(Path(argv[argv.index(flag) + 1]))
        options = {}
        for root in roots:
            for path in root.glob('update_*'):
                try:
                    metadata = load_checkpoint_metadata(path)
                    options[str(path.resolve())] = {'path': str(path.resolve()), 'update': int(metadata['update_index'])}
                except (OSError, ValueError, KeyError):
                    continue
        return sorted(options.values(), key=lambda item: item['update'], reverse=True)

    def preview(self, request):
        snapshot = LeagueLibrary(self.manager.repository, self.settings.data_dir).load(request.league_reference)
        if str(Path(request.checkpoint_path).expanduser().resolve()) not in {p['path'] for p in self.checkpoints(request.source_run_id)}:
            raise ValueError('Select a saved numbered checkpoint from this training run.')
        manifest, schedule = prepare_season(name=request.name, snapshot=snapshot,
            checkpoint_path=request.checkpoint_path, source_run_id=str(request.source_run_id),
            seed=request.seed, action_mode=request.action_mode,
            code_provenance=capture_source_provenance(self.settings.repo_root))
        return manifest, schedule, snapshot

    def create(self, request):
        # Creation is lightweight; a ready season does not reserve the worker.
        with self.manager._lock:
            manifest, schedule, snapshot = self.preview(request)
            directory = self.directory(manifest['season_id'])
            try:
                write_season_inputs(directory, manifest, schedule, snapshot)
                self.repository.insert_ready(manifest, schedule)
            except Exception:
                shutil.rmtree(directory, ignore_errors=True)
                raise
        return self.detail(manifest['season_id'])

    def launch(self, season_id):
        from .jobs import _process_start_token
        with self.manager._lock:
            self.poll()
            row = self.repository.get(str(season_id))
            if row['status'] not in {'ready', 'stopped', 'failed'}:
                raise RuntimeError('Only a ready, stopped, or failed season can start/resume.')
            self.manager._require_available_worker_slot('')
            directory = self.directory(season_id)
            manifest, schedule, _ = read_season_inputs(directory)
            verify_checkpoint(manifest['checkpoint'])
            self.recover(row)
            for name in ('stop', 'status.json'):
                (directory / name).unlink(missing_ok=True)
            self.repository.update(str(season_id), status='starting', phase='loading', error_message=None,
                                   pid=None, process_start_token=None)
            environment = {**os.environ, 'JAX_PLATFORMS': 'cpu', 'OMP_NUM_THREADS': '1',
                           'OPENBLAS_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1'}
            command = [str(self.settings.repo_root / '.env/bin/python'), '-m', 'basketworld_jax.eval.season', str(directory)]
            # Bound CPU concurrency before importing JAX in the child.
            if hasattr(os, 'sched_getaffinity') and shutil.which('taskset'):
                cpus = sorted(os.sched_getaffinity(0))[:4]
                command = ['taskset', '-c', ','.join(map(str, cpus)), *command]
            try:
                with (directory / 'worker.log').open('ab') as log:
                    process = subprocess.Popen(command, cwd=self.settings.repo_root, env=environment,
                                               stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                self._processes[str(season_id)] = process
                self.repository.update(str(season_id), status='running', pid=process.pid,
                                       process_start_token=_process_start_token(process.pid))
            except Exception as exc:
                self.repository.update(str(season_id), status='failed', error_message=str(exc))
                raise
        return self.detail(season_id)

    def stop(self, season_id):
        with self.manager._lock:
            row = self.repository.get(str(season_id))
            if row['status'] not in ACTIVE:
                raise RuntimeError('This season has no active worker.')
            (self.directory(season_id) / 'stop').touch()
            self.repository.update(str(season_id), status='stopping')
        return self.detail(season_id)

    def recover(self, row):
        directory = self.directory(row['id'])
        store = SeasonResultStore(directory / 'games', row['schedule'], row['manifest']['checkpoint']['sha256'])
        with self.manager.repository._connection() as connection:
            existing = {r[0] for r in connection.execute('SELECT game_id FROM season_games WHERE season_id=?', [row['id']]).fetchall()}
        ingested_paths = {store.path_for(game_id) for game_id in existing}
        new_results = []
        for path in sorted(store.directory.glob('*.json')):
            if path in ingested_paths:
                continue
            result = store.validate(json.loads(path.read_text()))
            if path != store.path_for(result['game_id']):
                raise ValueError('Game result has an unexpected filename.')
            new_results.append(result)
        return self.repository.ingest(row['id'], new_results) if new_results else 0

    def poll(self):
        from .jobs import _process_matches, _read_json
        with self.manager._lock:
            for summary in self.repository.list(active_only=True):
                row = self.repository.get(summary['id'])
                directory = self.directory(row['id'])
                process = self._processes.get(row['id'])
                code = process.poll() if process else None
                alive = (process is not None and code is None) or (process is None and _process_matches(row.get('pid'), row.get('process_start_token')))
                status = _read_json(directory / 'status.json') or {}
                try:
                    self.recover(row)
                except Exception as exc:
                    # Keep ownership until the worker actually exits.
                    (directory / 'stop').touch()
                    self.repository.update(row['id'], status='stopping', error_message=f'Result ingestion failed: {exc}')
                    if alive:
                        continue
                    status = {**status, 'state': 'failed', 'error': str(exc)}
                if alive:
                    self.repository.update(row['id'], phase=status.get('phase', row['phase']))
                    continue
                self._processes.pop(row['id'], None)
                final = status.get('state')
                current = self.repository.get(row['id'])
                if final == 'completed' and current['completed_games'] == current['total_games'] and (directory / 'ratings.json').exists():
                    final = 'completed'
                elif final == 'stopped' or (row['status'] == 'stopping' and not status.get('error')):
                    final = 'stopped'
                else:
                    final = 'failed'
                self.repository.update(row['id'], status=final, phase=status.get('phase'), pid=None, process_start_token=None,
                    error_message=status.get('error') or (f'Worker exited unexpectedly (exit {code}); completed games can be resumed.' if final == 'failed' else None))

    def detail(self, season_id):
        row = self.repository.get(str(season_id))
        directory = self.directory(season_id)
        _, _, snapshot = read_season_inputs(directory)
        results = self.repository.games(str(season_id))
        schedule = row.pop('schedule')
        row['league'] = snapshot
        row.update(summarize_season(snapshot, results))
        row['three_factors'] = (calculate_season_three_factors(schedule, results)
                                if row['status'] == 'completed' else None)
        row['games'] = [dict(game_id=g['game_id'], teams=[{'team_id': t['team_id'], 'points': t['points']} for t in g['teams']]) for g in results]
        ratings = directory / 'ratings.json'
        row['ratings'] = json.loads(ratings.read_text()) if ratings.exists() else None
        skill_ratings = directory / SKILL_RATINGS_FILENAME
        row['skill_ratings'] = json.loads(skill_ratings.read_text()) if skill_ratings.exists() else None
        win_ratings = directory / WIN_FILENAME
        row['win_skill_ratings'] = json.loads(win_ratings.read_text()) if win_ratings.exists() else None
        return row

    def skill_ratings(self, season_id, *, outcome='net_points'):
        # Backfill only derived results. Lock against deletion; no checkpoint
        # access, simulator launch, or mutation of the original season artifacts.
        with self.manager._lock:
            row = self.repository.get(str(season_id))
            if row['status'] != 'completed' or row['completed_games'] != row['total_games']:
                raise RuntimeError('Skill ratings require a completed season.')
            directory = self.directory(season_id)
            manifest, schedule, snapshot = read_season_inputs(directory)
            ensure_skill_ratings(directory, manifest, schedule, snapshot, self.repository.games(str(season_id)), outcome=outcome)
            self.repository.update(str(season_id))
        return self.detail(season_id)

    def game(self, season_id, game_id):
        row = self.repository.get(str(season_id))
        store = SeasonResultStore(self.directory(season_id) / 'games', row['schedule'], row['manifest']['checkpoint']['sha256'])
        path = store.path_for(game_id)
        if not path.exists():
            raise KeyError('Game has not completed.')
        return store.validate(json.loads(path.read_text()))

    def delete(self, season_id, name):
        with self.manager._lock:
            row = self.repository.get(str(season_id))
            if row['status'] in ACTIVE:
                raise RuntimeError('Stop the season and wait for its worker to exit before deleting it.')
            if name != row['name']:
                raise ValueError('Confirm the current season name to delete it.')
            with self.manager.repository._connection() as connection:
                delete_season_records(connection, self.settings.data_dir, [row['id']])
        return {'deleted': True}


def delete_season_records(connection, data_dir, season_ids, *, in_transaction=False):
    """Stage owned directories before deleting their records; never touch checkpoints."""
    staged = []
    if not in_transaction:
        connection.execute('BEGIN TRANSACTION')
    try:
        for season_id in season_ids:
            source = Path(data_dir) / 'seasons' / str(UUID(str(season_id)))
            target = source.with_name('.deleted-' + source.name)
            if source.exists():
                source.rename(target)
                staged.append((source, target))
            for table in ('season_player_stats', 'season_games'):
                connection.execute(f'DELETE FROM {table} WHERE season_id=?', [season_id])
            connection.execute('DELETE FROM seasons WHERE id=?', [season_id])
        if not in_transaction:
            connection.execute('COMMIT')
    except BaseException:
        if not in_transaction:
            connection.execute('ROLLBACK')
        for source, target in staged:
            target.rename(source)
        raise
    if not in_transaction:
        for _, target in staged:
            shutil.rmtree(target, ignore_errors=True)
    return staged


def recover_deleted_season_directories(repository, data_dir):
    """Resolve interruption before/after a deletion transaction's commit."""
    with repository._lock, repository._connection() as connection:
        for path in (Path(data_dir) / 'seasons').glob('.deleted-*'):
            season_id = path.name.removeprefix('.deleted-')
            UUID(season_id)
            exists = connection.execute('SELECT 1 FROM seasons WHERE id=?', [season_id]).fetchone()
            if exists:
                path.rename(path.with_name(season_id))
            else:
                shutil.rmtree(path)

        for path in (Path(data_dir) / 'leagues').glob('.deleted-*'):
            league_id = path.name[len('.deleted-'):len('.deleted-') + 36]
            UUID(league_id)
            exists = connection.execute('SELECT 1 FROM leagues WHERE id=?', [league_id]).fetchone()
            if exists:
                path.rename(path.with_name(league_id))
            else:
                shutil.rmtree(path)
