#!/usr/bin/env python3
"""Durable bounded pilot: two training GPUs and one sequential checkpoint evaluator."""
import argparse
import datetime
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import traceback

from pilot_plan import HERE, ARMS, STEPS, verify, check_artifact
from scaling_plan import atomic_json, sha
from scaling_worker import check_gpu


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def prior_gate(plan, deep=False):
    main, priority = plan['prior_main_plan'], plan['prior_priority_plan']
    for item in (main, priority):
        check_artifact(item)
    main_status = Path(main['root']) / 'SCALING_STATUS.json'
    priority_status = Path(priority['root']) / 'STATUS.json'
    if not main_status.exists() or not priority_status.exists():
        return 'waiting_prior', 'Prior main or CPT diagnostic queue has not published status'
    state, diag = (json.loads(p.read_text()) for p in (main_status, priority_status))
    if state.get('plan_sha256') != main['sha256'] or diag.get('plan_sha256') != priority['sha256']:
        return 'blocked_prior', 'Prior queue plan hash mismatch'
    failed = {'failed', 'interrupted', 'incomplete', 'cancelled', 'timed_out', 'timeout', 'refused_existing_output'}
    if state.get('status') in failed or any(j.get('status') in failed for j in state.get('jobs', {}).values()):
        return 'blocked_prior', 'Prior main training/evaluation did not succeed'
    if diag.get('status') in failed or any(j.get('status') in failed for j in diag.get('models', {}).values()):
        return 'blocked_prior', 'Priority CPT diagnostics did not succeed'
    if state.get('status') != 'complete' or diag.get('status') != 'complete':
        return 'waiting_prior', 'Prior main training or priority CPT diagnostics still running'
    if (state.get('all_complete') is not True or set(state.get('jobs', {})) != set(main['job_names']) or
            len(state['jobs']) != 6 or any(j['status'] != 'complete' for j in state['jobs'].values())):
        return 'blocked_prior', 'Prior main terminal receipt is inconsistent'
    if len(diag.get('models', {})) != 9 or any(j.get('status') != 'complete' for j in diag['models'].values()):
        return 'blocked_prior', 'Priority diagnostic terminal receipt is inconsistent'
    if not deep:
        return 'ready_for_validation', None
    for item in (main, priority):
        check_artifact(item['summary'])
        result = subprocess.run([plan['python'], item['summary']['path'], '--plan', item['path']],
                                capture_output=True, text=True, timeout=120)
        if result.returncode:
            return 'blocked_prior', 'Fresh prerequisite result validation failed: ' + result.stderr[-2000:]
    main_result = json.loads((Path(main['root']) / 'RESULT_TABLE.json').read_text())
    diag_result = json.loads((Path(priority['root']) / 'RESULTS.json').read_text())
    if (main_result.get('plan_sha256') != main['sha256'] or main_result.get('all_complete_and_valid') is not True or
            main_result.get('combined_valid_evaluation_runs') != 19):
        return 'blocked_prior', 'All 19 prior main evaluations must validate'
    if (diag_result.get('plan_sha256') != priority['sha256'] or diag_result.get('all_complete_and_valid') is not True or
            diag_result.get('valid_models') != 9 or diag_result.get('expected_models') != 9 or diag_result.get('expected_groups') != 54):
        return 'blocked_prior', 'All nine priority diagnostic models / 54 groups must validate'
    return 'ready', {'main_valid_evaluations': 19, 'priority_valid_models': 9, 'priority_groups': 54,
                     'main_summary_sha256': sha(Path(main['root']) / 'RESULT_TABLE.json'),
                     'priority_summary_sha256': sha(Path(priority['root']) / 'RESULTS.json')}


def owned_worker_alive(pid, plan_path, worker_path):
    try:
        path = Path('/proc') / str(pid)
        if path.stat().st_uid != os.getuid():
            return False
        command = (path / 'cmdline').read_bytes().decode().rstrip('\0').split('\0')
        return worker_path in command and '--run' in command and '--plan' in command and command[command.index('--plan') + 1] == str(plan_path)
    except (FileNotFoundError, ProcessLookupError):
        return False


def stop_owned_worker(pid, plan_path, worker_path):
    if pid and owned_worker_alive(pid, plan_path, worker_path):
        os.kill(pid, signal.SIGTERM)  # Existing worker terminates only its own children.


def receipt_ready(plan, arm, step):
    path = Path(plan['checkpoints'][arm][str(step)]['receipt'])
    if not path.exists():
        return False
    receipt = json.loads(path.read_text())
    if receipt.get('status') != 'complete' or receipt.get('global_step') != step or receipt.get('arm') != arm or receipt.get('manifest_sha256') != plan['manifest']['sha256']:
        raise ValueError('Checkpoint publication identity mismatch: ' + str(path))
    if receipt.get('trainer_sha256') != plan['source_scripts']['train']['sha256']:
        raise ValueError('Checkpoint trainer hash mismatch')
    for name in ('adapter_config.json', 'adapter_model.safetensors'):
        if sha(path.parent / name) != receipt['files'][name]:
            raise ValueError('Published checkpoint adapter changed')
    return True


def run(plan_path, waiting_hours, running_hours):
    plan = json.loads(plan_path.read_text())
    verify(plan)
    root = Path(plan['root']); runtime = root / 'runtime'
    runtime.mkdir(parents=True, exist_ok=True)
    lock = (runtime / 'focus_orchestrator.lock').open('a+')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    status_path = root / 'FOCUS_STATUS.json'
    if status_path.exists():
        raise FileExistsError('Existing focus orchestration status; no automatic restart')
    state = {'status': 'waiting_prior', 'pid': os.getpid(), 'plan_sha256': sha(plan_path), 'started_utc': now(),
             'waiting_max_hours': waiting_hours, 'run_max_hours': running_hours, 'training_launched': False,
             'evaluations': {f'{arm}:{step}': {'status': 'pending'} for arm in ARMS for step in STEPS}, 'active_eval_pid': None}
    atomic_json(status_path, state)
    interrupted, eval_child, train_pid = False, None, None
    def stop(signum, frame):
        nonlocal interrupted
        interrupted = True
        state['signal'] = signum
        if eval_child is not None and eval_child.poll() is None:
            eval_child.terminate()
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    from summarize_focus import summarize
    waiting_deadline = time.monotonic() + waiting_hours * 3600
    try:
        while not interrupted and time.monotonic() < waiting_deadline:
            if sha(plan_path) != state['plan_sha256']:
                raise ValueError('Focus plan changed while waiting')
            gate, reason = prior_gate(plan, deep=True)
            state.update(status=gate, prior_gate=reason, updated_utc=now())
            atomic_json(status_path, state)
            if gate == 'blocked_prior':
                return 1
            if gate == 'ready':
                idle, busy = {}, {}
                for device in ('0', '2', '3'):
                    try:
                        idle[device] = check_gpu(device)
                    except (RuntimeError, subprocess.SubprocessError) as exc:
                        busy[device] = str(exc)
                if not busy:
                    verify(plan)
                    result = subprocess.run([plan['python'], plan['worker']['path'], '--plan', str(plan_path),
                                             '--devices', '0,2', '--launch'], capture_output=True, text=True, timeout=120)
                    if result.returncode:
                        raise RuntimeError('Focus training launch failed: ' + result.stderr[-3000:])
                    launch_path = runtime / 'scaling_launch.json'
                    launch = json.loads(launch_path.read_text())
                    train_pid = launch['pid']
                    state.update(status='running', training_launched=True, training_worker_pid=train_pid,
                                 training_launch_sha256=sha(launch_path), run_started_utc=now(), initial_idle_devices=idle)
                    atomic_json(status_path, state)
                    break
                state.update(status='waiting_gpus', busy_devices=busy)
                atomic_json(status_path, state)
            time.sleep(min(15, max(0, waiting_deadline - time.monotonic())))
        if not state['training_launched']:
            state['status'] = 'interrupted' if interrupted else 'waiting_timeout'
            return 1
        run_deadline = time.monotonic() + running_hours * 3600
        while not interrupted and time.monotonic() < run_deadline:
            if sha(plan_path) != state['plan_sha256']:
                raise ValueError('Focus plan changed while running')
            queue_path = root / 'SCALING_STATUS.json'
            queue = json.loads(queue_path.read_text()) if queue_path.exists() else {}
            if queue and queue.get('plan_sha256') != state['plan_sha256']:
                raise ValueError('Focus training queue plan mismatch')
            if queue.get('status') in {'failed', 'interrupted', 'incomplete'} or any(j.get('status') in {'failed', 'interrupted', 'refused_existing_output'} for j in queue.get('jobs', {}).values()):
                raise RuntimeError('Focus training failed; no automatic retry')
            if queue.get('status') not in {'complete'} and not owned_worker_alive(train_pid, plan_path, plan['worker']['path']):
                raise RuntimeError('Focus training worker exited without complete receipt')
            if eval_child is not None:
                code = eval_child.poll()
                if code is not None:
                    key = state['active_eval_key']
                    process_path = Path(state['evaluations'][key]['output']) / 'eval_process.json'
                    process = json.loads(process_path.read_text())
                    process.update(status='complete' if code == 0 else 'failed', exit_code=code, ended_utc=now())
                    atomic_json(process_path, process)
                    state['evaluations'][key].update(status=process['status'], exit_code=code, ended_utc=now())
                    state['active_eval_pid'] = None
                    eval_child = None
                    if code:
                        raise RuntimeError('Focus checkpoint evaluation failed; no automatic retry: ' + key)
                    report = summarize(plan_path)
                    if not next(row for row in report['evaluations'] if row['key'] == key)['valid']:
                        raise RuntimeError('Completed focus evaluation did not validate: ' + key)
            if eval_child is None:
                ready = [(step, arm) for step in STEPS for arm in ARMS
                         if state['evaluations'][f'{arm}:{step}']['status'] == 'pending' and receipt_ready(plan, arm, step)]
                if ready:
                    try:
                        gpu_uuid = check_gpu('3')
                    except (RuntimeError, subprocess.SubprocessError) as exc:
                        state['evaluation_wait_reason'] = str(exc)
                    else:
                        step, arm = ready[0]
                        key = f'{arm}:{step}'
                        out = Path(plan['checkpoints'][arm][str(step)]['eval_output'])
                        if out.exists():
                            raise FileExistsError('Evaluation output exists; no automatic retry: ' + str(out))
                        out.mkdir(parents=True)
                        command = [plan['python'], plan['helpers']['evaluate_checkpoint.py']['path'], '--plan', str(plan_path),
                                   '--arm', arm, '--step', str(step), '--out', str(out)]
                        process = {'status': 'running', 'plan_sha256': state['plan_sha256'], 'arm': arm, 'step': step,
                                   'command': command, 'gpu': '3', 'gpu_uuid': gpu_uuid, 'started_utc': now()}
                        env = {**os.environ, 'CUDA_VISIBLE_DEVICES': gpu_uuid, 'TOKENIZERS_PARALLELISM': 'false',
                               'PYTHONDONTWRITEBYTECODE': '1', 'PYTHONUNBUFFERED': '1', 'OMP_NUM_THREADS': '4', 'MKL_NUM_THREADS': '4'}
                        with (out / 'evaluation.log').open('xb') as log:
                            eval_child = subprocess.Popen(command, cwd=root, env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
                        process['pid'] = eval_child.pid
                        atomic_json(out / 'eval_process.json', process)
                        state['evaluations'][key].update(status='running', pid=eval_child.pid, output=str(out), started_utc=now())
                        state.update(active_eval_key=key, active_eval_pid=eval_child.pid, evaluation_wait_reason=None)
            train_complete = queue.get('status') == 'complete' and queue.get('all_complete') is True
            if train_complete and eval_child is None and all(e['status'] == 'complete' for e in state['evaluations'].values()):
                report = summarize(plan_path)
                if not report['all_complete_and_valid']:
                    raise RuntimeError('Final focus pilot validation failed')
                state.update(status='complete', selected=report['selected'])
                return 0
            state.update(updated_utc=now(), training_state=queue.get('status'), training_jobs=queue.get('jobs', {}))
            atomic_json(status_path, state)
            time.sleep(min(10, max(0, run_deadline - time.monotonic())))
        state['status'] = 'interrupted' if interrupted else 'run_timeout'
        return 1
    except BaseException as exc:
        state.update(status='failed', error=repr(exc), traceback=traceback.format_exc())
        raise
    finally:
        if state['status'] != 'complete':
            if eval_child is not None and eval_child.poll() is None:
                eval_child.terminate()
                try:
                    eval_child.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    eval_child.kill()
                    eval_child.wait(timeout=10)
            stop_owned_worker(train_pid, plan_path, plan['worker']['path'])
        state.update(ended_utc=now(), active_eval_pid=None)
        atomic_json(status_path, state)
        summarize(plan_path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, default=HERE / 'training/pilot_plan.json')
    parser.add_argument('--waiting-max-hours', type=float, default=12)
    parser.add_argument('--run-max-hours', type=float, default=12)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--launch', action='store_true')
    mode.add_argument('--run', action='store_true')
    mode.add_argument('--validate-only', action='store_true')
    args = parser.parse_args()
    if not 0 < args.waiting_max_hours <= 12 or not 0 < args.run_max_hours <= 12:
        parser.error('Both wait and run bounds must be in (0,12] hours')
    path = args.plan.resolve(); plan = json.loads(path.read_text()); verify(plan)
    if args.validate_only:
        gate, reason = prior_gate(plan)
        print(json.dumps({'status': 'valid', 'prior_gate': gate, 'reason': reason, 'launched': False})); return
    if args.run:
        sys.exit(run(path, args.waiting_max_hours, args.run_max_hours))
    runtime = Path(plan['root']) / 'runtime'; runtime.mkdir(parents=True, exist_ok=True)
    lock = (runtime / 'focus_launch.lock').open('a+')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    receipt = runtime / 'focus_launch.json'
    if receipt.exists() or (Path(plan['root']) / 'FOCUS_STATUS.json').exists():
        raise FileExistsError('Focus orchestrator already launched; no automatic retry')
    command = [plan['python'], '-u', str(Path(__file__).resolve()), '--plan', str(path), '--run',
               '--waiting-max-hours', str(args.waiting_max_hours), '--run-max-hours', str(args.run_max_hours)]
    with (runtime / 'focus_orchestrator.log').open('xb') as log:
        child = subprocess.Popen(command, cwd=plan['root'], stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                 start_new_session=True, env={**os.environ, 'PYTHONDONTWRITEBYTECODE': '1'})
    value = {'pid': child.pid, 'plan_sha256': sha(path), 'command': command, 'started_utc': now()}
    atomic_json(receipt, value)
    print(json.dumps(value, indent=2))


if __name__ == '__main__':
    main()
