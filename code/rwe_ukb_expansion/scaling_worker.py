#!/usr/bin/env python3
"""Validate, explicitly launch, and durably track the frozen scaling experiment."""
import argparse
import concurrent.futures
import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import queue
import signal
import subprocess
import sys
import tempfile
import threading
import time
import traceback

HERE = Path(__file__).resolve().parent


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=path.name + '.', dir=path.parent)
    with os.fdopen(fd, 'w') as handle:
        json.dump(value, handle, indent=2, ensure_ascii=False, allow_nan=False)
        handle.write('\n')
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def verify(plan):
    entries = [plan['manifest'], plan['planner'], plan['worker']]
    entries += list(plan['artifacts'].values()) + list(plan['levels'].values())
    for entry in entries:
        if sha(entry['path']) != entry['sha256']:
            raise ValueError('Frozen artifact changed: ' + entry['path'])
    for entry in plan['source_scripts'].values():
        for key in ('path', 'source_path'):
            if sha(entry[key]) != entry['sha256']:
                raise ValueError('Frozen training/evaluation implementation changed: ' + entry[key])
    if sha(Path(plan['model']['path']) / 'config.json') != plan['model']['config_sha256']:
        raise ValueError('Model configuration changed')
    if not Path(plan['python']).is_file():
        raise FileNotFoundError(plan['python'])


def check_gpu(device, maximum_memory=1024):
    result = subprocess.run(['nvidia-smi', '-i', str(device),
        '--query-gpu=uuid,memory.used,utilization.gpu', '--format=csv,noheader,nounits'],
        check=True, capture_output=True, text=True, timeout=20)
    lines = result.stdout.strip().splitlines()
    if len(lines) != 1:
        raise RuntimeError('Exactly one GPU must match device ' + str(device))
    uuid, memory, utilization = [v.strip() for v in lines[0].split(',')]
    if float(memory) > maximum_memory or float(utilization) > 10:
        raise RuntimeError(f'GPU {device} is occupied: {memory} MiB, utilization {utilization}%')
    return uuid


def validate_stage_output(stage):
    missing = [p for p in stage['required_outputs'] if not Path(p).is_file()]
    if missing:
        raise RuntimeError('Missing stage outputs: ' + ', '.join(missing))
    receipt = json.loads(Path(stage['completion_receipt']).read_text())
    if receipt.get('status') != 'complete':
        raise RuntimeError('Stage receipt is not complete: ' + stage['completion_receipt'])


def launch(plan_path, plan, devices):
    runtime = Path(plan['root']) / 'runtime'
    runtime.mkdir(parents=True, exist_ok=True)
    receipt_path = runtime / 'scaling_launch.json'
    if receipt_path.exists():
        raise FileExistsError('An execution was already launched; inspect its receipts before any restart')
    for device in devices:
        check_gpu(device)
    command = [sys.executable, '-u', str(Path(__file__).resolve()), '--plan', str(plan_path),
               '--devices', ','.join(devices), '--run']
    with (runtime / 'scaling_queue.log').open('xb') as handle:
        process = subprocess.Popen(command, cwd=plan['root'], stdin=subprocess.DEVNULL,
            stdout=handle, stderr=subprocess.STDOUT, start_new_session=True,
            env={**os.environ, 'PYTHONDONTWRITEBYTECODE': '1'})
    receipt = {'pid': process.pid, 'devices': devices, 'plan': str(plan_path),
               'plan_sha256': sha(plan_path), 'started_utc': now(),
               'status_path': str(Path(plan['root']) / 'SCALING_STATUS.json')}
    save(receipt_path, receipt)
    print(json.dumps(receipt, indent=2), flush=True)


def run(plan_path, plan, devices):
    root = Path(plan['root'])
    runtime = root / 'runtime'
    runtime.mkdir(parents=True, exist_ok=True)
    queue_lock = (runtime / 'scaling_queue.lock').open('a+')
    fcntl.flock(queue_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if (root / 'SCALING_STATUS.json').exists():
        raise FileExistsError('Existing queue state; refusing to overwrite an execution')
    stop = threading.Event()
    mutex = threading.Lock()
    children = {}
    status = {'status': 'running', 'pid': os.getpid(), 'plan_sha256': sha(plan_path),
              'started_utc': now(), 'devices': devices, 'gpu_errors': {},
              'jobs': {j['name']: {'status': 'pending', 'output': j['output']} for j in plan['jobs']}}
    save(root / 'SCALING_STATUS.json', status)
    work = queue.Queue()
    for job in plan['jobs']:
        work.put(job)

    def update():
        save(root / 'SCALING_STATUS.json', status)

    def interrupted(signum, frame):
        stop.set()
        with mutex:
            status['interrupted_by_signal'] = signum
            update()
            for child in children.values():
                if child.poll() is None:
                    child.terminate()

    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)

    def gpu_worker(device):
        lock = (runtime / ('gpu_' + device + '.lock')).open('a+')
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            completed_own_job = False
            while not stop.is_set():
                if work.empty():
                    return
                # NVML utilization can briefly describe the child that just
                # exited. Allow a bounded settle period only after our own job.
                attempts = 5 if completed_own_job else 1
                for attempt in range(attempts):
                    try:
                        uuid = check_gpu(device)
                        break
                    except RuntimeError:
                        if attempt + 1 == attempts:
                            raise
                        if stop.wait(2):
                            return
                try:
                    job = work.get_nowait()
                except queue.Empty:
                    return
                output = Path(job['output'])
                output.mkdir(parents=True, exist_ok=True)
                state_path = output / 'pipeline_status.json'
                if state_path.exists():
                    with mutex:
                        status['jobs'][job['name']].update(status='refused_existing_output',
                            error='Existing job receipt preserved: ' + str(state_path))
                        update()
                    work.task_done()
                    continue
                state = {'job_name': job['name'], 'gpu': device, 'gpu_uuid': uuid,
                         'status': 'running', 'started_utc': now(), 'stages': [],
                         'plan_sha256': status['plan_sha256']}
                try:
                    verify(plan)
                    save(state_path, state)
                    with mutex:
                        status['jobs'][job['name']].update(status='running', gpu=device, started_utc=now())
                        update()
                    env = {**os.environ, 'CUDA_VISIBLE_DEVICES': uuid,
                           'TOKENIZERS_PARALLELISM': 'false', 'PYTHONUNBUFFERED': '1',
                           'PYTHONDONTWRITEBYTECODE': '1', 'OMP_NUM_THREADS': '4', 'MKL_NUM_THREADS': '4'}
                    for stage in job['stages']:
                        if stop.is_set():
                            raise InterruptedError('Queue interrupted')
                        record = {'name': stage['name'], 'status': 'running', 'started_utc': now(),
                                  'command': stage['command']}
                        state['stages'].append(record)
                        state['current_stage'] = stage['name']
                        save(state_path, state)
                        with mutex:
                            status['jobs'][job['name']]['current_stage'] = stage['name']
                            update()
                        log = output / (stage['name'] + '.log')
                        with log.open('xb') as handle:
                            child = subprocess.Popen(stage['command'], cwd=root, env=env,
                                stdin=subprocess.DEVNULL, stdout=handle, stderr=subprocess.STDOUT)
                            record['pid'] = child.pid
                            save(state_path, state)
                            with mutex:
                                children[device] = child
                            code = child.wait()
                            with mutex:
                                children.pop(device, None)
                        record.update(exit_code=code, ended_utc=now(), log=str(log))
                        if code:
                            raise RuntimeError(f'Stage {stage["name"]} exited {code}')
                        validate_stage_output(stage)
                        record['status'] = 'complete'
                        save(state_path, state)
                    state.update(status='complete', current_stage=None, ended_utc=now())
                except BaseException as exc:
                    state.update(status='interrupted' if stop.is_set() else 'failed',
                                 error=repr(exc), traceback=traceback.format_exc(), ended_utc=now())
                    if state['stages'] and state['stages'][-1]['status'] == 'running':
                        state['stages'][-1]['status'] = state['status']
                save(state_path, state)
                with mutex:
                    status['jobs'][job['name']].update(status=state['status'], ended_utc=state['ended_utc'],
                                                      current_stage=state.get('current_stage'))
                    if 'error' in state:
                        status['jobs'][job['name']]['error'] = state['error']
                    update()
                work.task_done()
                completed_own_job = True
        except BaseException as exc:
            with mutex:
                status['gpu_errors'][device] = repr(exc)
                update()
        finally:
            lock.close()

    with concurrent.futures.ThreadPoolExecutor(max_workers=len(devices)) as pool:
        futures = [pool.submit(gpu_worker, device) for device in devices]
        for future in futures:
            future.result()
    complete = all(j['status'] == 'complete' for j in status['jobs'].values())
    status.update(status='complete' if complete else 'interrupted' if stop.is_set() else 'incomplete',
                  ended_utc=now(), all_complete=complete)
    update()
    results = {}
    for job in plan['jobs']:
        for stage in job['stages']:
            if stage['name'].startswith('eval_') and Path(stage['completion_receipt']).is_file():
                receipt = json.loads(Path(stage['completion_receipt']).read_text())
                if receipt.get('status') == 'complete':
                    results[job['name'] + '/' + stage['name']] = receipt['groups']
    save(root / 'SCALING_RESULTS.json', {'plan_sha256': status['plan_sha256'], 'updated_utc': now(),
        'all_complete': complete, 'metrics': results, 'budget': plan['budget']})
    print(json.dumps({'status': status['status'], 'all_complete': complete,
                      'job_states': {k: v['status'] for k, v in status['jobs'].items()}}, indent=2))
    return 0 if complete else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, default=HERE / 'scaling_plan.json')
    parser.add_argument('--devices', default='0,2,3')
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--validate-only', action='store_true')
    group.add_argument('--launch', action='store_true')
    group.add_argument('--run', action='store_true', help='Foreground worker; --launch starts this durably')
    args = parser.parse_args()
    plan_path = args.plan.resolve()
    plan = json.loads(plan_path.read_text())
    verify(plan)
    devices = args.devices.split(',')
    if not devices or len(set(devices)) != len(devices) or not all(x.isdigit() for x in devices):
        raise ValueError('Specify unique numeric GPU indices explicitly')
    if not set(devices) <= set(plan['allowed_initial_devices']):
        raise ValueError('GPU selection exceeds frozen initially authorized device set')
    if args.validate_only:
        print(json.dumps({'validated': True, 'jobs': len(plan['jobs']), 'devices': devices,
                          'plan_sha256': sha(plan_path), 'launched': False}, indent=2))
        return 0
    if args.launch:
        launch(plan_path, plan, devices)
        return 0
    return run(plan_path, plan, devices)


if __name__ == '__main__':
    sys.exit(main())
