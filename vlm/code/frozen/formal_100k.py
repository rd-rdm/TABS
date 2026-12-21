"""Immutable 100k ViT-only paired optimizer suite, using validated frozen code."""
import json
from pathlib import Path
import shutil
import sys

ROOT = Path('/storage/home/maysh/vlm_c4_fsdp3')
SOURCE = ROOT / 'comparisons/formal_s1_gbs64_20k_lamb_132_20260914_v4'
SUITE = ROOT / 'comparisons/formal_s1_gbs64_100k_parallel_20260919_v2'


def prepare():
    sys.path.insert(0, str(SOURCE / 'code'))
    import formal_comparison as f
    if 'phase=complete' not in (SOURCE / 'latest.status').read_text():
        raise RuntimeError('previous suite incomplete')
    if SUITE.exists():
        raise RuntimeError('refusing to overwrite suite')
    ready = json.loads((SOURCE / 'READY.json').read_text())
    for name, expected in ready['sha256'].items():
        if f.digest(SOURCE / name) != expected:
            raise RuntimeError('source changed: ' + name)
    protocol = json.loads((SOURCE / 'protocol.json').read_text())
    for name, info in protocol['checkpoint'].items():
        if f.digest(SOURCE / 'initial_checkpoint/iter_0020000' / name) != info['sha256']:
            raise RuntimeError('checkpoint changed: ' + name)
    for trial in protocol['runs']:
        audit = ROOT / 'runs' / trial['run_id'] / 'audit.json'
        if not json.loads(audit.read_text())['ok']:
            raise RuntimeError('prior trial not audited')
    SUITE.mkdir()
    shutil.copytree(SOURCE / 'code', SUITE / 'code', ignore=shutil.ignore_patterns('__pycache__'))
    for name in ('formal_100k.py', 'queue_formal_100k.sh'):
        shutil.copy2(Path(__file__).parent / name, SUITE / 'code' / name)
    for name in ('data', 'initial_checkpoint'):
        (SUITE / name).symlink_to(SOURCE / name, target_is_directory=True)
    shutil.copy2(SOURCE / 'baseline.json', SUITE / 'baseline.json')
    opts = ['adamw', 'muon', 'signsgd', 'lamb']
    trials = [dict(seed=seed, optimizer=opts[(j+i) % 4],
                   run_id=f'{SUITE.name}_{opts[(j+i) % 4]}_s{seed}')
              for i, seed in enumerate((42, 43, 44)) for j in range(4)]
    nodes = dict(adamw='10.1.0.181', muon='10.1.0.154', signsgd='10.1.0.163', lamb='10.1.0.132')
    protocol.update(suite=SUITE.name, node='four independent eight-card nodes', nodes=nodes, runs=trials,
                    train_iters=100000, global_batch_size=64, micro_batch_size=8,
                    training_examples_per_run=6400000, eval_iters=8,
                    validation_interval=1000, save_interval=5000,
                    validation='8 cached batches per rank; 512 fixed examples',
                    schedule='cosine to step 100000', hccl_op_expansion_mode='HOST_TS',
                    initialization='fresh C4-20k common model; not resumed from previous optimizer trials',
                    source_suite=str(SOURCE))
    protocol.pop('supplements', None)
    protocol.pop('smoke', None)
    protocol['limitations'] = [
        'Fixed 196608-image pool; 6.4M exposures per trial, not 6.4M unique images.',
        'Three paired order seeds; no initialization variance or hyperparameter tuning.',
        'Previous 20k trajectories are not prefixes: the LR decay horizon is now 100k.',
        'Model and RNG checkpoints only; no automatic optimizer-state resume.',
        'Optimizers run concurrently on separate nodes; seeds sequential within each optimizer.',
        'Node effects and concurrent shared-storage IO confound wall-time comparisons.']
    f.dump(SUITE / 'protocol.json', protocol)
    hashes = {name: sha for name, sha in ready['sha256'].items() if name.startswith('data/')}
    hashes.update({str(p.relative_to(SUITE)): f.digest(p) for p in (SUITE / 'code').rglob('*') if p.is_file()})
    for name in ('protocol.json', 'baseline.json'):
        hashes[name] = f.digest(SUITE / name)
    f.dump(SUITE / 'READY.json', dict(ok=True, sha256=hashes))
    print('FORMAL_100K_READY', SUITE, flush=True)


if __name__ == '__main__':
    command = sys.argv[1]
    if command == 'prepare':
        prepare()
    else:
        import formal_comparison as f
        f.STEPS = 100000
        if command == 'audit':
            f.audit(SUITE, sys.argv[2])
        else:
            {'preflight': f.preflight, 'report': f.report}[command](SUITE)
