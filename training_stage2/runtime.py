"""Relocatable paths for local, WSL and cloud runs."""
import json
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
CONFIG = HERE / 'config_stage2_milestone1.json'
U280 = 'Kylmaro-PlanC-u280.pt'


def settings(path=CONFIG):
    cfg = json.loads(Path(path).read_text())
    paths = cfg['paths']
    probe = Path(os.getenv('LIGHT_PROBE', HERE.parent / 'Light_probev1')).resolve()
    forge = Path(os.getenv('CRFORGE_ROOT', Path.home() / 'cr_train/crforge')).resolve()
    runs = Path(os.getenv('CR_RUNS', paths['runs'])).expanduser()
    if not runs.is_absolute() or not runs.parent.is_dir():
        raise ValueError('Choose an absolute CR_RUNS on a mounted volume')
    tables = Path(os.getenv('CR_TABLES', Path.home() / '.crforge/tables' / paths['version']))

    def checkpoint(name):
        # Bare names live in the probe model directory. Relocate external
        # models together with the run root when CR_RUNS changes.
        p = Path(name).expanduser()
        if p == Path(U280):
            p = Path(os.getenv('PLANC_MODEL', probe / 'modele' / U280)).expanduser()
        elif not p.is_absolute():
            p = probe / 'modele' / p
        elif p.exists():
            return str(p.resolve(strict=True))
        elif p.is_relative_to(paths['runs']):
            p = runs / p.relative_to(paths['runs'])
        return str(p.resolve(strict=True))

    roles = {k: checkpoint(paths.get(k, U280)) for k in ('init_model', 'ref_model', 'orig_model')}
    league = cfg['league']
    league['anchors'] = {k: checkpoint(v) for k, v in league.get('anchors', {}).items()}
    paths.update(light_probe=str(probe), agent=str(probe/'agent'), trainer_src=str(HERE),
                 trainer=str(HERE), work=str(HERE), crforge_python=str(forge/'python'),
                 crforge_install=str(forge/'env/build/install/env'), tables=str(tables.resolve(strict=True)),
                 runs=str(runs.resolve()), **roles)
    if cfg['ppo']['amp'] != 'fp16' or cfg['actor_device'] != 'cuda:0':
        raise ValueError('Expected fp16 and one CUDA card')
    return cfg


def configure_java():
    if not os.getenv('JAVA_HOME'):
        homes = list((Path.home()/'.gradle/jdks').glob('*21*/bin/java'))
        if homes:
            os.environ['JAVA_HOME'] = str(homes[0].parents[1])
