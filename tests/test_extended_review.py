import json
from zipfile import ZipFile

import pytest

from stash_ai.recognition.extended_review import effective
from tests.test_recognition_fragmentation_review import Catalogue, Plan, command, export, main, seeded


def example(tmp_path):
    cfg, people = seeded(tmp_path, [[1., 0.], [.8, .6], [.6, .8], [0., 1.]])
    plan = Plan()
    for i in range(len(people)):
        plan.add_members([str(900+i)])
    return cfg, plan


def test_standard_is_unchanged_and_extended_enumerates_controls(tmp_path):
    cfg, plan = example(tmp_path)
    draft = tmp_path/'goals.json'
    plan.save(draft, Catalogue(cfg).context)
    before = cfg.database.read_bytes()
    for mode in ('standard','extended'):
        output = tmp_path/(mode+'.zip')
        assert main(command(cfg,output)+['--draft',str(draft),'--export-mode',mode]) == 0
        with ZipFile(output) as z:
            assert z.testzip() is None
            if mode == 'standard':
                assert 'effective.json' not in z.namelist()
                continue
            assert 'homogeneity.json' in z.namelist()
            assert len(z.read('pairs.jsonl').splitlines()) == 6
            assert json.loads(z.read('summary.json'))['export_mode'] == 'extended'
            settings = json.loads(z.read('effective.json'))['current']
            assert 'execution' in settings and 'names' not in settings
            assert 'database' not in settings['storage']
            assert str(tmp_path).encode() not in z.read('effective.json')
    assert cfg.database.read_bytes() == before


def test_no_arbitrary_config_or_unknown_modes(tmp_path):
    assert effective({'models':dict(directory='private', url='private', device='cpu'),
                      'secret':'private'}) == {'models':{'device':'cpu'}}
    cfg, plan = example(tmp_path)
    with pytest.raises(ValueError,match='mode'):
        export(cfg,Catalogue(cfg).context,plan,tmp_path/'unknown.zip',mode='unknown')
    assert not (tmp_path/'unknown.zip').exists()


def test_public_yaml_has_effective_settings_and_no_local_resources(tmp_path):
    import yaml
    cfg,plan=example(tmp_path)
    output=tmp_path/'public.zip'
    export(cfg,Catalogue(cfg).context,plan,output,mode='extended')
    with ZipFile(output) as z:
        a,b=(z.read('config/'+n) for n in ('facial_recognition.yml','facial_recognition_execution.yml'))
        policy,profile=yaml.safe_load(a),yaml.safe_load(b)
        assert policy['version']==profile['version']==2
        assert 'execution' not in policy and 'names' not in policy
        assert policy['execution_file']=='facial_recognition_execution.yml'
        assert 'directory' not in profile['execution']['models']
        assert 'database' not in policy['storage'] and str(tmp_path).encode() not in a+b
        assert 'scratch_directory' not in profile['execution']['rebuild']
        assert profile['execution']['rebuild']['memory_mb']==cfg.data['execution']['rebuild_memory_bytes']/1048576
