from dataclasses import replace
from unittest.mock import patch
import pytest
from stash_ai.recognition import cli, config, config_check, config_export
from stash_ai.recognition.work_locations import configured_path


def test_output_moves_with_config_and_reports_policy(tmp_path):
    c=config.load(root=tmp_path)
    c=replace(c,data=config.plain(c.data),source_path=tmp_path/'old.yml')
    c.data['storage']['output_directory']='team-output'
    c.data['models']['device']='cpu'
    assert c.snapshot()['policy_origin']=='bundled-default'
    c.data['sapiensid']['pose']['keypoint_score_threshold']=.451
    assert c.snapshot()['policy_origin']=='custom'
    assert 'sapiensid.pose.keypoint_score_threshold' in config_check.report(c)['changed_policy_paths']
    path=tmp_path/'new'/'config.yml'
    path.parent.mkdir()
    config_export.migrate(c,path)
    new=config.load(path)
    assert configured_path(new,new.data['storage']['output_directory'])==configured_path(c,'team-output')


def test_explicit_pair_options():
    args=['report-merge','--performer-id','4','--performer-id','5']
    with patch('stash_ai.recognition.merge_goals.execute',return_value=1),patch('stash_ai.recognition.merge_report.execute',return_value=2):
        for extra in [[],['--goal-policy','strict'],['--goal-policy','identity-physical','--physical-pair','a:b'],['--goal-policy','identity'],['--solve'],['--performer-id','6']]:
            parsed=cli.parser().parse_args(args+extra)
            assert cli._execute(parsed,None,None)==(1 if extra else 2)
    with pytest.raises(SystemExit):
        cli.parser().parse_args(args+['--targeted-trials','3'])


def test_raw_defaults_and_loaded_defaults_share_policy_origin(tmp_path):
    raw = config.defaults()
    cfg = replace(config.load(root=tmp_path), data=raw)
    assert cfg.snapshot()['policy_origin']=='bundled-default'
    assert raw==config.defaults()
    pose = raw['sapiensid']['pose']
    pose['pmpose_batch_size'] += 1
    state = cfg.snapshot()
    assert state['execution_origin']=='custom'
    assert state['changed_policy_paths']==[]
    pose['keypoint_score_threshold']=.451
    state = cfg.snapshot()
    assert state['policy_origin']=='custom'
    assert state['changed_policy_paths']==['sapiensid.pose.keypoint_score_threshold']
    pose['refinement']['generic_second_pass']=True
    assert 'sapiensid.pose.refinement.pose_second_pass' in cfg.snapshot()['changed_policy_paths']
