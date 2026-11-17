"""Behavior rules are static, checkpointed, and shared by sampling and replay."""
from dataclasses import replace
import copy

import pytest
import torch

from main.encoding import behavior
from main.encoding.batch import collate
from main.encoding.representation import observation
from main.encoding.vocabulary import Vocabulary
from main.network.config import ModelConfig
from main.network.model import PolicyNetwork
from main.network.policy import observer
from main.network.checkpoint import save_checkpoint, load_model
from main.play.sampling import _observe
from main.tests.test_encoding import frame, action, rule_program
from scripts.export_monster_behaviors import extract


def example():
    return frame([dict(ref='enemy', entity_type='enemy', content_id='MONSTER.DAMP_CULTIST',
                       hp=50, max_hp=54, known=True)], [action('end','END_TURN')])


def test_fixed_and_random_rules_are_different_and_not_live_predictions():
    cultist=behavior.catalog()['MONSTER.DAMP_CULTIST']
    assert {(e['source'],e['target']) for e in cultist['edges']} == {
        ('INCANTATION_MOVE','DARK_STRIKE_MOVE'), ('DARK_STRIKE_MOVE','DARK_STRIKE_MOVE')}
    spinner=behavior.catalog()['MONSTER.SLUDGE_SPINNER']
    random=[e for e in spinner['edges'] if e['kind']=='random']
    assert len(random)==3
    assert all('CannotRepeat' in e['rule'] for e in random)
    assert all('probability' not in e for e in random)
    assert spinner['coverage']=='partial'


def test_hidden_fields_cannot_change_behavior_or_input():
    first=example(); second=copy.deepcopy(first)
    second['public']['entities'][0].update(ai_state='secret', next_move='secret', rng=1234)
    a=observation(first, monster_behavior=True); b=observation(second, monster_behavior=True)
    assert a.digest==b.digest
    assert [e.digest for e in a.effects]==[e.digest for e in b.effects]
    assert len(rule_program(a, "enemy").nodes)>2
    assert observation(first).digest == a.digest


def test_all_catalog_program_fields_and_relations_are_registered():
    config=ModelConfig.tiny()
    vocab=Vocabulary.from_frames([],config)
    for content in behavior.catalog():
        program=behavior.program(content)
        for row in program.nodes:
            for f in row:
                assert vocab.encode(f.symbol)!=1, (content,f.symbol)
                vocab.fields.encode(f.name)
        for _,_,role in program.edges:
            vocab.relations.encode(role)
    assert not vocab.unregistered()


def test_unknown_monster_is_explicit_and_has_no_invented_moves():
    program=behavior.program('MONSTER.NOT_IN_THIS_GAME')
    assert len(program.nodes)==2
    assert any(f.symbol=='known=False' for f in program.nodes[0])










def _child_parse(connection, raw, vocabulary):
    try:
        obs=_observe(raw,**vocabulary.reading)
        connection.send(([e.nodes for e in obs.effects],[e.edges for e in obs.effects]))
    finally:
        connection.close()


def test_real_forkserver_reads_the_same_behavior_program():
    import multiprocessing

    config=ModelConfig.tiny()
    raw=example();vocab=Vocabulary.from_frames([raw],config)
    context=multiprocessing.get_context('forkserver')
    parent,child=context.Pipe(duplex=False)
    process=context.Process(target=_child_parse,args=(child,raw,vocab))
    process.start();child.close()
    try:
        assert parent.poll(30),'behavior feeder did not reply'
        nodes,edges=parent.recv()
        obs=observer(vocab)(raw)
        assert nodes==[e.nodes for e in obs.effects]
        assert edges==[e.edges for e in obs.effects]
        process.join(10)
        assert process.exitcode==0
    finally:
        if process.is_alive():process.terminate();process.join(10)
        parent.close()


def test_sampler_replay_and_cleaned_paths_match_and_backward_runs():
    torch.set_num_threads(2)
    config=ModelConfig.tiny()
    raw=example();vocab=Vocabulary.from_frames([raw],config)
    obs=[observation(raw,**vocab.reading),observer(vocab)(raw),_observe(raw,**vocab.reading)]
    assert len({o.digest for o in obs})==1
    assert len({tuple(e.digest for e in o.effects) for o in obs})==1
    model=PolicyNetwork(config)
    encoded=model.encode([obs[0]],vocab)
    loss=encoded[0].actions.square().mean()
    loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum()>0 for p in model.parameters())


def test_behavior_checkpoint_roundtrip_and_catalog_mismatch_rejected(tmp_path,monkeypatch):
    config=ModelConfig.tiny()
    model=PolicyNetwork(config);vocab=Vocabulary.from_frames([example()],config)
    path=tmp_path/'behavior'
    save_checkpoint(path,model,vocab)
    restored,loaded,_=load_model(path)
    assert restored.config.monster_behavior
    assert loaded.reading==vocab.reading
    assert loaded.digest==vocab.digest
    monkeypatch.setattr(behavior,'digest',lambda:'different')
    with pytest.raises(ValueError,match='behavior rules changed'):load_model(path)


def test_extraction_keeps_nested_followups_and_conditional_rules_symbolic():
    result=extract('''protected override MonsterMoveStateMachine GenerateMoveStateMachine() {
        MoveState a = new MoveState("A", Act, new BuffIntent());
        MoveState b = (MoveState)(a.FollowUpState = new MoveState("B", Act, new BuffIntent()));
        ConditionalBranchState c = new ConditionalBranchState("C");
        b.FollowUpState = c;
        c.AddState(a, () => PrivateCounter > 2);
        c.AddState(b, () => true);
        return new MonsterMoveStateMachine(list, a);
    }''')
    assert ('A','B','fixed') in {(e['source'],e['target'],e['kind']) for e in result['edges']}
    assert any('PrivateCounter > 2' in e['rule'] for e in result['edges'])
    assert all('value' not in e for e in result['edges'])
